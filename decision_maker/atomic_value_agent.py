import numba
import numpy as np
import torch

from decision_maker.atomic_action_agent import _POLICY_NETWORK_STREAM, _VALUE_NETWORK_STREAM, AtomicActionAgent
from decision_maker.greedy_simulation import (Network, action_value_gradients, action_values, finished_periods,
                                              next_values, problem_arrays, simulated_paths)
from decision_maker.network import state_feature_size
from decision_maker.network.standardized_mlp import StandardizedMLP
from importance_sampling import Terminal
from metaheuristic_algorithm.coupled_rollout_solver import CoupledRolloutSolver
from metaheuristic_algorithm.ppo_solver import (_with_update_threads, available_threads, iteration_sample_paths,
                                                load_network_coefficients)

_ARRIVAL_STREAM = 11


class ActionValues(torch.autograd.Function):
    """The compiled action values, with their compiled gradient with respect to the arrays of the network."""

    def forward(context, states, feasible, problem, *arrays):
        network = Network(*(np.ascontiguousarray(part, np.float32) for part in arrays))
        context.arguments = states, feasible, network, problem
        return torch.from_numpy(action_values(*context.arguments))

    def backward(context, slopes):
        states, feasible, network, problem = context.arguments
        gradients = action_value_gradients(states, slopes.numpy() * feasible, network, problem,
                                           numba.get_num_threads())
        return None, None, None, *map(torch.from_numpy, gradients)


class AtomicValueAgent(AtomicActionAgent):
    """The greedy policy of equation (1). With value_coefficients, solve() instead selects the atomic action with the
    lowest G_theta of equation (2), as the policy that the training returns."""

    def __init__(self, env, discount_factor, policy_network_spec, policy_coefficients=None, value_coefficients=None,
                 seed=0, arrival_sample_number=64):
        if len(policy_network_spec.get('hidden_sizes', [])) != 1 or policy_network_spec.get('activation') != 'relu':
            raise ValueError(f"The policy network of AtomicValueAgent needs one hidden layer and the activation relu, "
                             f"got {policy_network_spec}.")
        super().__init__(env, discount_factor, policy_network_spec, seed=seed)

        def network(output_size, stream):
            return StandardizedMLP(state_feature_size(env), output_size, policy_network_spec,
                                   env.overtime_cost_coeffs[0], np.random.default_rng([self.seed, 0, stream]))

        self.policy_network, self.value_network = network(2, _POLICY_NETWORK_STREAM), network(1, _VALUE_NETWORK_STREAM)
        if policy_coefficients is not None:
            load_network_coefficients(self.policy_network, policy_coefficients)
        self.arrival_sample_number = arrival_sample_number
        self.problem = problem_arrays(env, discount_factor)
        self.look_ahead = None
        if value_coefficients is not None:
            load_network_coefficients(self.value_network, value_coefficients)
            self.look_ahead = (self.arrival_vectors(np.random.default_rng([self.seed, 0, _ARRIVAL_STREAM])),
                               self.compiled(self.policy_network), self.compiled(self.value_network))

    def arrival_vectors(self, rng):
        """New arrival vectors. The mean over them replaces the expectation of equation (2)."""
        return self.env.arrival_generator.rvs(self.arrival_sample_number, rng).astype(np.float32)

    def rows(self, states):
        """The states (u, v, w) as rows (slots booked by day, waiting patients by type) of the compiled simulation."""
        regular, overtime, waiting = states.split(self.state_sizes, dim=1)
        if bool(((overtime > 0) & (regular < self.env.regular_capacity)).any()):
            raise ValueError("A state has overtime on a day below the regular capacity.")
        return torch.cat([regular + overtime, waiting], dim=1).numpy().astype(np.int16)

    def tensors(self, rows):
        """The rows as states (u, v, w), the input of the networks."""
        booked, waiting = torch.from_numpy(rows).double().split((self.env.planning_horizon, self.env.num_types), dim=-1)
        overtime = torch.clamp(booked - self.env.regular_capacity, min=0.0)
        return torch.cat([booked - overtime, overtime, waiting], dim=-1)

    def arrays(self, network):
        """The arrays of the compiled network as functions of the coefficients."""
        weights = (network[0].weight / network.scale).double().T
        regular, overtime, waiting = weights.split(self.state_sizes)
        actions = self.booking_state_changes @ weights
        return Network(
            bias=network[0].bias - network.mean.double() @ weights, slots=regular, overtime=overtime - regular,
            waiting=waiting, actions=torch.cat([actions, torch.zeros_like(actions[:1])]),
            outputs=network.unit_cost * network[2].weight, constants=network.unit_cost * network[2].bias)

    def compiled(self, network):
        """The network for the compiled simulation."""
        return Network(*(np.ascontiguousarray(part.detach(), np.float32) for part in self.arrays(network)))

    def feasible_bookings(self, rows):
        return self._feasible(self.tensors(rows)).numpy()[:, :self.end_of_period_action]

    def scenarios(self, sample_path_proposal, iteration, initial_states):
        """The sample paths of an iteration, one after the other: their first rows, the borders between them, and the
        arrivals and likelihood ratios of all periods. Path r has the periods borders[r]:borders[r + 1]."""
        paths = iteration_sample_paths(self, sample_path_proposal, iteration, len(initial_states),
                                       self.discount_factor)
        if any(path.terminal == Terminal.TRUNCATED for path in paths):
            raise ValueError("The sample path proposal gives a truncated sample path. The coupled rollouts follow the "
                             "paths to their end, so the training needs a proposal without truncation.")
        states = np.array([np.concatenate(state) for state in initial_states], dtype=float)
        return (self.rows(torch.from_numpy(states)), np.cumsum([0] + [path.length for path in paths]),
                np.concatenate([path.arrivals for path in paths]).astype(np.int16),
                np.concatenate([path.likelihood_ratios for path in paths]))

    def path_costs(self, policy_network, scenarios):
        """The policy cost of the policy with this network on every sample path."""
        initial_rows, borders, arrivals, likelihood_ratios = scenarios
        _, _, costs = simulated_paths(initial_rows, borders, arrivals, self.compiled(policy_network), self.problem)
        return np.add.reduceat(likelihood_ratios * costs, borders[:-1])

    def train(self, sample_path_number, sample_path_proposal, initial_state_sampler, sampling_interval, branch_interval,
              heldout_path_number, max_iterations=100, update_threads=None, **settings):
        """Trains the policy by CoupledRolloutSolver and returns its state. settings: the other arguments of solve."""
        if min(sampling_interval, branch_interval, heldout_path_number - 1) < 1:
            raise ValueError(f"sampling_interval and branch_interval must be at least 1 and heldout_path_number at "
                             f"least 2, got {sampling_interval}, {branch_interval} and {heldout_path_number}.")

        def draw_scenarios(iteration):
            return self.scenarios(sample_path_proposal, iteration, initial_state_sampler(iteration, sample_path_number))

        # The held-out scenarios have the number 0 and initial states that no iteration takes.
        block_after_training = int(np.ceil((max_iterations + 1) * sample_path_number / heldout_path_number))
        heldout_scenarios = self.scenarios(sample_path_proposal, 0,
                                           initial_state_sampler(block_after_training, heldout_path_number))
        update_threads = update_threads or available_threads()
        numba.set_num_threads(min(update_threads, numba.config.NUMBA_NUM_THREADS))
        solver = CoupledRolloutSolver(self)
        return _with_update_threads(lambda: solver.solve(
            draw_scenarios, heldout_scenarios, sampling_interval, branch_interval, max_iterations, **settings),
            update_threads)

    def _selected_action(self, state):
        """The atomic action with the lowest Q_psi of equation (1) or, with value_coefficients, the lowest G_theta of
        equation (2). The first output of the policy network at the next state is the value after a booking, and its
        second output at the state the value after the end of the period."""
        states, actions = torch.from_numpy(state)[None, :], np.flatnonzero(self._feasible_state(state))
        if self.look_ahead is None:
            next_states, costs = self._book(states, actions[:-1])
            values = torch.cat([
                costs + self.policy_network(next_states)[:, 0],
                states[:, -self.env.num_types:] @ self.postponing_costs + self.policy_network(states)[:, 1]])
        else:
            arrival_vectors, policy, value = self.look_ahead
            costs, ends = finished_periods(np.repeat(self.rows(states), len(actions), axis=0), actions, policy,
                                           self.problem)
            values = costs + next_values(ends, arrival_vectors, value, self.problem)
        return int(actions[values.argmin()])

    def action_values(self, network, rows, feasible):
        """Q_psi of equation (1) for every feasible atomic action of the states, and zero for the others."""
        return ActionValues.apply(rows, feasible.numpy(), self.problem, *self.arrays(network))
