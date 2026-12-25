import numba
import numpy as np
import torch

from decision_maker.atomic_action_agent import _POLICY_NETWORK_STREAM, _VALUE_NETWORK_STREAM, AtomicActionAgent
from decision_maker.greedy_simulation import (Network, best_decision, compiled_network, next_value, problem_arrays,
                                              simulated_paths)
from decision_maker.network import state_feature_size
from decision_maker.network.standardized_mlp import StandardizedMLP
from importance_sampling import Terminal
from metaheuristic_algorithm.coupled_rollout_solver import CoupledRolloutSolver
from metaheuristic_algorithm.ppo_solver import (_with_update_threads, available_threads, iteration_sample_paths,
                                                load_network_coefficients)

_ARRIVAL_STREAM = 11


class AtomicValueAgent(AtomicActionAgent):
    """The policy of the last line of Algorithm 1: the greedy policy of equation (1) or, with value_coefficients, the
    best decision that starts with any feasible atomic action and goes on with the greedy ones, after the changes of one
    or two patients at a time that V_theta calls for."""

    def __init__(self, env, discount_factor, policy_network_spec, policy_coefficients=None, value_coefficients=None,
                 seed=0, arrival_sample_number=4096):
        if len(policy_network_spec.get('hidden_sizes', [])) != 1 or policy_network_spec.get('activation') != 'relu':
            raise ValueError(f"The policy network of AtomicValueAgent needs one hidden layer and the activation relu, "
                             f"got {policy_network_spec}.")
        super().__init__(env, discount_factor, policy_network_spec, seed=seed)

        def network(output_size, stream):
            return StandardizedMLP(state_feature_size(env), output_size, policy_network_spec,
                                   env.overtime_cost_coeffs[0], np.random.default_rng([self.seed, 0, stream]))

        self.policy_network, self.value_network = network(2, _POLICY_NETWORK_STREAM), network(1, _VALUE_NETWORK_STREAM)
        self.problem = problem_arrays(env, discount_factor)
        self.action_inputs = np.pad(self.booking_state_changes_numpy, ((0, 1), (0, 0))).astype(np.float32)
        self.sampled_arrivals = self.arrival_vectors(np.random.default_rng([self.seed, 0, _ARRIVAL_STREAM]),
                                                     arrival_sample_number)
        if policy_coefficients is not None:
            load_network_coefficients(self.policy_network, policy_coefficients)
        if value_coefficients is not None:
            load_network_coefficients(self.value_network, value_coefficients)
        self.policy = self.compiled_policy(value_coefficients is not None)

    def arrival_vectors(self, rng, number):
        return self.env.arrival_generator.rvs(number, rng).astype(np.float32)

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

    def coefficients(self, network):
        """A copy of the coefficients of a network: the bias of the hidden units, their weights for every input and
        their weights in every output, one after the other in the rows, and the constants of the outputs."""
        rows = torch.cat([network[0].bias[None], network[0].weight.T, network[2].weight])
        return rows.detach().numpy(), network[2].bias.detach().numpy().copy()

    def load(self, network, rows, constants):
        """Puts such coefficients into the network."""
        with torch.no_grad():
            for parameter, values in zip(network.parameters(), (
                    rows[1:-len(constants)].T, rows[0], rows[-len(constants):], constants)):
                parameter.copy_(torch.from_numpy(values))

    def compiled(self, network, coefficients=None):
        """The Network of the network, or of other coefficients of it. Only the policy network needs actions."""
        rows, constants = coefficients or self.coefficients(network)
        action_inputs = self.action_inputs if network is self.policy_network else self.action_inputs[:0]
        return compiled_network(rows, constants, *self.standardization(network), action_inputs,
                                self.env.planning_horizon)

    def standardization(self, network):
        return network.mean.numpy(), network.scale.numpy(), np.float32(network.unit_cost)

    def compiled_policy(self, with_value):
        """The policy of the two networks for the compiled simulation. Without a value, it is the greedy policy."""
        value_network = self.compiled(self.value_network)
        if not with_value:
            value_network = Network(*(part[..., :0] for part in value_network))
        return self.compiled(self.policy_network), next_value(value_network, self.sampled_arrivals, self.problem)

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

    def path_costs(self, policy, scenarios):
        """The policy cost of a compiled policy on every sample path."""
        initial_rows, borders, arrivals, likelihood_ratios = scenarios
        costs = simulated_paths(initial_rows, borders, arrivals, *policy, self.problem)[-1]
        return np.add.reduceat(likelihood_ratios * costs, borders[:-1])

    def train(self, sample_path_number, sample_path_proposal, initial_state_sampler, update_threads=None, **settings):
        """Trains the policy by CoupledRolloutSolver and returns its state. settings: the other arguments of solve."""
        def draw_scenarios(iteration):
            return self.scenarios(sample_path_proposal, iteration, initial_state_sampler(iteration, sample_path_number))

        update_threads = update_threads or available_threads()
        numba.set_num_threads(min(update_threads, numba.config.NUMBA_NUM_THREADS))
        solver = CoupledRolloutSolver(self)
        return _with_update_threads(lambda: solver.solve(draw_scenarios, **settings), update_threads)

    def solve(self, state, t):
        row = self.rows(torch.from_numpy(np.concatenate(state).astype(float))[None])[0]
        cost, decision = best_decision(row, *self.policy, self.problem)
        advance_scheduling_decision = decision[:-1].astype(int)
        return (cost, (advance_scheduling_decision, self.regular_first_overtime(state, advance_scheduling_decision)),
                {})
