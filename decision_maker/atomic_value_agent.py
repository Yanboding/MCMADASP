import numba
import numpy as np
import torch

from decision_maker.atomic_action_agent import _VALUE_NETWORK_STREAM, AtomicActionAgent
from decision_maker.greedy_simulation import (best_decision, compiled_network, next_value, problem_arrays,
                                              simulated_paths)
from decision_maker.network import state_feature_size
from decision_maker.network.standardized_mlp import StandardizedMLP
from importance_sampling import Terminal
from metaheuristic_algorithm.coupled_rollout_solver import CoupledRolloutSolver
from metaheuristic_algorithm.ppo_solver import (_with_update_threads, available_threads, iteration_sample_paths,
                                                load_network_coefficients)

_ARRIVAL_STREAM = 11


class AtomicValueAgent(AtomicActionAgent):
    """The policy of V_theta, which the training follows. solve returns the best decision that starts with any feasible
    booking and goes on with this policy."""

    def __init__(self, env, discount_factor, value_network_spec, value_coefficients=None, seed=0,
                 arrival_sample_number=4096):
        if len(value_network_spec.get('hidden_sizes', [])) != 1 or value_network_spec.get('activation') != 'relu':
            raise ValueError(f"The value network of AtomicValueAgent needs one hidden layer and the activation relu, "
                             f"got {value_network_spec}.")
        super().__init__(env, discount_factor, None, seed=seed)

        self.value_network = StandardizedMLP(
            state_feature_size(env), 1, value_network_spec, env.overtime_cost_coeffs[0],
            np.random.default_rng([self.seed, 0, _VALUE_NETWORK_STREAM]))
        self.problem = problem_arrays(env, discount_factor)
        self.booking_inputs = self.booking_state_changes_numpy.astype(np.float32)
        self.sampled_arrivals = self.arrival_vectors(np.random.default_rng([self.seed, 0, _ARRIVAL_STREAM]),
                                                     arrival_sample_number)
        if value_coefficients is not None:
            load_network_coefficients(self.value_network, value_coefficients)
        self.policy = self.compiled_policy()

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

    def coefficients(self):
        """A copy of the coefficients of V_theta: the bias of the hidden units, their weights for every input and their
        weights in the output, one after the other in the rows."""
        network = self.value_network
        return torch.cat([network[0].bias[None], network[0].weight.T, network[2].weight]).detach().numpy()

    def load(self, rows):
        """Puts such coefficients into V_theta."""
        with torch.no_grad():
            for parameter, values in zip(self.value_network.parameters(), (rows[1:-1].T, rows[0], rows[-1:])):
                parameter.copy_(torch.from_numpy(values))

    def compiled(self, rows=None):
        """The Network of V_theta, or of other coefficients of it, without its actions."""
        return compiled_network(self.coefficients() if rows is None else rows, *self.standardization(),
                                self.env.planning_horizon)

    def standardization(self):
        network = self.value_network
        return network.mean.numpy(), network.scale.numpy(), np.float32(network.unit_cost)

    def compiled_policy(self):
        """The policy of V_theta for the compiled simulation."""
        network = self.compiled()
        return (network._replace(actions=self.booking_inputs @ network.weights),
                next_value(network, self.sampled_arrivals, self.problem))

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
        row = self.rows(torch.from_numpy(np.concatenate(state).astype(float))[None])[0].astype(np.float32)
        cost, decision = best_decision(row, *self.policy, self.problem)
        advance_scheduling_decision = decision[:-1].astype(int)
        return (cost, (advance_scheduling_decision, self.regular_first_overtime(state, advance_scheduling_decision)),
                {})
