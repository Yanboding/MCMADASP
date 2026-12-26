import time

import numba
import numpy as np
import torch

from decision_maker.greedy_simulation import (gradient_step, new_pairs, one_period_errors, simulated_branches,
                                              simulated_paths, simulated_periods)
from metaheuristic_algorithm.ppo_solver import (_TRAINING_STREAM, _batches, load_network_coefficients,
                                                mean_and_standard_error, network_coefficients)


class CoupledRolloutSolver:
    """Policy iteration with coupled rollouts. The lines and equations are those of its pseudocode."""

    def __init__(self, agent):
        self.agent = agent
        self.value_network = agent.value_network
        self.rng = None
        self.iteration = 0
        self.log, self.iteration_coefficients = [], []
        self.policy, self.policy_coefficients, self.policy_rows, self.paths = None, None, None, None
        self.kept, self.added = None, 0

    def get_state(self, finished):
        """The coefficients of V_theta for the policy that line 3 kept in every iteration so far and for the newest one,
        and the rest that the training needs to go on."""
        return {'policy_coefficients': self.iteration_coefficients[-1], 'iteration': self.iteration,
                'iteration_coefficients': list(self.iteration_coefficients),
                'new_coefficients': network_coefficients(self.value_network), 'finished': finished,
                'log': list(self.log), 'kept': self.kept, 'added': self.added}

    def load_state(self, state):
        self.iteration, self.log = state['iteration'], list(state['log'])
        self.iteration_coefficients = list(state['iteration_coefficients'])
        self.kept, self.added = state['kept'], state['added']
        self.policy_coefficients = state['policy_coefficients']
        load_network_coefficients(self.value_network, self.policy_coefficients)
        self.policy, self.policy_rows = self.agent.compiled_policy(), self.agent.coefficients()
        load_network_coefficients(self.value_network, state['new_coefficients'])

    def follow_policies(self, scenarios):
        """Line 3. Follows the newest policy and the one that was kept on the same scenarios, and keeps the cheaper one.
        Returns the paths of the newest policy, the states in which the other one ends their periods, and the mean and
        the half-width of the 95% confidence interval of the cost change to the newest policy: the one that V_theta
        predicts, and the one of the simulated costs with V_theta as control variate."""
        initial_states, borders, arrivals, likelihood_ratios = scenarios
        newest, problem = self.agent.compiled_policy(), self.agent.problem
        paths = simulated_paths(initial_states, borders, arrivals, *newest, problem)
        other_ends, changes = paths[1], [(-np.inf, 0.0)] * 2
        if self.policy is not None:
            other_ends, other_costs = simulated_periods(paths[0], *self.policy, problem)
            self.paths = simulated_paths(initial_states, borders, arrivals, *self.policy, problem)
            errors, changes = one_period_errors(*paths, *newest, problem), []
            for other in ((paths[0], other_ends, other_costs), self.paths):
                differences = likelihood_ratios * (errors - one_period_errors(*other, *newest, problem))
                mean, standard_error = mean_and_standard_error(
                    torch.from_numpy(np.add.reduceat(differences, borders[:-1])))
                changes.append((mean, 1.96 * standard_error))
        if changes[1][0] <= 0:
            self.policy, self.paths = newest, paths
            self.policy_coefficients = network_coefficients(self.value_network)
            self.policy_rows = self.agent.coefficients()
        self.iteration_coefficients.append(self.policy_coefficients)
        return paths, other_ends, changes

    def other_actions(self, scenarios, paths, other_ends, sampling_interval):
        """Line 4. Takes another action than the newest policy in the first state of every sampling_interval-th period
        of its paths. Returns the new pairs of states and the periods in which they begin."""
        borders, arrivals = scenarios[1:3]
        periods = np.arange(self.rng.integers(sampling_interval), len(arrivals), sampling_interval)
        bookable = self.agent.feasible_bookings(paths[0][periods]).any(axis=1)
        periods = periods[bookable & ~np.isin(periods + 1, borders)]
        if not len(periods):
            raise ValueError("No period of the sample paths is sampled.")
        seeds = self.rng.integers(2 ** 32, size=len(periods))
        return new_pairs(periods, seeds, paths, other_ends, arrivals, *self.agent.compiled_policy(),
                         self.agent.problem)

    def keep(self, pairs):
        """Line 4. Keeps a uniform sample of fixed size of all new pairs of the iterations so far."""
        self.added += len(pairs)
        if self.kept is None:
            self.kept = pairs.copy()
        else:
            replaced = np.flatnonzero(self.rng.random(len(self.kept)) < len(pairs) / self.added)[:len(pairs)]
            self.kept[replaced] = pairs[self.rng.choice(len(pairs), len(replaced), replace=False)]

    def coupled_rollouts(self, pairs, periods, scenarios):
        """Line 5. Follows the policy that line 3 kept from both states of the new pairs and of as many kept ones on the
        same scenario until they meet. A kept pair begins in a random period. Returns the pairs of states on the way,
        the pairs in which their periods end, and how much more the period of the first state costs."""
        borders, arrivals = scenarios[1:3]
        if self.kept is not None:
            kept = self.kept[self.rng.permutation(len(self.kept))[:len(pairs)]]
            pairs = np.concatenate([pairs, kept])
            periods = np.append(periods, self.rng.integers(len(arrivals), size=len(kept)))
        ends = borders[np.searchsorted(borders, periods, side='right')]
        return simulated_branches(pairs, periods, ends, self.paths, arrivals, *self.policy, self.agent.problem)

    def fit_value_function(self, pairs, last_pairs, costs, epochs, batch_size, learning_rate):
        """Line 5. Fits V_theta such that its one-period errors in the two states of a pair differ little. The gradient
        steps are those of Adam, whose learning rate falls to 0 like a cosine."""
        agent = self.agent
        coefficients = agent.coefficients()
        means, parts = (np.zeros((number, *coefficients.shape), np.float32) for number in (2, numba.get_num_threads()))
        batches = [batch.numpy() for _ in range(epochs) for batch in _batches(len(pairs), batch_size, self.rng)]
        for step, batch in enumerate(batches):
            rate = learning_rate * (1 + np.cos(np.pi * step / len(batches))) / 2
            vectors = agent.sampled_arrivals[self.rng.integers(len(agent.sampled_arrivals), size=16)]
            gradient_step(coefficients, means, parts, step + 1, rate, batch, pairs, last_pairs, costs, vectors,
                          *agent.standardization(), agent.problem)
        agent.load(coefficients)

    def solve(self, draw_scenarios, sampling_interval, max_iterations=100, least_decrease=0.0, epochs=16,
              batch_size=128, learning_rate=5e-4, checkpoint=None, state=None):
        """draw_scenarios(iteration) returns the scenarios of an iteration. The first initial states standardize the
        inputs of the first V_theta, and the states of the first paths those of the later ones. A fit starts from the
        coefficients of the policy that line 3 kept and makes `epochs` epochs with batch_size pairs per gradient step.
        The training stops at line 3 if the newest policy of the iteration before was kept, the interval of the cost
        change that V_theta predicts lies above -least_decrease, and that of the measured change within least_decrease
        of the predicted one, if the old policy is kept and the interval of the measured change lies below
        least_decrease, or in iteration max_iterations.
        checkpoint saves the state after every iteration, from which a training continues as if it had never stopped."""
        if sampling_interval < 1:
            raise ValueError(f"sampling_interval must be at least 1, got {sampling_interval}.")
        if state is not None:
            self.load_state(state)
        finished = self.iteration >= max_iterations
        while not finished:
            start = time.time()
            self.iteration += 1
            self.rng = np.random.default_rng([self.agent.seed, 0, _TRAINING_STREAM, self.iteration])
            scenarios = draw_scenarios(self.iteration)
            if self.iteration == 1:
                self.value_network.standardize(self.agent.tensors(scenarios[0]))
            paths, other_ends, (predicted, measured) = self.follow_policies(scenarios)
            margin = least_decrease - measured[1]
            finished = (self.iteration == max_iterations or 0 < measured[0] <= margin
                        or predicted[0] - predicted[1] >= -least_decrease and abs(measured[0] - predicted[0]) <= margin
                        and self.log[-1]['measured_change'][0] <= 0)
            if not finished:
                pairs, periods = self.other_actions(scenarios, paths, other_ends, sampling_interval)
                branches = self.coupled_rollouts(pairs, periods, scenarios)
                if self.iteration == 1:
                    self.value_network.standardize(self.agent.tensors(paths[0]))
                self.agent.load(self.policy_rows)
                self.fit_value_function(*branches, epochs, batch_size, learning_rate)
                self.keep(pairs)
            seconds = time.time() - start
            self.log.append({'iteration': self.iteration, 'predicted_change': predicted, 'measured_change': measured,
                             'seconds': seconds})
            print(f'Coupled rollouts: iteration {self.iteration}, predicted cost change {predicted[0]:,.1f} +- '
                  f'{predicted[1]:,.1f}, measured {measured[0]:,.1f} +- {measured[1]:,.1f}, {seconds:.0f} s',
                  flush=True)
            if checkpoint is not None:
                checkpoint(self.get_state(finished))
        return self.get_state(finished=True)
