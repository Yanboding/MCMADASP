import time

import numba
import numpy as np
import torch

from decision_maker.greedy_simulation import (gradient_step, one_period_errors, simulated_branches, simulated_paths,
                                              simulated_periods)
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
        self.policy = None
        self.kept, self.added = None, 0

    def get_state(self, finished):
        """The coefficients of V_theta for the policy of every iteration so far and for the next one, and the rest that
        the training needs to go on."""
        return {'policy_coefficients': self.iteration_coefficients[-1], 'iteration': self.iteration,
                'iteration_coefficients': list(self.iteration_coefficients),
                'new_coefficients': network_coefficients(self.value_network), 'finished': finished,
                'log': list(self.log), 'kept': self.kept, 'added': self.added}

    def load_state(self, state):
        self.iteration, self.log = state['iteration'], list(state['log'])
        self.iteration_coefficients = list(state['iteration_coefficients'])
        self.kept, self.added = state['kept'], state['added']
        load_network_coefficients(self.value_network, state['policy_coefficients'])
        self.policy = self.agent.compiled_policy()
        load_network_coefficients(self.value_network, state['new_coefficients'])

    def follow_policy(self, scenarios):
        """Line 3. Follows the new policy on the scenarios. Returns its paths, and the mean and the half-width of the
        95% confidence interval of the cost change from the previous policy that V_theta predicts."""
        initial_states, borders, arrivals, likelihood_ratios = scenarios
        previous, self.policy, problem = self.policy, self.agent.compiled_policy(), self.agent.problem
        self.iteration_coefficients.append(network_coefficients(self.value_network))
        paths = simulated_paths(initial_states, borders, arrivals, *self.policy, problem)
        if previous is None:
            return paths, (-np.inf, 0.0)
        states, last_states, costs = paths
        changes = (one_period_errors(states, last_states, costs, *self.policy, problem)
                   - one_period_errors(states, *simulated_periods(states, *previous, problem), *self.policy, problem))
        totals = np.add.reduceat(likelihood_ratios * changes, borders[:-1])
        mean, standard_error = mean_and_standard_error(torch.from_numpy(totals))
        return paths, (mean, 1.96 * standard_error)

    def coupled_rollouts(self, scenarios, paths, sampling_interval):
        """Line 4. From the first state of every sampling_interval-th period of the paths, follows the policy again
        after another atomic action until this branch meets the path. Returns the new pairs of states, the pairs in
        which their periods end, and how much more the period of the first state costs."""
        borders, arrivals = scenarios[1:3]
        periods = np.arange(self.rng.integers(sampling_interval), len(arrivals), sampling_interval)
        periods = periods[self.agent.feasible_bookings(paths[0][periods]).any(axis=1)]
        if not len(periods):
            raise ValueError("No period of the sample paths is sampled.")
        ends = borders[np.searchsorted(borders, periods, side='right')]
        seeds = self.rng.integers(2 ** 32, size=len(periods))
        return simulated_branches(periods, ends, seeds, paths, arrivals, *self.policy, self.agent.problem)

    def keep(self, pairs):
        """Line 4. Keeps a uniform sample of fixed size of all pairs that the iterations have added so far."""
        self.added += len(pairs)
        if self.kept is None:
            self.kept = pairs.copy()
        else:
            replaced = np.flatnonzero(self.rng.random(len(self.kept)) < len(pairs) / self.added)[:len(pairs)]
            self.kept[replaced] = pairs[self.rng.choice(len(pairs), len(replaced), replace=False)]

    def fit_value_function(self, pairs, last_pairs, costs, epochs, batch_size, learning_rate):
        """Line 5. Fits V_theta such that its one-period errors in the two states of a pair differ little, for the new
        pairs and as many kept ones, from which the policy is followed for one period. The gradient steps are those of
        Adam, whose learning rate falls to 0 like a cosine."""
        agent = self.agent
        if self.kept is not None:
            kept = self.kept[self.rng.permutation(len(self.kept))[:len(pairs)]]
            last_states, period_costs = simulated_periods(kept.reshape(-1, kept.shape[2]), *self.policy, agent.problem)
            pairs = np.concatenate([pairs, kept])
            last_pairs = np.concatenate([last_pairs, last_states.reshape(kept.shape)])
            costs = np.append(costs, period_costs[::2] - period_costs[1::2])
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
        inputs of the first V_theta, and the states of the first paths those of the later ones. A fit makes `epochs`
        epochs with batch_size pairs per gradient step. The training stops at line 3 if the interval of the cost change
        that V_theta predicts lies above -least_decrease, or in iteration max_iterations. checkpoint saves the state
        after every iteration, from which a training continues as if it had never stopped."""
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
            paths, predicted = self.follow_policy(scenarios)
            finished = predicted[0] - predicted[1] >= -least_decrease or self.iteration == max_iterations
            if not finished:
                if self.iteration == 1:
                    self.value_network.standardize(self.agent.tensors(paths[0]))
                pairs, last_pairs, costs = self.coupled_rollouts(scenarios, paths, sampling_interval)
                self.fit_value_function(pairs, last_pairs, costs, epochs, batch_size, learning_rate)
                self.keep(pairs)
            seconds = time.time() - start
            self.log.append({'iteration': self.iteration, 'predicted_change': predicted, 'seconds': seconds})
            print(f'Coupled rollouts: iteration {self.iteration}, predicted cost change {predicted[0]:,.1f} +- '
                  f'{predicted[1]:,.1f}, {seconds:.0f} s', flush=True)
            if checkpoint is not None:
                checkpoint(self.get_state(finished))
        return self.get_state(finished=True)
