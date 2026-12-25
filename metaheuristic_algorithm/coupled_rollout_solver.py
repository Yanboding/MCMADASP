import time

import numba
import numpy as np
import torch

from decision_maker.greedy_simulation import (adam_step, coefficient_gradients, compared_actions, costs_to_go,
                                              difference_loss, next_value_differences, one_period_errors,
                                              selection_loss, simulated_branches, simulated_paths, simulated_periods,
                                              states_after)
from metaheuristic_algorithm.ppo_solver import (_TRAINING_STREAM, _batches, load_network_coefficients,
                                                mean_and_standard_error, network_coefficients)


def rest_of_scenarios(scenarios, begin):
    """The borders, the arrivals and the likelihood ratios of the scenarios from the periods begin on, as one scenario
    for every period in begin."""
    _, borders, arrivals, likelihood_ratios = scenarios
    lengths = borders[np.searchsorted(borders, begin, side='right')] - begin
    rest = np.append(0, np.cumsum(lengths))
    rows = np.arange(rest[-1]) + np.repeat(begin - rest[:-1], lengths)
    return rest, arrivals[rows], likelihood_ratios[rows]


class CoupledRolloutSolver:
    """Policy iteration with coupled rollouts. The lines and equations are those of its pseudocode. policy_network has
    the coefficients psi, and value_network theta."""

    def __init__(self, agent):
        self.agent = agent
        self.policy_network = agent.policy_network
        self.value_network = agent.value_network
        self.rng = None
        self.iteration = 0
        self.log, self.iteration_coefficients = [], []
        self.best = self.policy = None
        self.kept, self.added = {}, {'states': 0, 'pairs': 0}

    def get_state(self, finished):
        """The coefficients of the best policy, those of the new policy of every iteration so far, those of the next
        one, and the rest that the training needs to go on."""
        return {'policy_coefficients': self.best[0], 'value_coefficients': self.best[1],
                'iteration_coefficients': list(self.iteration_coefficients), 'new_coefficients': self.coefficients(),
                'iteration': self.iteration, 'finished': finished, 'log': list(self.log), 'kept': dict(self.kept),
                'added': dict(self.added)}

    def load_state(self, state):
        self.iteration, self.log = state['iteration'], list(state['log'])
        self.iteration_coefficients = list(state['iteration_coefficients'])
        self.kept = {name: rows.copy() for name, rows in state['kept'].items()}
        self.added = dict(state['added'])
        self.best = state['policy_coefficients'], state['value_coefficients']
        self.load_coefficients(self.best)
        self.policy = self.agent.compiled_policy(self.best[1] is not None)
        self.load_coefficients(state['new_coefficients'])

    def coefficients(self):
        return network_coefficients(self.policy_network), network_coefficients(self.value_network)

    def load_coefficients(self, coefficients):
        for network, values in zip((self.policy_network, self.value_network), coefficients):
            if values is not None:
                load_network_coefficients(network, values)

    def compare_policies(self, scenarios):
        """Line 3. Follows the new policy and the best one so far on the scenarios, and goes back to the latter if the
        95% confidence interval of the cost change, measured with V_theta as martingale control variate, lies above 0.
        Returns the paths of the new policy, and the mean and the half-width of the interval of the measured cost change
        and of the one that V_theta predicts."""
        initial_states, borders, arrivals, likelihood_ratios = scenarios
        problem, first = self.agent.problem, self.iteration == 1
        new_policy, coefficients = self.agent.compiled_policy(not first), self.coefficients()
        new_paths = simulated_paths(initial_states, borders, arrivals, *new_policy, problem)
        if first:
            self.policy, self.best = new_policy, (coefficients[0], None)
            self.iteration_coefficients.append(self.best)
            return new_paths, (0.0, 0.0), (-np.inf, 0.0)
        self.iteration_coefficients.append(coefficients)

        def interval(changes):
            totals = np.add.reduceat(likelihood_ratios * changes, borders[:-1])
            mean, standard_error = mean_and_standard_error(torch.from_numpy(totals))
            return mean, 1.96 * standard_error

        def errors(first_states, last_states, costs):
            return one_period_errors(first_states, last_states, costs, self.agent.compiled(self.value_network),
                                     new_policy[1], problem)

        paths = simulated_paths(initial_states, borders, arrivals, *self.policy, problem)
        states, new_errors = new_paths[0], errors(*new_paths[:2], new_paths[3])
        measured = interval(new_errors - errors(*paths[:2], paths[3]))
        predicted = interval(new_errors - errors(states, *simulated_periods(states, *self.policy, problem)))
        if measured[0] <= measured[1]:
            self.policy, self.best = new_policy, coefficients
        return new_paths, measured, predicted

    def sample_states(self, paths, sampling_interval):
        """Line 4. Every sampling_interval-th atomic state of the greedy decisions on the paths of the new policy that
        has a feasible booking, and its period."""
        first_states, _, bookings, _ = paths
        steps = np.argwhere(np.arange(bookings.max() + 1) <= bookings[:, None])
        t, k = steps[self.rng.integers(sampling_interval)::sampling_interval].T
        states = states_after(first_states[t], k, self.agent.compiled(self.policy_network), self.agent.problem)
        has_booking = self.agent.feasible_bookings(states).any(axis=1)
        if not has_booking.any():
            raise ValueError(f"No atomic state with a feasible booking was sampled with sampling_interval "
                             f"{sampling_interval}.")
        return states[has_booking], t[has_booking]

    def keep(self, name, new):
        """Lines 4 and 5. Keeps a uniform sample of fixed size of all states or pairs that the iterations have added so
        far."""
        self.added[name] += len(new)
        if name not in self.kept:
            self.kept[name] = new.copy()
        else:
            kept = self.kept[name]
            replaced = np.flatnonzero(self.rng.random(len(kept)) < len(new) / self.added[name])[:len(new)]
            kept[replaced] = new[self.rng.choice(len(new), len(replaced), replace=False)]

    def policy_evaluation(self, scenarios, states, begin):
        """Line 5. From every state states[n] in period begin[n], follows the best policy, and follows it again after
        another atomic action, until the two branches meet. Returns the pairs of different states in which the branches
        begin the same period, the pairs in which they end it, how much more the period costs after the other atomic
        action, how much more all periods from it on cost, and the weight of the branch in the first iteration."""
        problem, seeds = self.agent.problem, self.rng.integers(2 ** 32, size=len(states))
        actions = compared_actions(states, 1, seeds, self.policy[0], problem)[:, 1]
        number, pairs, last_pairs, costs, totals, G = simulated_branches(
            states, actions, *rest_of_scenarios(scenarios, begin), *self.policy, problem)
        squares, differ = G ** 2, number >= 0
        weights = 1 / (squares + np.median(squares[squares > 0]))
        return pairs[differ], last_pairs[differ], costs[differ], totals[differ], weights[number[differ]]

    def fit_value_function(self, pairs, last_pairs, costs, totals, weights, epochs, batch_size, learning_rate):
        """Line 6. Fits V_theta such that its one-period errors in the two states of a pair differ little, for the new
        pairs and as many kept ones, from which the best policy is followed for one period. In the first iteration there
        is no V_theta to look ahead with. It is then fitted to the simulated cost differences until the two branches
        meet, by weighted least squares."""
        agent, first, threads = self.agent, self.iteration == 1, numba.get_num_threads()
        if not first:
            kept = self.kept['pairs']
            kept = kept[self.rng.permutation(len(kept))[:len(pairs)]]
            last_states, period_costs = simulated_periods(kept.reshape(-1, kept.shape[2]), *self.policy, agent.problem)
            pairs = np.concatenate([pairs, kept])
            last_pairs = np.concatenate([last_pairs, last_states.reshape(kept.shape)])
            costs = np.append(costs, period_costs[::2] - period_costs[1::2])

        def loss(batch, network):
            if first:
                targets, weight = totals[batch], weights[batch]
            else:
                vectors = agent.sampled_arrivals[self.rng.integers(len(agent.sampled_arrivals), size=16)]
                later = next_value_differences(last_pairs[batch, 0], last_pairs[batch, 1], vectors, network,
                                               agent.problem)
                targets, weight = costs[batch] + later, None
            return difference_loss(pairs[batch, 0], pairs[batch, 1], targets, weight, network, agent.problem, threads)

        self._minimize(loss, self.value_network, len(pairs), epochs, batch_size, learning_rate)

    def policy_update(self, states, compared_number, epochs, batch_size, learning_rate):
        """Line 7. Fits psi from that of the best policy such that the policy selects atomic actions with a low G_theta.
        In each state, it compares the greedy atomic action and compared_number others."""
        problem, network, threads = self.agent.problem, self.policy[0], numba.get_num_threads()
        load_network_coefficients(self.policy_network, self.best[0])
        actions = compared_actions(states, compared_number, self.rng.integers(2 ** 32, size=len(states)), network,
                                   problem)
        G = costs_to_go(states, actions, network, self.agent.compiled_policy(True)[1], problem)
        if self.iteration == 1:
            self.policy_network.standardize(self.agent.tensors(states))

        def loss(batch, network):
            return selection_loss(states[batch], actions[batch], G[batch], network, problem, threads)

        self._minimize(loss, self.policy_network, len(states), epochs, batch_size, learning_rate)

    def _minimize(self, loss, network, size, epochs, batch_size, learning_rate):
        """Adam, whose learning rate falls to 0 like a cosine. loss(batch, compiled) returns the loss of the compiled
        network for a batch, and its gradients."""
        agent = self.agent
        batches = [batch.numpy() for _ in range(epochs) for batch in _batches(size, batch_size, self.rng)]
        coefficients = agent.coefficients(network)
        means = [(np.zeros_like(part), np.zeros_like(part)) for part in coefficients]
        for step, batch in enumerate(batches):
            _, *gradients = loss(batch, agent.compiled(network, coefficients))
            gradients = coefficient_gradients(*gradients, *agent.standardization(network), agent.env.planning_horizon)
            rate = learning_rate * (1 + np.cos(np.pi * step / len(batches))) / 2
            for part, gradient, (first, second) in zip(coefficients, gradients, means):
                adam_step(part, gradient, first, second, step + 1, rate)
        agent.load(network, *coefficients)

    def solve(self, draw_scenarios, sampling_interval, branch_interval, compared_number, max_iterations=100,
              least_decrease=0.0, value_epochs=16, policy_epochs=10, batch_size=512, value_batch_size=128,
              value_learning_rate=5e-4, policy_learning_rate=3e-3, checkpoint=None, state=None):
        """draw_scenarios(iteration) returns the scenarios of an iteration. For every branch_interval new states, line 5
        follows one pair of branches from a random new or kept state. The kept ones start in a random period.
        The first initial states standardize the inputs of the first policy, and the first new states those of the later
        ones and of V_theta. The first fit of V_theta makes one epoch with batch_size pairs per gradient step, since the
        simulated cost differences have a large random error, and the later ones value_epochs with value_batch_size.
        Line 7 makes policy_epochs with batch_size states. The training stops at line 3 if the interval of the cost
        change that V_theta predicts lies above -least_decrease, or in iteration max_iterations. checkpoint saves the
        state after every iteration, from which a training continues as if it had never stopped."""
        for name, number in (('sampling_interval', sampling_interval), ('branch_interval', branch_interval),
                             ('compared_number', compared_number)):
            if number < 1:
                raise ValueError(f"{name} must be at least 1, got {number}.")
        if state is not None:
            self.load_state(state)
        finished = self.iteration >= max_iterations
        while not finished:
            start = time.time()
            self.iteration += 1
            self.rng = np.random.default_rng([self.agent.seed, 0, _TRAINING_STREAM, self.iteration])
            scenarios = draw_scenarios(self.iteration)
            if self.iteration == 1:
                self.policy_network.standardize(self.agent.tensors(scenarios[0]))
            new_paths, measured, predicted = self.compare_policies(scenarios)
            finished = predicted[0] - predicted[1] >= -least_decrease or self.iteration == max_iterations
            if not finished:
                new_states, begin = self.sample_states(new_paths, sampling_interval)
                states = new_states
                if self.iteration == 1:
                    self.value_network.standardize(self.agent.tensors(states))
                else:
                    states = np.concatenate([new_states, self.kept['states']])
                    begin = np.append(begin, self.rng.integers(scenarios[1][-1], size=len(self.kept['states'])))
                self.keep('states', new_states)
                chosen = self.rng.permutation(len(states))[:1 + (len(new_states) - 1) // branch_interval]
                branches = self.policy_evaluation(scenarios, states[chosen], begin[chosen])
                epochs, size = (1, batch_size) if self.iteration == 1 else (value_epochs, value_batch_size)
                self.fit_value_function(*branches, epochs, size, value_learning_rate)
                self.keep('pairs', branches[0])
                self.policy_update(states, compared_number, policy_epochs, batch_size, policy_learning_rate)
            seconds = time.time() - start
            self.log.append({'iteration': self.iteration, 'measured_change': measured, 'predicted_change': predicted,
                             'seconds': seconds})
            print(f'Coupled rollouts: iteration {self.iteration}, measured change {measured[0]:,.1f} +- '
                  f'{measured[1]:,.1f}, predicted {predicted[0]:,.1f} +- {predicted[1]:,.1f}, {seconds:.0f} s',
                  flush=True)
            if checkpoint is not None:
                checkpoint(self.get_state(finished))
        return self.get_state(finished=True)
