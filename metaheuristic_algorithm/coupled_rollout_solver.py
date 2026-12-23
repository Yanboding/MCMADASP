import copy
import time

import numpy as np
import torch

from decision_maker.greedy_simulation import (GREEDY, finished_periods, next_values, simulated_branches,
                                              simulated_paths, states_after)
from metaheuristic_algorithm.ppo_solver import (_TRAINING_STREAM, _batches, load_network_coefficients,
                                                mean_and_standard_error, network_coefficients)


def state_weights(squares):
    """The weights of the states in a fit, from the mean squares of their differences. Without them, the few states with
    the largest differences decide the fit."""
    return 1 / (squares + np.median(squares))


def variance(values, feasible):
    """The variance of the values of the feasible atomic actions of every state, which is half the mean of the squared
    differences between all pairs of them."""
    number = feasible.sum(dim=1, keepdim=True)
    mean = (values * feasible).sum(dim=1, keepdim=True) / number
    return ((values - mean) ** 2 * feasible / number).sum(dim=1)


class CoupledRolloutSolver:
    """Policy iteration with coupled rollouts. The lines and equations are those of its pseudocode. policy_network has
    the coefficients psi_b, fitted_network psi', and value_network theta."""

    def __init__(self, agent):
        self.agent = agent
        self.policy_network = agent.policy_network
        self.fitted_network = copy.deepcopy(agent.policy_network)
        self.value_network = agent.value_network
        self.rng = None
        self.iteration = 0
        self.log = []
        self.iteration_coefficients = []

    def get_state(self, finished):
        return {'policy_coefficients': network_coefficients(self.policy_network),
                'value_coefficients': network_coefficients(self.value_network),
                'iteration': self.iteration, 'finished': finished, 'log': list(self.log),
                'iteration_coefficients': list(self.iteration_coefficients)}

    def load_state(self, state):
        load_network_coefficients(self.policy_network, state['policy_coefficients'])
        load_network_coefficients(self.value_network, state['value_coefficients'])
        self.iteration, self.log = state['iteration'], list(state['log'])
        self.iteration_coefficients = list(state['iteration_coefficients'])

    def sampled_states(self, scenarios, sampling_interval):
        """Line 3. Follows the policy of psi' on the scenarios and samples every sampling_interval-th atomic step
        (t, k). Returns the sampled states that have a feasible booking, and their periods t."""
        initial_states, borders, arrivals, _ = scenarios
        network, problem = self.agent.compiled(self.fitted_network), self.agent.problem
        first_states, bookings, _ = simulated_paths(initial_states, borders, arrivals, network, problem)
        steps = np.argwhere(np.arange(bookings.max() + 1) <= bookings[:, None])
        t, k = steps[self.rng.integers(sampling_interval)::sampling_interval].T
        states = states_after(first_states[t], k, network, problem)
        has_booking = self.agent.feasible_bookings(states).any(axis=1)
        if not has_booking.any():
            raise ValueError(f"No atomic state with a feasible booking was sampled with sampling_interval "
                             f"{sampling_interval}.")
        return states[has_booking], t[has_booking]

    def policy_evaluation(self, scenarios, states, t, branch_interval):
        """Line 4. From every branch_interval-th sampled state, follows the policy of psi_b on the branches of its own
        atomic action, of the end of the period and of a random booking until they meet. Returns, for every period after
        that of the sampled state, the first states of the branches, their costs until they meet, and the weight of the
        sampled state."""
        _, borders, arrivals, likelihood_ratios = scenarios
        states, t = states[::branch_interval], t[::branch_interval]
        feasible = self.agent.feasible_bookings(states)
        actions = np.full((len(states), 3), GREEDY)
        actions[:, 1] = self.agent.end_of_period_action
        actions[:, 2] = (self.rng.random(feasible.shape) * feasible).argmax(axis=1)
        G, n, first_states, costs = simulated_branches(states, t, actions, borders, arrivals, likelihood_ratios,
                                                       self.agent.compiled(self.policy_network), self.agent.problem)
        return first_states, costs, state_weights(G.var(axis=1))[n]

    def finished_periods(self, states, actions):
        """The part of equation (2) without theta: the costs of the branches of the atomic actions from the states until
        the period ends, and the states at its end."""
        return finished_periods(states, actions, self.agent.compiled(self.policy_network), self.agent.problem)

    def costs_to_go(self, costs, ends):
        """Equation (2). G_theta of the branches with these costs until the period ends and these states at its end.
        Every call takes new arrival vectors. The error of the same ones would add up over the periods in line 5."""
        return torch.from_numpy(costs + next_values(ends, self.agent.arrival_vectors(self.rng),
                                                    self.agent.compiled(self.value_network), self.agent.problem))

    def fit_value_function(self, first_states, costs, weights, epochs, batch_size, learning_rate):
        """Line 5, equation (3). Fits the differences of V_theta between the branches to those of G_theta. In the first
        iteration theta is random, so the costs until the branches meet replace G_theta."""
        weights = torch.from_numpy(weights)
        if self.iteration > 1:
            costs, ends = self.finished_periods(first_states, np.full(costs.shape, GREEDY))

        def loss(batch):
            G = self.costs_to_go(costs[batch], ends[batch]) if self.iteration > 1 else torch.from_numpy(costs[batch])
            V = self.value_network(self.agent.tensors(first_states[batch]))[:, :, 0]
            return (weights[batch] * (V - G).var(dim=1, correction=0)).mean()

        self._minimize(loss, self.value_network, len(costs), epochs, batch_size, learning_rate)

    def policy_update(self, sampled_states, epochs, batch_size, learning_rate):
        """Line 6, equation (4). Fits the differences of Q_psi' between the feasible atomic actions of every sampled
        state to those of G_theta."""
        feasible = self.agent._feasible(self.agent.tensors(sampled_states))
        n, actions = np.nonzero(feasible.numpy())
        G = torch.zeros(feasible.shape)
        G[n, actions] = self.costs_to_go(*self.finished_periods(sampled_states[n], actions))
        weights = state_weights(variance(G, feasible))

        def loss(batch):
            Q = self.agent.action_values(self.fitted_network, sampled_states[batch], feasible[batch])
            return (weights[batch] * variance(Q - G[batch], feasible[batch])).mean()

        self._minimize(loss, self.fitted_network, len(sampled_states), epochs, batch_size, learning_rate)

    def _minimize(self, loss, network, size, epochs, batch_size, learning_rate):
        batches = [batch.numpy() for _ in range(epochs) for batch in _batches(size, batch_size, self.rng)]
        optimizer = torch.optim.Adam(network.parameters(), lr=learning_rate)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, len(batches))
        for batch in batches:
            optimizer.zero_grad()
            loss(batch).backward()
            optimizer.step()
            schedule.step()

    def solve(self, draw_scenarios, heldout_scenarios, sampling_interval, branch_interval, max_iterations=100,
              max_iterations_without_update=10, value_epochs=4, policy_epochs=10, batch_size=512,
              value_learning_rate=5e-4, policy_learning_rate=3e-3, checkpoint=None, state=None):
        """draw_scenarios(iteration) returns the scenarios of an iteration. The held-out initial states standardize the
        inputs of psi_0, and the first sampled states those of psi' and theta. checkpoint saves the state after every
        update of the policy, from which a training continues as if it had never stopped, and at the end."""
        if state is None:
            initial_states, *_ = heldout_scenarios
            self.policy_network.standardize(self.agent.tensors(initial_states))
        else:
            self.load_state(state)
        self.fitted_network.load_state_dict(self.policy_network.state_dict())
        heldout_costs = self.agent.path_costs(self.policy_network, heldout_scenarios)
        data = []
        while self.iteration < max_iterations and len(data) < max_iterations_without_update:
            start = time.time()
            self.iteration += 1
            self.iteration_coefficients.append(network_coefficients(self.policy_network))
            self.rng = np.random.default_rng([self.agent.seed, 0, _TRAINING_STREAM, self.iteration])

            scenarios = draw_scenarios(self.iteration)
            states, t = self.sampled_states(scenarios, sampling_interval)
            data.append((states, *self.policy_evaluation(scenarios, states, t, branch_interval)))
            states, first_states, costs, weights = map(np.concatenate, zip(*data))
            if self.iteration == 1:
                self.fitted_network.standardize(self.agent.tensors(states))
                self.value_network.standardize(self.agent.tensors(states))
            self.fit_value_function(first_states, costs, weights, value_epochs, batch_size, value_learning_rate)
            self.policy_update(states, policy_epochs, batch_size, policy_learning_rate)

            fitted_costs = self.agent.path_costs(self.fitted_network, heldout_scenarios)
            change, standard_error = mean_and_standard_error(torch.from_numpy(fitted_costs - heldout_costs))
            accepted = change + 1.96 * standard_error < 0
            if accepted:
                self.policy_network.load_state_dict(self.fitted_network.state_dict())
                heldout_costs, data = fitted_costs, []

            self.log.append({
                'iteration': self.iteration, 'sampled_states': len(states), 'later_periods': len(first_states),
                'accepted': int(accepted), 'heldout_cost': float(heldout_costs.mean()), 'heldout_change': change,
                'heldout_standard_error': standard_error, 'seconds': time.time() - start})
            print('Coupled rollouts: ' + ', '.join(f'{key} {value:.6g}' for key, value in self.log[-1].items()),
                  flush=True)
            if accepted and checkpoint is not None:
                checkpoint(self.get_state(finished=False))
        state = self.get_state(finished=True)
        if checkpoint is not None:
            checkpoint(state)
        return state
