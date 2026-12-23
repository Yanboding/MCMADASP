import copy
import time
from statistics import NormalDist

import numpy as np
import torch

from decision_maker.greedy_simulation import (GREEDY, costs_to_go, finished_periods, next_units, simulated_branches,
                                              simulated_paths, states_after)
from metaheuristic_algorithm.ppo_solver import (_TRAINING_STREAM, _batches, load_network_coefficients,
                                                mean_and_standard_error, network_coefficients)


def state_weights(squares):
    """The weights of the states in a fit, from the mean squares of their differences. Without them, the few states with
    the largest differences decide the fit."""
    return 1 / (squares + np.median(squares))


def selection_loss(Q, G, feasible):
    """For every state, an upper bound on how much higher G of the feasible atomic action with the lowest Q is than the
    lowest G (Elmachtoub and Grigas 2022). It is convex in Q and zero if Q equals G."""
    margins = (2 * Q - G).masked_fill(~feasible, torch.inf)
    best = G.masked_fill(~feasible, torch.inf).argmin(dim=1, keepdim=True)
    return margins.gather(1, best)[:, 0] - margins.min(dim=1).values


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

    def uncovered_states(self, scenarios, sampled_states):
        """The atomic states with a feasible booking that the policy of psi_b visits on the scenarios in the periods
        that start outside the range of the sampled states."""
        initial_states, borders, arrivals, _ = scenarios
        network, problem = self.agent.compiled(self.policy_network), self.agent.problem
        first_states, bookings, _ = simulated_paths(initial_states, borders, arrivals, network, problem)
        outside = (first_states > sampled_states.max(axis=0)).any(axis=1)
        t, k = np.argwhere((np.arange(bookings.max() + 1) <= bookings[:, None]) & outside[:, None]).T
        states = states_after(first_states[t], k, network, problem)
        return states[self.agent.feasible_bookings(states).any(axis=1)]

    def policy_evaluation(self, scenarios, states, t, branch_interval):
        """Line 4. From every branch_interval-th sampled state, follows the policy of psi_b on the branches of its own
        atomic action, of the end of the period and of a random booking until they meet. Returns, for every period after
        that of the sampled state, the first states of the branches and the weight of the sampled state."""
        _, borders, arrivals, likelihood_ratios = scenarios
        states, t = states[::branch_interval], t[::branch_interval]
        feasible = self.agent.feasible_bookings(states)
        actions = np.full((len(states), 3), GREEDY)
        actions[:, 1] = self.agent.end_of_period_action
        actions[:, 2] = (self.rng.random(feasible.shape) * feasible).argmax(axis=1)
        G, n, first_states = simulated_branches(states, t, actions, borders, arrivals, likelihood_ratios,
                                                self.agent.compiled(self.policy_network), self.agent.problem)
        return first_states, state_weights(G.var(axis=1))[n]

    def fit_value_function(self, first_states, weights, epochs, batch_size, learning_rate):
        """Line 5, equation (3). Fits the differences of V_theta between the branches to those of G_theta, equation (2).
        In the first iteration theta is random, so the output coefficients are solved for before the gradient steps too.
        Every batch takes new arrival vectors, because the error of the same ones would add up over the periods."""
        agent, network, weights = self.agent, self.value_network, torch.from_numpy(weights)
        costs, ends = finished_periods(first_states, agent.compiled(self.policy_network), agent.problem)

        def loss(batch):
            compiled = agent.compiled(network)
            G = costs[batch] + next_units(ends[batch], agent.arrival_vectors(self.rng), compiled,
                                          agent.problem) @ compiled.outputs[0]
            V = network(agent.tensors(first_states[batch]))[:, :, 0]
            return (weights[batch] * (V - torch.from_numpy(G)).var(dim=1, correction=0)).mean()

        if self.iteration == 1:
            self.solve_output_coefficients(first_states, costs, ends, weights, batch_size)
        self._minimize(loss, network, len(costs), epochs, batch_size, learning_rate)
        self.solve_output_coefficients(first_states, costs, ends, weights, batch_size)

    def solve_output_coefficients(self, first_states, costs, ends, weights, batch_size):
        """Equation (3) is linear in the output coefficients of V_theta. Gives them the values that solve it for the
        present hidden units, which many gradient steps only approach."""
        agent, network = self.agent, self.value_network
        compiled, size = agent.compiled(network), network[-1].in_features
        A, b = torch.zeros((size, size), dtype=torch.float64), torch.zeros(size, dtype=torch.float64)
        with torch.no_grad():
            for start in range(0, len(costs), batch_size):
                batch = slice(start, start + batch_size)
                units = network.units(agent.tensors(first_states[batch]))
                later_units = torch.from_numpy(next_units(ends[batch], agent.arrival_vectors(self.rng), compiled,
                                                          agent.problem))
                units, later_units, period_costs = (
                    part - part.mean(dim=1, keepdim=True)
                    for part in (units, later_units, torch.from_numpy(costs[batch])[:, :, None]))
                weighted = (weights[batch, None, None].float() * units).flatten(0, 1).T
                A += weighted @ (units - later_units).flatten(0, 1)
                b += weighted @ period_costs.flatten()
            network[-1].weight[0] = torch.linalg.lstsq(A, b, driver='gelsd').solution / network.unit_cost

    def policy_update(self, sampled_states, uncovered_states, epochs, batch_size, learning_rate):
        """Line 6, equation (4). Fits Q_psi' so that its lowest atomic action has a low G_theta in the sampled states
        and a low Q_psi_b in the uncovered ones."""
        agent, states = self.agent, np.concatenate([sampled_states, uncovered_states])
        feasible = agent._feasible(agent.tensors(states))
        G = agent.action_values(self.policy_network, states, feasible).detach()
        G[:len(sampled_states)] = torch.from_numpy(costs_to_go(
            sampled_states, feasible[:len(sampled_states)].numpy(), agent.arrival_vectors(self.rng),
            agent.compiled(self.policy_network), agent.compiled(self.value_network), agent.problem))

        def loss(batch):
            Q = agent.action_values(self.fitted_network, states[batch], feasible[batch])
            return selection_loss(Q, G[batch], feasible[batch]).mean()

        self._minimize(loss, self.fitted_network, len(states), epochs, batch_size, learning_rate)

    def select_step(self, heldout_scenarios, heldout_costs, steps):
        """Lines 7 and 8. Follows the policies with the coefficients psi_b + step (psi' - psi_b) on the held-out
        scenarios. Returns the step whose mean cost change has the lowest upper confidence bound, its policy network,
        its costs, and the bound. The confidence level of 97.5% holds for all steps together."""
        networks, fitted = [copy.deepcopy(self.policy_network) for _ in steps], self.fitted_network.state_dict()
        for step, network in zip(steps, networks):
            for name, coefficients in network.state_dict().items():
                coefficients.lerp_(fitted[name], step)
        costs = np.stack([self.agent.path_costs(network, heldout_scenarios) for network in networks])
        changes, quantile = costs - heldout_costs, NormalDist().inv_cdf(1 - 0.025 / len(steps))
        bounds = changes.mean(axis=1) + quantile * changes.std(axis=1, ddof=1) / len(heldout_costs) ** 0.5
        best = bounds.argmin()
        return steps[best], networks[best], costs[best], bounds[best]

    def _minimize(self, loss, network, size, epochs, batch_size, learning_rate):
        batches = [batch.numpy() for _ in range(epochs) for batch in _batches(size, batch_size, self.rng)]
        optimizer = torch.optim.Adam(network.parameters(), lr=learning_rate)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, len(batches))
        for batch in batches:
            optimizer.zero_grad()
            loss(batch).backward()
            optimizer.step()
            schedule.step()

    def solve(self, draw_scenarios, heldout_scenarios, other_scenarios, sampling_interval, branch_interval,
              max_iterations=100, max_iterations_without_update=10, steps=(1, 0.5, 0.25), value_epochs=4,
              policy_epochs=30, batch_size=512, value_learning_rate=5e-4, policy_learning_rate=3e-3, checkpoint=None,
              state=None):
        """draw_scenarios(iteration) returns the scenarios of an iteration, and other_scenarios show its uncovered
        states. The held-out initial states standardize the inputs of psi_0, and the first sampled states those of psi'
        and theta. checkpoint saves the state after every update of the policy, from which a training continues as if it
        had never stopped, and at the end."""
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
            self.fitted_network.load_state_dict(self.policy_network.state_dict())
            data.append((states, *self.policy_evaluation(scenarios, states, t, branch_interval)))
            states, first_states, weights = map(np.concatenate, zip(*data))
            if self.iteration == 1:
                self.fitted_network.standardize(self.agent.tensors(states))
                self.value_network.standardize(self.agent.tensors(states))
            self.fit_value_function(first_states, weights, value_epochs, batch_size, value_learning_rate)
            uncovered_states = states[:0]
            if self.iteration > 1:
                uncovered_states = self.uncovered_states(other_scenarios, states)
            self.policy_update(states, uncovered_states, policy_epochs, batch_size, policy_learning_rate)

            step, network, step_costs, bound = self.select_step(heldout_scenarios, heldout_costs, steps)
            change, standard_error = mean_and_standard_error(torch.from_numpy(step_costs - heldout_costs))
            accepted = bound < 0
            if accepted:
                self.policy_network.load_state_dict(network.state_dict())
                self.fitted_network.load_state_dict(network.state_dict())
                heldout_costs, data = step_costs, []

            self.log.append({
                'iteration': self.iteration, 'sampled_states': len(states), 'later_periods': len(first_states),
                'accepted': int(accepted), 'step': step, 'heldout_cost': float(heldout_costs.mean()),
                'heldout_change': change, 'heldout_standard_error': standard_error, 'seconds': time.time() - start})
            print('Coupled rollouts: ' + ', '.join(f'{key} {value:.6g}' for key, value in self.log[-1].items()),
                  flush=True)
            if accepted and checkpoint is not None:
                checkpoint(self.get_state(finished=False))
        state = self.get_state(finished=True)
        if checkpoint is not None:
            checkpoint(state)
        return state
