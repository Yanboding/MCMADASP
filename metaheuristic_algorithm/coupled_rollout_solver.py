import copy
import itertools
import time

import numpy as np
import torch

from decision_maker.greedy_simulation import (costs_to_go, simulated_branches, simulated_paths, simulated_update,
                                              states_after)
from metaheuristic_algorithm.ppo_solver import (_TRAINING_STREAM, _batches, load_network_coefficients,
                                                network_coefficients)


def selection_loss(Q, G, feasible):
    """For every state, an upper bound on how much higher G of the feasible atomic action with the lowest Q is than the
    lowest G, convex in Q (the SPO+ loss of Elmachtoub and Grigas 2022). Only the factor 2 makes Q the mean of G if the
    errors of G are symmetric."""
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
        """Line 3. Follows the policy of psi_b on the scenarios and samples every sampling_interval-th atomic step
        (t, k). Returns the sampled states that have a feasible booking, their periods t, and the first state and the
        cost of every period of the sample paths."""
        initial_states, borders, arrivals, _ = scenarios
        network, problem = self.agent.compiled(self.policy_network), self.agent.problem
        first_states, bookings, costs = simulated_paths(initial_states, borders, arrivals, network, problem)
        steps = np.argwhere(np.arange(bookings.max() + 1) <= bookings[:, None])
        t, k = steps[self.rng.integers(sampling_interval)::sampling_interval].T
        states = states_after(first_states[t], k, network, problem)
        has_booking = self.agent.feasible_bookings(states).any(axis=1)
        if not has_booking.any():
            raise ValueError(f"No atomic state with a feasible booking was sampled with sampling_interval "
                             f"{sampling_interval}.")
        return states[has_booking], t[has_booking], first_states, costs

    def policy_evaluation(self, scenarios, states, t, path_states, path_costs):
        """Line 4. Ends the period in every sampled state or books at random there, each with probability 1/2, and then
        follows the policy of psi_b on the same scenario until this branch meets the sample path. Returns, for every
        period after that of the sampled state, the number of the branch, the period, the first state of the branch, how
        much more the branch costs than the path in this period and from it on, and the weight of the branch in line 5.
        Without the weights, the few branches with the largest differences decide the fit."""
        _, borders, arrivals, likelihood_ratios = scenarios
        feasible = self.agent.feasible_bookings(states)
        actions = (self.rng.random(feasible.shape) * feasible).argmax(axis=1)
        actions[self.rng.random(len(states)) < 0.5] = self.agent.end_of_period_action
        G, n, *periods = simulated_branches(states, t, actions, path_states, path_costs, borders, arrivals,
                                            likelihood_ratios, self.agent.compiled(self.policy_network),
                                            self.agent.problem)
        squares = G ** 2
        return n, *periods, (1 / (squares + np.median(squares[squares > 0])))[n]

    def fit_value_function(self, path_states, n, t, first_states, costs, totals, weights, batch_size, learning_rate):
        """Line 5, equation (3), in one pass over the periods of the branches. Fits how much higher V_theta is at the
        first state of the branch than at that of the sample path, to how much more the branch costs in the period plus
        the discounted difference of V_theta at the next first states. In the first iteration theta is random, so the
        difference of the simulated costs from the next period on, in totals, takes the place of that of V_theta."""
        agent, network = self.agent, self.value_network
        followed = np.flatnonzero((n[1:] == n[:-1]) & (n[1:] >= 0))

        def difference(rows):
            V = network(agent.tensors(np.stack([first_states[rows], path_states[t[rows]]])))[:, :, 0]
            return V[0] - V[1]

        def loss(batch):
            rows = followed[batch]
            with torch.no_grad():
                later = torch.from_numpy(totals[rows + 1]) if self.iteration == 1 else difference(rows + 1)
            G = torch.from_numpy(costs[rows]) + agent.problem.discount_factor * later
            return (torch.from_numpy(weights[rows]) * (difference(rows) - G) ** 2).mean()

        self._minimize(loss, network, len(followed), 1, batch_size, learning_rate)

    def fit_policy_cost(self, scenarios, path_states, path_costs, n, t, first_states, costs, totals, _, batch_size,
                        learning_rate):
        """Trial in place of line 5: fits V_theta by least squares to the policy cost on the branch and on the sample
        path, each by itself, and not to their difference. The mean of V_theta on the sample paths starts at the mean
        simulated cost."""
        agent, network, (_, borders, _, likelihood_ratios) = self.agent, self.value_network, scenarios
        followed = np.flatnonzero((n[1:] == n[:-1]) & (n[1:] >= 0))
        remaining = np.append(np.cumsum((likelihood_ratios * path_costs)[::-1])[::-1], 0)
        path_totals = (remaining[:-1] - np.repeat(remaining[borders[1:]], np.diff(borders))) / likelihood_ratios
        with torch.no_grad():
            network[2].bias += (path_totals.mean() - network(agent.tensors(path_states)).mean()) / network.unit_cost

        def values(rows):
            return network(agent.tensors(np.stack([first_states[rows], path_states[t[rows]]])))[:, :, 0]

        def loss(batch):
            rows = followed[batch]
            present, following = path_costs[t[rows]], path_totals[t[rows + 1]]
            with torch.no_grad():
                later = (torch.from_numpy(np.stack([following + totals[rows + 1], following])).float()
                         if self.iteration == 1 else values(rows + 1))
            G = torch.from_numpy(np.stack([present + costs[rows], present])).float()
            return ((values(rows) - G - agent.problem.discount_factor * later) ** 2).mean()

        self._minimize(loss, network, len(followed), 1, batch_size, learning_rate)

    def policy_update(self, states, epochs, batch_size, learning_rate):
        """Line 6, equation (4). Fits all coefficients between psi_b and psi', those of step eta to the sum of Q_psi_b
        and G_theta with the weights 1 - eta and eta, so that their policies select atomic actions with a low sum. Every
        batch draws its eta. Only the coefficients of the hidden units change, because Q_psi is then nearly linear in
        eta. In the first iteration psi_0 is random, so all coefficients of psi' change and eta is 1."""
        agent = self.agent
        feasible = agent._feasible(agent.tensors(states))
        G = torch.from_numpy(costs_to_go(states, feasible.numpy(), agent.arrival_vectors(self.rng),
                                         agent.compiled(self.policy_network), agent.compiled(self.value_network),
                                         agent.problem))
        present = [part.detach() for part in agent.arrays(self.policy_network)]
        Q = agent.action_values(present, states, feasible)

        def loss(batch):
            step = 1.0 if self.iteration == 1 else self.rng.random()
            arrays = [part.lerp(fitted, step) for part, fitted in zip(present, agent.arrays(self.fitted_network))]
            return selection_loss(agent.action_values(arrays, states[batch], feasible[batch]),
                                  Q[batch].lerp(G[batch], step), feasible[batch]).mean()

        self.fitted_network[-1].requires_grad_(self.iteration == 1)
        self._minimize(loss, self.fitted_network, len(states), epochs, batch_size, learning_rate)

    def moved_network(self, step):
        """The policy network with the coefficients psi_b + step (psi' - psi_b)."""
        network, fitted = copy.deepcopy(self.policy_network), self.fitted_network.state_dict()
        for name, coefficients in network.state_dict().items():
            coefficients.lerp_(fitted[name], step)
        return network

    def calibrated_step(self, scenarios, step_rule='calibrated'):
        """Line 7, equation (5). Follows the policies of psi_b and of the steps 1 and 1/2 on the scenarios. Returns the
        mean cost of the first one, the cost change of step 1, the weights of the changes predicted by Q_psi_b and by
        Q_psi' with which their sum is the simulated change for both steps, and the step whose policy selects the atomic
        actions with the lowest sum. The scenario on which the policy of psi_b costs most is left out of the changes: if
        its arrivals exceed the capacity for long, it alone would decide the step. Weights below zero count as zero. If
        no weight is positive, the cost is lowest at step 0 or 1, and the simulated change selects between them. In the
        first iteration the step is 1, because psi_0 is random. Trials: the step_rule 'one' always takes step 1, and
        'halved' the first of the steps 1, 1/2, 1/4 and 1/8 whose simulated cost is lower than that of psi_b, or 0."""
        agent, (initial_states, borders, arrivals, likelihood_ratios) = self.agent, scenarios
        networks = agent.compiled(self.policy_network), agent.compiled(self.fitted_network)
        costs = agent.path_costs(self.policy_network, scenarios)
        others = np.arange(len(costs)) != costs.argmax()
        shares = np.repeat(others / others.sum(), np.diff(borders)) * likelihood_ratios

        def simulated(step):
            return simulated_update(initial_states, borders, arrivals, *networks,
                                    agent.compiled(self.moved_network(step)), agent.problem) @ shares

        cost, (totals, *predictions) = costs[others].mean(), np.transpose([simulated(1), simulated(0.5)])
        weights = np.linalg.lstsq(np.transpose(predictions), totals - cost, rcond=None)[0]
        positive = weights.clip(min=0)
        if self.iteration == 1 or step_rule == 'one':
            step = 1.0
        elif step_rule == 'halved':
            tried = itertools.chain(totals, (simulated(step)[0] for step in (0.25, 0.125)))
            step = next((0.5 ** halvings for halvings, other in enumerate(tried) if other < cost), 0.0)
        else:
            step = positive[1] / positive.sum() if positive.any() else float(totals[0] < cost)
        return costs.mean(), totals[0] - cost, *weights, step

    def _minimize(self, loss, network, size, epochs, batch_size, learning_rate):
        batches = [batch.numpy() for _ in range(epochs) for batch in _batches(size, batch_size, self.rng)]
        optimizer = torch.optim.Adam(network.parameters(), lr=learning_rate)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, len(batches))
        for batch in batches:
            optimizer.zero_grad()
            loss(batch).backward()
            optimizer.step()
            schedule.step()

    def solve(self, draw_scenarios, sampling_interval, max_iterations=100, policy_epochs=10, batch_size=512,
              value_learning_rate=5e-4, policy_learning_rate=3e-3, step_rule='calibrated', fit_policy_cost=False,
              checkpoint=None, state=None):
        """draw_scenarios(iteration) returns the scenarios of an iteration. The first initial states standardize the
        inputs of psi_0, and the first sampled states those of psi' and theta. checkpoint saves the state after every
        iteration, from which a training continues as if it had never stopped."""
        if step_rule not in ('calibrated', 'one', 'halved'):
            raise ValueError(f"step_rule must be 'calibrated', 'one' or 'halved', got {step_rule!r}.")
        if state is not None:
            self.load_state(state)
        scenarios = draw_scenarios(self.iteration + 1)
        if state is None:
            self.policy_network.standardize(self.agent.tensors(scenarios[0]))
        while self.iteration < max_iterations:
            start = time.time()
            self.iteration += 1
            self.iteration_coefficients.append(network_coefficients(self.policy_network))
            self.rng = np.random.default_rng([self.agent.seed, 0, _TRAINING_STREAM, self.iteration])

            states, t, path_states, path_costs = self.sampled_states(scenarios, sampling_interval)
            self.fitted_network.load_state_dict(self.policy_network.state_dict())
            if self.iteration == 1:
                self.fitted_network.standardize(self.agent.tensors(states))
                self.value_network.standardize(self.agent.tensors(states))
            branches = self.policy_evaluation(scenarios, states, t, path_states, path_costs)
            if fit_policy_cost:
                self.fit_policy_cost(scenarios, path_states, path_costs, *branches, batch_size, value_learning_rate)
            else:
                self.fit_value_function(path_states, *branches, batch_size, value_learning_rate)
            self.policy_update(states, policy_epochs, batch_size, policy_learning_rate)

            scenarios = draw_scenarios(self.iteration + 1)
            cost, change, old_weight, new_weight, step = self.calibrated_step(scenarios, step_rule)
            self.policy_network.load_state_dict(self.moved_network(step).state_dict())

            self.log.append({
                'iteration': self.iteration, 'sampled_states': len(states), 'policy_cost': cost, 'cost_change': change,
                'old_weight': old_weight, 'new_weight': new_weight, 'step': step,
                'seconds': time.time() - start})
            print('Coupled rollouts: ' + ', '.join(f'{key} {value:.6g}' for key, value in self.log[-1].items()),
                  flush=True)
            if checkpoint is not None:
                checkpoint(self.get_state(finished=self.iteration == max_iterations))
        return self.get_state(finished=True)
