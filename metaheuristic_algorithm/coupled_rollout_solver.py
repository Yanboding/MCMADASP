import copy
import itertools
import time
from statistics import NormalDist

import numpy as np
import torch

from decision_maker.greedy_simulation import (GREEDY, costs_to_go, finished_periods, next_units, simulated_branches,
                                              simulated_paths, states_after, upper_costs_to_go)
from metaheuristic_algorithm.ppo_solver import (_TRAINING_STREAM, _batches, load_network_coefficients,
                                                mean_and_standard_error, network_coefficients)


def state_weights(squares):
    """The weights of the states in a fit, from the mean squares of their differences. Without them, the few states with
    the largest differences decide the fit."""
    return 1 / (squares + np.median(squares))


def selection_loss(Q, G, best, feasible):
    """For every state, an upper bound on how much higher G of the feasible atomic action with the lowest Q is than that
    of best, one with the lowest G (Elmachtoub and Grigas 2022). It is convex in Q and zero if Q equals G."""
    margins = (2 * Q - G).masked_fill(~feasible, torch.inf)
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
        self.share_of_steps = 1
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
        that start outside the range of the sampled states, or a random part of them, at most as many as those."""
        initial_states, borders, arrivals, _ = scenarios
        network, problem = self.agent.compiled(self.policy_network), self.agent.problem
        first_states, bookings, _ = simulated_paths(initial_states, borders, arrivals, network, problem)
        outside = (first_states > sampled_states.max(axis=0)).any(axis=1)
        steps = np.argwhere((np.arange(bookings.max() + 1) <= bookings[:, None]) & outside[:, None])
        if len(steps) > len(sampled_states):
            steps = steps[self.rng.choice(len(steps), len(sampled_states), replace=False)]
        t, k = steps.T
        states = states_after(first_states[t], k, network, problem)
        return states[self.agent.feasible_bookings(states).any(axis=1)]

    def policy_evaluation(self, scenarios, states, t, branch_interval, path_groups=1):
        """Line 4. From every branch_interval-th sampled state, follows the policy of psi_b on the branches of its own
        atomic action, of the end of the period and of a random booking until they meet. Returns, for every period after
        that of the sampled state, the first states of the branches, their costs until they meet, the weight of the
        sampled state, and the group of its sample path."""
        _, borders, arrivals, likelihood_ratios = scenarios
        states, t = states[::branch_interval], t[::branch_interval]
        feasible = self.agent.feasible_bookings(states)
        actions = np.full((len(states), 3), GREEDY)
        actions[:, 1] = self.agent.end_of_period_action
        actions[:, 2] = (self.rng.random(feasible.shape) * feasible).argmax(axis=1)
        G, n, first_states, costs = simulated_branches(states, t, actions, borders, arrivals, likelihood_ratios,
                                                       self.agent.compiled(self.policy_network), self.agent.problem)
        paths = np.searchsorted(borders, t, side='right') - 1
        return first_states, costs, state_weights(G.var(axis=1))[n], paths[n] % path_groups

    def fit_value_function(self, first_states, costs, weights, groups, epochs, batch_size, learning_rate,
                           complete_costs):
        """Line 5, equation (3). Fits the differences of V_theta between the branches to those of G_theta, equation (2).
        In the first iteration theta is random. With complete_costs the costs until the branches meet replace G_theta
        in its gradient steps, otherwise the output coefficients are solved for before the gradient steps too. Every
        batch takes new arrival vectors, because the error of the same ones would add up over the periods. Returns the
        output coefficients that solve equation (3), as solve_output_coefficients."""
        agent, network, weights = self.agent, self.value_network, torch.from_numpy(weights)
        period_costs, ends = finished_periods(first_states, agent.compiled(self.policy_network), agent.problem)

        def loss(batch):
            G = costs[batch]
            if self.iteration > 1 or not complete_costs:
                compiled = agent.compiled(network)
                G = period_costs[batch] + next_units(ends[batch], agent.arrival_vectors(self.rng), compiled,
                                                     agent.problem) @ compiled.outputs[0]
            V = network(agent.tensors(first_states[batch]))[:, :, 0]
            return (weights[batch] * (V - torch.from_numpy(G)).var(dim=1, correction=0)).mean()

        if self.iteration == 1 and not complete_costs:
            self.solve_output_coefficients(first_states, period_costs, ends, weights, groups, batch_size)
        self._minimize(loss, network, len(costs), epochs, batch_size, learning_rate)
        return self.solve_output_coefficients(first_states, period_costs, ends, weights, groups, batch_size)

    def solve_output_coefficients(self, first_states, costs, ends, weights, groups, batch_size):
        """Equation (3) is linear in the output coefficients of V_theta. Gives them the values that solve it for the
        present hidden units, which many gradient steps only approach. Returns these values and, if there is more than
        one group of sample paths, those without each group in turn."""
        agent, network = self.agent, self.value_network
        compiled, size, number = agent.compiled(network), network[-1].in_features, groups.max() + 1
        A = torch.zeros((number, size, size), dtype=torch.float64)
        b = torch.zeros((number, size), dtype=torch.float64)
        batches = [(group, rows[start:start + batch_size])
                   for group, rows in enumerate(np.flatnonzero(groups == group) for group in range(number))
                   for start in range(0, len(rows), batch_size)]
        with torch.no_grad():
            for group, batch in batches:
                units = network.units(agent.tensors(first_states[batch]))
                later_units = torch.from_numpy(next_units(ends[batch], agent.arrival_vectors(self.rng), compiled,
                                                          agent.problem))
                units, later_units, period_costs = (
                    part - part.mean(dim=1, keepdim=True)
                    for part in (units, later_units, torch.from_numpy(costs[batch])[:, :, None]))
                weighted = (weights[batch, None, None].float() * units).flatten(0, 1).T
                A[group] += weighted @ (units - later_units).flatten(0, 1)
                b[group] += weighted @ period_costs.flatten()
            left_out = [(0, 0), *zip(A, b)] if number > 1 else [(0, 0)]
            outputs = torch.stack([torch.linalg.lstsq(A.sum(0) - part, b.sum(0) - costs_part, driver='gelsd').solution
                                   for part, costs_part in left_out])
            network[-1].weight[0] = outputs[0] / network.unit_cost
        return outputs.float().numpy()

    def policy_update(self, sampled_states, uncovered_states, epochs, batch_size, learning_rate,
                      keep_present_action=False, outputs=None):
        """Line 6, equation (4). Fits Q_psi' so that its lowest atomic action has a low G_theta in the sampled states
        and a low Q_psi_b in the uncovered ones. With keep_present_action, the atomic action of psi_b stays the best one
        if no other one has a lower G_theta. With the outputs of solve_output_coefficients for more than one group, the
        upper 97.5% confidence bound of G_theta of an atomic action minus that of psi_b's replaces this difference."""
        agent, states = self.agent, np.concatenate([sampled_states, uncovered_states])
        feasible = agent._feasible(agent.tensors(states))
        G = agent.action_values(self.policy_network, states, feasible).detach().masked_fill_(~feasible, torch.inf)
        present = G.argmin(dim=1, keepdim=True)
        policy, value = agent.compiled(self.policy_network), agent.compiled(self.value_network)
        given = sampled_states, feasible[:len(sampled_states)].numpy()
        if outputs is None:
            costs = costs_to_go(*given, agent.arrival_vectors(self.rng), policy, value, agent.problem)
        else:
            value = value._replace(outputs=outputs, constants=np.repeat(value.constants, len(outputs)))
            costs = upper_costs_to_go(*given, present[:len(sampled_states), 0].numpy(), agent.arrival_vectors(self.rng),
                                      policy, value, agent.problem, NormalDist().inv_cdf(0.975))
        G[:len(sampled_states)] = torch.from_numpy(costs)
        lowest, best = G.masked_fill_(~feasible, torch.inf).min(dim=1, keepdim=True)
        if keep_present_action:
            best = torch.where(G.gather(1, present) == lowest, present, best)

        def loss(batch):
            Q = agent.action_values(self.fitted_network, states[batch], feasible[batch])
            return selection_loss(Q, G[batch], best[batch], feasible[batch]).mean()

        self._minimize(loss, self.fitted_network, len(states), epochs, batch_size, learning_rate)

    def select_step(self, heldout_scenarios, heldout_costs, steps):
        """Line 7. Follows the policies with the coefficients psi_b + step (psi' - psi_b) on the held-out scenarios, and
        returns the step whose mean cost change has the lowest upper confidence bound, its policy network, its costs,
        and the bound. The steps are the given ones, or without them 1, 1/2, 1/4, ... as long as the mean cost is surely
        higher, or this lowers the bound, above zero in units of its standard error. The confidence level of 97.5% holds
        for all steps together."""
        lowest, fitted = np.inf, self.fitted_network.state_dict()
        for step in steps or (0.5 ** halvings for halvings in itertools.count()):
            network = copy.deepcopy(self.policy_network)
            for name, coefficients in network.state_dict().items():
                coefficients.lerp_(fitted[name], step)
            costs = self.agent.path_costs(network, heldout_scenarios)
            change, standard_error = mean_and_standard_error(torch.from_numpy(costs - heldout_costs))
            error_probability = 0.025 / len(steps) if steps else 0.0125 * step
            margin = -NormalDist().inv_cdf(error_probability) * standard_error
            bound = change + margin
            score = bound / standard_error if bound > 0 and not steps else bound
            if score < lowest:
                lowest, selected = score, (step, network, costs, bound)
            elif not steps and change <= margin:
                break
        return selected

    def _minimize(self, loss, network, size, epochs, batch_size, learning_rate):
        batches = [batch.numpy() for _ in range(epochs) for batch in _batches(size, batch_size, self.rng)]
        batches = batches[:int(np.ceil(len(batches) * self.share_of_steps))]
        optimizer = torch.optim.Adam(network.parameters(), lr=learning_rate)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, len(batches))
        for batch in batches:
            optimizer.zero_grad()
            loss(batch).backward()
            optimizer.step()
            schedule.step()

    def solve(self, draw_scenarios, heldout_scenarios, other_scenarios, sampling_interval, branch_interval,
              max_iterations=100, max_iterations_without_update=10, steps=(1, 0.5, 0.25), value_epochs=4,
              policy_epochs=30, batch_size=512, value_learning_rate=5e-4, policy_learning_rate=3e-3,
              complete_costs=False, kept_data='none', more_gradient_steps=True, keep_present_action=False,
              follow_rejected_policy=True, hold_uncovered_states=True, path_groups=1, checkpoint=None, state=None):
        """draw_scenarios(iteration) returns the scenarios of an iteration, and other_scenarios show its uncovered
        states. The held-out initial states standardize the inputs of psi_0, and the first sampled states those of psi'
        and theta. kept_data tells which data stay after an update with a step: 'none', the share 1 - step of them
        ('share'), those of the last half of the iterations ('half'), or 'all'; without an update, all data since the
        last one stay. Without more_gradient_steps, the fits take as many gradient steps as for the new data alone.
        Without follow_rejected_policy, line 3 follows the policy of psi_b after an iteration without update too.
        Without hold_uncovered_states, line 6 fits only the sampled states. With path_groups > 1, line 6 takes another
        atomic action than that of psi_b only if its G_theta is surely lower, with standard errors from fits without
        each of path_groups groups of sample paths in turn.
        checkpoint saves the state after every update of the policy, from which a training continues without the kept
        data, and at the end."""
        if state is None:
            initial_states, *_ = heldout_scenarios
            self.policy_network.standardize(self.agent.tensors(initial_states))
        else:
            self.load_state(state)
        self.fitted_network.load_state_dict(self.policy_network.state_dict())
        heldout_costs = self.agent.path_costs(self.policy_network, heldout_scenarios)
        data, sizes, without_update = None, [], 0
        while self.iteration < max_iterations and without_update < max_iterations_without_update:
            start = time.time()
            self.iteration += 1
            self.iteration_coefficients.append(network_coefficients(self.policy_network))
            self.rng = np.random.default_rng([self.agent.seed, 0, _TRAINING_STREAM, self.iteration])

            scenarios = draw_scenarios(self.iteration)
            if not follow_rejected_policy:
                self.fitted_network.load_state_dict(self.policy_network.state_dict())
            states, t = self.sampled_states(scenarios, sampling_interval)
            self.fitted_network.load_state_dict(self.policy_network.state_dict())
            new = states, *self.policy_evaluation(scenarios, states, t, branch_interval, path_groups)
            sizes.append([len(rows) for rows in new])
            data = [np.concatenate(rows) for rows in zip(data, new)] if data else new
            states, first_states, costs, weights, groups = data
            self.share_of_steps = 1 if more_gradient_steps else sizes[-1][0] / len(states)
            if self.iteration == 1:
                self.fitted_network.standardize(self.agent.tensors(states))
                self.value_network.standardize(self.agent.tensors(states))
            outputs = self.fit_value_function(first_states, costs, weights, groups, value_epochs, batch_size,
                                              value_learning_rate, complete_costs)
            uncovered_states = states[:0]
            if self.iteration > 1 and hold_uncovered_states:
                uncovered_states = self.uncovered_states(other_scenarios, states)
            self.policy_update(states, uncovered_states, policy_epochs, batch_size, policy_learning_rate,
                               keep_present_action, outputs if path_groups > 1 else None)

            step, network, step_costs, bound = self.select_step(heldout_scenarios, heldout_costs, steps)
            change, standard_error = mean_and_standard_error(torch.from_numpy(step_costs - heldout_costs))
            accepted = bound < 0
            if accepted:
                self.policy_network.load_state_dict(network.state_dict())
                self.fitted_network.load_state_dict(network.state_dict())
                heldout_costs = step_costs
            without_update = 0 if accepted else without_update + 1

            self.log.append({
                'iteration': self.iteration, 'sampled_states': len(states), 'later_periods': len(first_states),
                'accepted': int(accepted), 'step': step, 'heldout_cost': float(heldout_costs.mean()),
                'heldout_change': change, 'heldout_standard_error': standard_error, 'seconds': time.time() - start})
            print('Coupled rollouts: ' + ', '.join(f'{key} {value:.6g}' for key, value in self.log[-1].items()),
                  flush=True)
            if accepted and checkpoint is not None:
                checkpoint(self.get_state(finished=False))

            if kept_data == 'half':
                sizes = sizes[max(len(sizes) - self.iteration // 2, 0):]
                data = [rows[len(rows) - number:]
                        for rows, number in zip(data, np.sum(sizes, axis=0))] if sizes else None
            elif accepted and kept_data == 'none':
                data = None
            elif accepted and kept_data == 'share':
                kept, kept_periods = (self.rng.random(len(rows)) >= step for rows in (states, first_states))
                data = [states[kept], *(rows[kept_periods] for rows in data[1:])]
        state = self.get_state(finished=True)
        if checkpoint is not None:
            checkpoint(state)
        return state
