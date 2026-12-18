import copy
import ctypes
import os
import time

import numpy as np
import torch

from importance_sampling import Terminal, arrays_from_sample_paths

_TRAINING_STREAM = 1
_SAMPLE_PATH_STREAM = 3


def iteration_sample_paths(agent, sample_path_proposal, iteration, size, discount_factor):
    generator = agent.env.arrival_generator
    generator_rng = generator.rng
    generator.rng = np.random.default_rng([agent.seed, 0, _SAMPLE_PATH_STREAM, iteration])
    try:
        return sample_path_proposal.sample_paths(arrival_generator=generator, size=size,
                                                 target_discount_factor=discount_factor)
    finally:
        generator.rng = generator_rng


def last_rows_of_scenarios(scenarios):
    if bool((scenarios[1:] < scenarios[:-1]).any()):
        raise ValueError("The rows must be sorted by scenario.")
    return torch.cat([scenarios[1:] != scenarios[:-1], scenarios.new_ones(1, dtype=torch.bool)])


def mean_and_standard_error(costs):
    if len(costs) < 2:
        return float(costs.mean()), 0.0
    return float(costs.mean()), float(costs.std(correction=1)) / len(costs) ** 0.5


def cost_to_go(costs, weights, scenarios):
    from_row_onward = torch.flip(torch.cumsum(torch.flip(costs * weights, (0,)), 0), (0,))
    last_rows = torch.nonzero(last_rows_of_scenarios(scenarios))[:, 0]
    after_scenario = torch.cat([from_row_onward, from_row_onward.new_zeros(1)])[last_rows + 1]
    rows_per_scenario = torch.diff(last_rows, prepend=last_rows.new_full((1,), -1))
    return (from_row_onward - torch.repeat_interleave(after_scenario, rows_per_scenario)) / weights


def advantage_estimates(values, costs, end_of_period, next_period_values, discount_factor):
    same_period_rows = torch.nonzero(~end_of_period)[:, 0]
    following_values = torch.empty_like(values)
    following_values[same_period_rows] = values[same_period_rows + 1]
    following_values[end_of_period] = discount_factor * next_period_values
    return costs + following_values - values


def martingale_cv(mean_action_values, costs, values, weights, scenarios):
    following_values = torch.cat([values[1:] * weights[1:] / weights[:-1], values.new_zeros(1)])
    following_values[last_rows_of_scenarios(scenarios)] = 0.0
    return mean_action_values - costs - following_values


def clipped_objective(ratios, advantages, weights, clip_parameter):
    replaced_ratios = torch.where(
        advantages >= 0,
        torch.clamp(ratios, min=1.0 - clip_parameter),
        torch.clamp(ratios, max=1.0 + clip_parameter),
    )
    return torch.sum(weights * replaced_ratios * advantages)


def feasible_log_probabilities(scores, feasible):
    return torch.log_softmax(scores.masked_fill(~feasible, float('-inf')), dim=-1)


class FeasibleEntries:
    def __init__(self, features, feasible, actions, old_log_probabilities, first_parts, second_parts, weights):
        self.features = features
        self.actions = actions
        self.second_parts = second_parts
        self.weights = weights
        self.row_number = len(features)
        self.entry_rows, self.entry_actions = torch.nonzero(feasible, as_tuple=True)
        self.counts = feasible.sum(dim=1)
        self.starts = torch.cumsum(self.counts, 0) - self.counts
        self.old_log_probabilities = old_log_probabilities[self.entry_rows, self.entry_actions]
        self.old_probabilities = torch.exp(self.old_log_probabilities)
        self.first_parts = first_parts[self.entry_rows, self.entry_actions]
        self.selected_feasible = feasible.gather(1, actions.unsqueeze(1)).squeeze(1)
        self.selected_old_log_probabilities = old_log_probabilities.gather(1, actions.unsqueeze(1)).squeeze(1)

    def positions(self, rows):
        counts = self.counts[rows]
        batch_rows = torch.repeat_interleave(torch.arange(len(rows)), counts)
        offsets = torch.cumsum(counts, 0) - counts
        return self.starts[rows][batch_rows] + torch.arange(len(batch_rows)) - offsets[batch_rows], batch_rows


def objective_with_penalty(policy_network, entries, rows, clip_parameter):
    if rows is None:
        rows, positions, batch_rows = slice(None), slice(None), entries.entry_rows
    else:
        positions, batch_rows = entries.positions(rows)
    scores = policy_network(entries.features[rows])
    row_number = len(scores)
    entry_scores = scores[batch_rows, entries.entry_actions[positions]]
    maxima = torch.full((row_number,), float('-inf'), dtype=scores.dtype).scatter_reduce(
        0, batch_rows, entry_scores.detach(), 'amax')
    shifted = entry_scores - maxima[batch_rows]
    log_sums = torch.log(torch.zeros(row_number, dtype=scores.dtype).index_add(0, batch_rows, torch.exp(shifted)))
    log_probabilities = shifted - log_sums[batch_rows]
    ratios = torch.exp(torch.clamp(log_probabilities - entries.old_log_probabilities[positions], max=50.0))

    actions = entries.actions[rows]
    selected = (scores.gather(1, actions.unsqueeze(1)).squeeze(1) - maxima) - log_sums
    changes = torch.where(entries.selected_feasible[rows], selected - entries.selected_old_log_probabilities[rows],
                          torch.zeros_like(selected))
    selected_ratios = torch.exp(torch.clamp(changes, max=50.0))
    weights = entries.weights[rows]
    return (clipped_objective(ratios, entries.first_parts[positions],
                              weights[batch_rows] * entries.old_probabilities[positions], clip_parameter)
            + clipped_objective(selected_ratios, entries.second_parts[rows], weights, clip_parameter))


def _performance_cores():
    try:
        count = ctypes.c_int(0)
        size = ctypes.c_size_t(ctypes.sizeof(count))
        failed = ctypes.CDLL(None).sysctlbyname(
            b'hw.perflevel0.physicalcpu', ctypes.byref(count), ctypes.byref(size), None, ctypes.c_size_t(0))
    except (AttributeError, OSError):
        return None
    return count.value if failed == 0 and count.value > 0 else None


def available_threads():
    budget = os.environ.get('MCMADASP_CPU_BUDGET')
    if budget is not None:
        if int(budget) < 1:
            raise ValueError('MCMADASP_CPU_BUDGET must be positive')
        return int(budget)
    if hasattr(os, 'sched_getaffinity'):
        return len(os.sched_getaffinity(0))
    return _performance_cores() or os.cpu_count() or 1


def network_coefficients(network):
    return {name: value.detach().cpu().numpy().copy() for name, value in network.state_dict().items()}


def load_network_coefficients(network, coefficients):
    state = network.state_dict()
    missing = set(state) - set(coefficients)
    if missing:
        raise ValueError(f"coefficients are missing for {sorted(missing)}")
    network.load_state_dict({
        name: torch.as_tensor(np.asarray(coefficients[name]), dtype=value.dtype).reshape(value.shape)
        for name, value in state.items()})


def _single_linear_layer(network):
    layers = [module for module in network.modules() if not list(module.children())]
    if (len(layers) == 1 and isinstance(layers[0], torch.nn.Linear)
            and layers[0].out_features == 1 and layers[0].bias is not None):
        return layers[0]
    return None


def _batches(size, batch_size, rng):
    order = torch.from_numpy(rng.permutation(size))
    return [order[start:start + batch_size] for start in range(0, size, batch_size)]


def _with_update_threads(function, update_threads):
    threads = torch.get_num_threads()
    torch.set_num_threads(update_threads)
    try:
        return function()
    finally:
        torch.set_num_threads(threads)


class PPOSolver:
    VALUE_TARGET_OFFSET = 'target_offset'
    VALUE_TARGET_SCALE = 'target_scale'

    def __init__(self, policy_network, value_network, discount_factor,
                 value_learning_rate=1e-3, policy_learning_rate=3e-4, is_cv_included=False):
        self.policy_network = policy_network
        self.value_network = value_network
        self.discount_factor = float(discount_factor)
        self.is_cv_included = bool(is_cv_included)
        self.policy_optimizer = torch.optim.Adam(policy_network.parameters(), lr=policy_learning_rate)
        self.affine_value_layer = _single_linear_layer(value_network)
        self.value_optimizer = None
        if self.affine_value_layer is None:
            self.value_optimizer = torch.optim.Adam(value_network.parameters(), lr=value_learning_rate)
        self.value_target_offset = None
        self.value_target_scale = None
        self.iteration = 0
        self.log = []
        self.rng = None
        self._fixed_scenarios = None
        self.iteration_coefficients = []

    def get_state(self, max_iterations):
        value_coefficients = network_coefficients(self.value_network)
        if self.value_target_offset is not None:
            value_coefficients[self.VALUE_TARGET_OFFSET] = np.array(self.value_target_offset)
            value_coefficients[self.VALUE_TARGET_SCALE] = np.array(self.value_target_scale)
        return {
            'policy_coefficients': network_coefficients(self.policy_network),
            'value_coefficients': value_coefficients,
            'optimizer_state': {
                'policy': copy.deepcopy(self.policy_optimizer.state_dict()),
                'value': None if self.value_optimizer is None else copy.deepcopy(self.value_optimizer.state_dict()),
            },
            'iteration': self.iteration,
            'finished': self.iteration >= max_iterations,
            'log': [dict(row) for row in self.log],
            'rng_state': self.rng.bit_generator.state,
            'iteration_coefficients': copy.deepcopy(self.iteration_coefficients),
        }

    def load_state(self, state):
        load_network_coefficients(self.policy_network, state['policy_coefficients'])
        value_coefficients = dict(state['value_coefficients'])
        if self.VALUE_TARGET_OFFSET in value_coefficients:
            self.value_target_offset = float(value_coefficients.pop(self.VALUE_TARGET_OFFSET))
            self.value_target_scale = float(value_coefficients.pop(self.VALUE_TARGET_SCALE))
        load_network_coefficients(self.value_network, value_coefficients)
        optimizer_state = state.get('optimizer_state') or {}
        if optimizer_state.get('policy') is not None:
            self.policy_optimizer.load_state_dict(copy.deepcopy(optimizer_state['policy']))
        if self.value_optimizer is not None and optimizer_state.get('value') is not None:
            self.value_optimizer.load_state_dict(copy.deepcopy(optimizer_state['value']))
        self.iteration = int(state['iteration'])
        self.log = [dict(row) for row in state.get('log', [])]
        self.rng = np.random.default_rng()
        self.rng.bit_generator.state = state['rng_state']
        self.iteration_coefficients = copy.deepcopy(state['iteration_coefficients'])

    def value(self, features):
        with torch.no_grad():
            output = self.value_network(features).squeeze(-1)
        if self.value_target_offset is None:
            return output
        return self.value_target_offset + self.value_target_scale * output

    def simulate(self, agent, scenarios, sample_path_number, sample_path_proposal, initial_state_sampler):
        horizon, end = agent.env.planning_horizon, agent.end_of_period_action

        iteration = 1 if scenarios == 'fixed' else self.iteration + 1
        if scenarios == 'fixed' and self._fixed_scenarios is not None:
            lengths, arrivals, factors, initial_states = self._fixed_scenarios
        else:
            paths = iteration_sample_paths(agent, sample_path_proposal, iteration, sample_path_number,
                                           self.discount_factor)
            if any(path.terminal == Terminal.TRUNCATED for path in paths):
                raise ValueError(
                    "The sample path proposal gives a truncated sample path. The cost from a visited state "
                    "onward has no term for the periods after the truncation, so PPO needs a proposal "
                    "without truncation.")
            if any(path.length < 1 for path in paths):
                raise ValueError("Every sample path needs at least one period.")
            lengths, arrivals, factors = map(torch.from_numpy, arrays_from_sample_paths(paths, agent.env.num_types))
            sampled_states = initial_state_sampler(iteration, sample_path_number)
            if len(sampled_states) != sample_path_number:
                raise ValueError(
                    f"initial_state_sampler returned {len(sampled_states)} states for {sample_path_number} "
                    f"scenarios")
            initial_states = torch.tensor(np.array([np.concatenate(state) for state in sampled_states], dtype=float))
            if scenarios == 'fixed':
                self._fixed_scenarios = (lengths, arrivals, factors, initial_states)

        states = initial_states.clone()
        period = torch.ones(len(states), dtype=torch.int64)
        running = torch.arange(len(states), dtype=torch.int64)
        columns = {key: [] for key in (
            'states', 'feasible', 'actions', 'log_probabilities', 'costs', 'scenario_index', 'weights')}
        with torch.no_grad():
            while len(running):
                visited = states[running]
                feasible = agent._feasible(visited)
                log_probabilities = feasible_log_probabilities(
                    self.policy_network(visited / agent.feature_scale), feasible)
                cumulative = torch.cumsum(torch.exp(log_probabilities), dim=1)
                draws = torch.from_numpy(self.rng.random(len(running))) * cumulative[:, -1]
                actions = torch.clamp(torch.searchsorted(cumulative, draws[:, None], right=True)[:, 0], max=end)
                ends = actions == end

                periods = period[running]
                booked_states, booking_costs = agent._book(visited, torch.where(ends, 0, actions))
                next_period_states = agent._next_period_states(visited)
                next_period_states[:, 2 * horizon:] += arrivals[running, periods - 1]
                states[running] = torch.where(ends[:, None], next_period_states, booked_states)
                costs = torch.where(ends, visited[:, 2 * horizon:] @ agent.postponing_costs, booking_costs)
                period[running] += ends

                columns['states'].append(visited)
                columns['feasible'].append(feasible)
                columns['actions'].append(actions)
                columns['log_probabilities'].append(
                    log_probabilities if self.is_cv_included else log_probabilities.gather(1, actions[:, None])[:, 0])
                columns['costs'].append(costs)
                columns['scenario_index'].append(running)
                columns['weights'].append(factors[running, periods - 1])
                running = running[~ends | (periods < lengths[running])]

            order = torch.argsort(torch.cat(columns['scenario_index']), stable=True)
            return tuple(torch.index_select(torch.cat(columns.pop(key)), 0, order) for key in list(columns))

    def fit_value_function(self, features, targets, value_epochs, batch_size, update_threads):
        if self.value_target_offset is None:
            self.value_target_offset = float(targets.mean())
            scale = float(targets.std(correction=0))
            self.value_target_scale = scale if scale > 0 else 1.0
        standardized = (targets - self.value_target_offset) / self.value_target_scale

        if self.affine_value_layer is not None:
            design = torch.cat([features, features.new_ones((len(features), 1))], dim=1)
            solution = torch.linalg.lstsq(design, standardized[:, None], driver='gelsd').solution[:, 0]
            with torch.no_grad():
                self.affine_value_layer.weight.copy_(solution[:-1].reshape(1, -1))
                self.affine_value_layer.bias.copy_(solution[-1:])
        else:
            def steps():
                for _ in range(value_epochs):
                    for rows in _batches(len(targets), batch_size, self.rng):
                        errors = self.value_network(features[rows]).squeeze(-1) - standardized[rows]
                        loss = torch.mean(errors * errors)
                        self.value_optimizer.zero_grad()
                        loss.backward()
                        self.value_optimizer.step()

            _with_update_threads(steps, update_threads)
        return float(torch.sum((self.value(features) - targets) ** 2))

    def estimate_advantages(self, agent, states, features, actions, costs, arrival_sample_number):
        end_of_period = actions == agent.end_of_period_action
        with torch.no_grad():
            next_period_features, next_period_weights = self.value_network.expectation_over_arrivals(
                agent._next_period_states(states[end_of_period]), agent.feature_scale,
                agent.env.arrival_generator, arrival_sample_number, self.rng)
        rows, samples = next_period_features.shape[:2]
        next_period_values = self.value(next_period_features.reshape(rows * samples, -1)).reshape(rows, samples)
        if next_period_weights is None:
            next_period_values = next_period_values.mean(dim=1)
        else:
            next_period_values = next_period_values @ next_period_weights
        return advantage_estimates(
            values=self.value(features),
            costs=costs,
            end_of_period=end_of_period,
            next_period_values=next_period_values,
            discount_factor=self.discount_factor,
        )

    def _objective(self, features, feasible, actions, old_log_probabilities, advantages, weights, clip_parameter):
        log_probabilities = feasible_log_probabilities(self.policy_network(features), feasible)
        selected = log_probabilities.gather(1, actions.unsqueeze(1)).squeeze(1)
        ratios = torch.exp(selected - old_log_probabilities)
        return clipped_objective(ratios, advantages, weights, clip_parameter)

    def _minimize(self, objective, size, policy_epochs, batch_size, update_threads):
        def steps():
            for _ in range(policy_epochs):
                for rows in _batches(size, batch_size, self.rng):
                    loss = objective(rows) / len(rows)
                    self.policy_optimizer.zero_grad()
                    loss.backward()
                    self.policy_optimizer.step()
            with torch.no_grad():
                return float(objective(None))

        return _with_update_threads(steps, update_threads)

    def update_policy(self, features, feasible, actions, log_probabilities, advantages, weights, clip_parameter,
                      policy_epochs, batch_size, update_threads):
        if not self.is_cv_included:
            data = (features, feasible, actions, log_probabilities, advantages, weights)
            return self._minimize(
                lambda rows: self._objective(
                    *(tensor if rows is None else tensor[rows] for tensor in data), clip_parameter),
                len(data[0]), policy_epochs, batch_size, update_threads)
        first_parts, second_parts = advantages
        entries = FeasibleEntries(
            features=features,
            feasible=feasible,
            actions=actions,
            old_log_probabilities=log_probabilities,
            first_parts=first_parts,
            second_parts=second_parts,
            weights=weights,
        )
        return self._minimize(
            lambda rows: objective_with_penalty(self.policy_network, entries, rows, clip_parameter),
            entries.row_number, policy_epochs, batch_size, update_threads)

    def solve(self, agent, sample_path_number, sample_path_proposal, initial_state_sampler, scenarios='new',
              arrival_sample_number=None, max_iterations=200, clip_parameter=0.2, value_epochs=10,
              policy_epochs=10, batch_size=4096, checkpoint=None, checkpoint_every=10, state=None, verbose=True,
              update_threads=None):
        if scenarios not in ('new', 'fixed'):
            raise ValueError(f"scenarios must be 'new' or 'fixed'; got {scenarios!r}")
        update_threads = available_threads() if update_threads is None else int(update_threads)
        if state is not None:
            self.load_state(state)
        if self.rng is None:
            self.rng = np.random.default_rng([agent.seed, 0, _TRAINING_STREAM])
        while self.iteration < max_iterations:
            start = time.time()
            self.iteration_coefficients.append(network_coefficients(self.policy_network))

            states, feasible, actions, log_probabilities, costs, scenario_index, weights = self.simulate(
                agent, scenarios, sample_path_number, sample_path_proposal, initial_state_sampler)
            features = states / agent.feature_scale
            policy_path_costs = cost_to_go(costs, weights, scenario_index)
            if self.is_cv_included:
                values = self.value(features)
                action_values = agent._action_values(
                    states, feasible, self.value, self.rng, self.value_network, arrival_sample_number)
                mean_action_values = torch.exp(log_probabilities).mul_(action_values).sum(dim=1)
                penalized_costs = cost_to_go(
                    costs + martingale_cv(mean_action_values, costs, values, weights, scenario_index),
                    weights, scenario_index)

            targets = penalized_costs if self.is_cv_included else policy_path_costs
            value_fit = self.fit_value_function(features, targets, value_epochs, batch_size, update_threads)

            if self.is_cv_included:
                advantages = (action_values - mean_action_values[:, None], penalized_costs - values)
            else:
                advantages = self.estimate_advantages(agent, states, features, actions, costs, arrival_sample_number)
            objective = self.update_policy(
                features, feasible, actions, log_probabilities, advantages, weights, clip_parameter, policy_epochs,
                batch_size, update_threads)

            last_rows = torch.nonzero(last_rows_of_scenarios(scenario_index))[:, 0]
            first_rows = torch.cat([last_rows.new_zeros(1), last_rows[:-1] + 1])
            self.iteration += 1
            row = {'iteration': self.iteration, 'seconds': time.time() - start}
            row['policy_cost'], row['policy_cost_standard_error'] = mean_and_standard_error(
                policy_path_costs[first_rows])
            if self.is_cv_included:
                row['penalized_policy_cost'], row['penalized_policy_cost_standard_error'] = (
                    mean_and_standard_error(penalized_costs[first_rows]))
            row.update({
                'value_fit': value_fit,
                'clipped_objective': objective,
                'visited_pairs': int(len(targets)),
            })
            self.log.append(row)
            if verbose:
                penalized = ''
                if self.is_cv_included:
                    penalized = (f"with penalty {row['penalized_policy_cost']:.2f} +- "
                                 f"{row['penalized_policy_cost_standard_error']:.2f}, ")
                print(
                    f"PPO iteration {row['iteration']}/{max_iterations}: "
                    f"policy cost {row['policy_cost']:.2f} +- {row['policy_cost_standard_error']:.2f}, {penalized}"
                    f"value fit {row['value_fit']:.4g}, clipped objective {row['clipped_objective']:.4g}, "
                    f"{row['visited_pairs']} visited pairs, {row['seconds']:.1f}s", flush=True)
            if checkpoint is not None and (
                    self.iteration % checkpoint_every == 0 or self.iteration >= max_iterations):
                checkpoint(self.get_state(max_iterations))
        return self.get_state(max_iterations)
