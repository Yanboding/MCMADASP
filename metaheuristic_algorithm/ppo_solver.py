import copy
import ctypes
import os
import time

import numpy as np
import torch

from importance_sampling import Terminal, arrays_from_sample_paths

# The random number generator of a training is default_rng([seed, 0, _TRAINING_STREAM]). The agent takes other
# streams of the same seed for the initial parameters of the networks.
_TRAINING_STREAM = 1


def last_rows_of_scenarios(scenarios):
    """True at the last row of every scenario, for rows sorted by scenario."""
    return torch.cat([scenarios[1:] != scenarios[:-1], scenarios.new_ones(1, dtype=torch.bool)])


def mean_and_standard_error(costs):
    """The mean of the costs and its standard error, which is 0 for one cost."""
    if len(costs) < 2:
        return float(costs.mean()), 0.0
    return float(costs.mean()), float(costs.std(correction=1)) / len(costs) ** 0.5


def cost_to_go(costs, weights, scenarios):
    """Step 1. The cost that a scenario incurs from every visited state onward.

    The rows are the visited pairs, sorted by scenario and in path order. ``weights`` holds, for every
    row, the likelihood ratio factor of its period. The cost of a later period is multiplied by the
    ratio of its factor to the factor of the period of the row.
    """
    from_row_onward = torch.flip(torch.cumsum(torch.flip(costs * weights, (0,)), 0), (0,))
    last_rows = torch.nonzero(last_rows_of_scenarios(scenarios))[:, 0]
    after_scenario = torch.cat([from_row_onward, from_row_onward.new_zeros(1)])[last_rows + 1]
    rows_per_scenario = torch.diff(last_rows, prepend=last_rows.new_full((1,), -1))
    return (from_row_onward - torch.repeat_interleave(after_scenario, rows_per_scenario)) / weights


def advantage_estimates(values, costs, end_of_period, next_period_values, discount_factor):
    """Step 3. The action value of the selected action minus the value of the visited state.

    ``values`` holds the value function approximation at the visited states. A row that does not end
    its period leads to the state of the next row. A row that ends its period leads to the next
    period, and ``next_period_values`` holds the expected value of its first state.
    """
    same_period_rows = torch.nonzero(~end_of_period)[:, 0]
    following_values = torch.empty_like(values)
    following_values[same_period_rows] = values[same_period_rows + 1]
    following_values[end_of_period] = discount_factor * next_period_values
    return costs + following_values - values


def martingale_cv(mean_action_values, selected_action_values, costs, values, end_of_period, weights, scenarios):
    """Step 1 with the penalty. The martingale control variate of every row: the mean of the action value
    over the atomic actions under the policy of Step 1, minus the atomic cost of the selected action, minus
    the value after it. After a booking action the value after it is the action value of the selected action
    minus its atomic cost. After the end-of-period action it is the value function approximation at the next
    row of the scenario, the first state of the next period, multiplied by the ratio of the likelihood ratio
    factors of the two periods. After the last row of a scenario nothing is subtracted.
    """
    following_values = torch.cat([values[1:] * weights[1:] / weights[:-1], values.new_zeros(1)])
    following_values[last_rows_of_scenarios(scenarios)] = 0.0
    following_values = torch.where(end_of_period, following_values, selected_action_values - costs)
    return mean_action_values - costs - following_values


def clipped_objective(ratios, advantages, weights, clip_parameter):
    """Step 3. The sum over the visited pairs of weight * ratio * advantage estimate, where the ratio
    is replaced by max(ratio, 1 - clip_parameter) when the advantage estimate is nonnegative and by
    min(ratio, 1 + clip_parameter) when it is negative."""
    replaced_ratios = torch.where(
        advantages >= 0,
        torch.clamp(ratios, min=1.0 - clip_parameter),
        torch.clamp(ratios, max=1.0 + clip_parameter),
    )
    return torch.sum(weights * replaced_ratios * advantages)


def feasible_log_probabilities(scores, feasible):
    """Log of the softmax of the scores over the feasible entries. Infeasible entries get -inf."""
    return torch.log_softmax(scores.masked_fill(~feasible, float('-inf')), dim=-1)


class FeasibleEntries:
    """The visited pairs of Step 3 with the penalty, with the feasible atomic actions of all rows in flat
    tensors in row order, so that the objective does its work on the feasible atomic actions only."""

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
        """The positions in the flat tensors of the feasible atomic actions of the rows, and the position in
        rows of the row of each."""
        counts = self.counts[rows]
        batch_rows = torch.repeat_interleave(torch.arange(len(rows)), counts)
        offsets = torch.cumsum(counts, 0) - counts
        return self.starts[rows][batch_rows] + torch.arange(len(batch_rows)) - offsets[batch_rows], batch_rows


def objective_with_penalty(policy_network, entries, rows, clip_parameter):
    """Step 3 with the penalty: the objective of the rows of entries, or of all rows for rows None. An atomic
    action that is not feasible has ratio 1 and first part 0 and adds nothing, so the sums run over the
    feasible atomic actions. First part: every feasible atomic action, with its probability under the
    policy of Step 1 and its own ratio. Second part: the selected action alone."""
    if rows is None:
        rows, positions, batch_rows = slice(None), slice(None), entries.entry_rows
    else:
        positions, batch_rows = entries.positions(rows)
    scores = policy_network(entries.features[rows])
    row_number = len(scores)
    # The log of the softmax of the scores over the feasible atomic actions of every row.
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
    """The number of performance cores of a Mac, read from the kernel without starting a process, or None."""
    try:
        count = ctypes.c_int(0)
        size = ctypes.c_size_t(ctypes.sizeof(count))
        failed = ctypes.CDLL(None).sysctlbyname(
            b'hw.perflevel0.physicalcpu', ctypes.byref(count), ctypes.byref(size), None, ctypes.c_size_t(0))
    except (AttributeError, OSError):
        return None
    return count.value if failed == 0 and count.value > 0 else None


def available_threads():
    """The number of threads that the gradient steps may use: the CPU budget of the job, MCMADASP_CPU_BUDGET,
    else the cores this process may run on, else the performance cores of the machine, else all its cores. On
    an Apple M2 the update is fastest with the 4 performance cores; 8 threads are not faster."""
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
    """Runs function with update_threads threads of PyTorch, and then with the threads of before."""
    threads = torch.get_num_threads()
    torch.set_num_threads(update_threads)
    try:
        return function()
    finally:
        torch.set_num_threads(threads)


class PPOSolver:
    """Proximal policy optimization for a cost-minimizing randomized policy.

    ``policy_network`` maps the features of a state to one score per action, and the softmax of the
    scores over the feasible actions gives the action probabilities. ``value_network`` maps the
    features of a state to the value function approximation. The caller builds both networks, and
    ``solve`` updates them.

    ``is_cv_included=True`` runs the PPO algorithm with the penalty, which includes the martingale control
    variate.
    """

    VALUE_TARGET_OFFSET = 'target_offset'
    VALUE_TARGET_SCALE = 'target_scale'

    def __init__(self, policy_network, value_network, discount_factor,
                 value_learning_rate=1e-3, policy_learning_rate=3e-4, is_cv_included=False):
        self.policy_network = policy_network
        self.value_network = value_network
        self.discount_factor = float(discount_factor)
        self.is_cv_included = bool(is_cv_included)
        self.policy_optimizer = torch.optim.Adam(policy_network.parameters(), lr=policy_learning_rate)
        # An affine value function approximation is fitted exactly, without gradient steps.
        self.affine_value_layer = _single_linear_layer(value_network)
        self.value_optimizer = None
        if self.affine_value_layer is None:
            self.value_optimizer = torch.optim.Adam(value_network.parameters(), lr=value_learning_rate)
        # The value network is fitted to (cost to go - offset) / scale. Both are set by the first fit.
        self.value_target_offset = None
        self.value_target_scale = None
        self.iteration = 0
        self.log = []
        # The random number generator of the training. solve defines it once, from the seed of the agent, and a
        # training that is continued takes the state of the generator from the saved state.
        self.rng = None
        # scenarios='fixed': the scenarios of the first iteration (lengths, arrivals, factors, initial states).
        self._fixed_scenarios = None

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

    def value(self, features):
        """The value function approximation at the states with these features. Before the first fit it is the
        output of the value network with its initial parameters."""
        with torch.no_grad():
            output = self.value_network(features).squeeze(-1)
        if self.value_target_offset is None:
            return output
        return self.value_target_offset + self.value_target_scale * output

    def simulate(self, agent, scenarios, sample_path_number, sample_path_proposal, initial_state_sampler):
        """Step 1. Runs the sample paths of one iteration with the current policy network: every pass takes one
        atomic action in every sample path that is still running.
        Returns seven tensors with one row per visited pair, sorted by scenario and in path order:

            states             the visited states (u, v, w)
            feasible           the feasible atomic actions at every state
            actions            the selected atomic actions
            log_probabilities  the log of their probabilities under the policy. With the martingale control
                               variate: the log probabilities of all atomic actions, one column per atomic
                               action, and -inf where the atomic action is not feasible
            costs              the atomic costs
            scenario_index     the scenario of every row
            weights            the likelihood ratio factor of the period of every row
        """
        horizon, end = agent.env.planning_horizon, agent.end_of_period_action

        # The scenarios of the iteration. Scenario omega has tau = lengths[omega] periods. Row t - 1 of its arrivals
        # is observed after period t, and factors[omega, t - 1] is the likelihood ratio factor of period t.
        # initial_states holds the initial state (u, v, w) of every sample path, one row each.
        # scenarios='fixed': the scenarios are drawn once, in the first iteration, and saved. Every later iteration
        # takes the saved ones. A training that is continued draws them again, from the start of the stream.
        from_first = scenarios == 'fixed' and self.iteration > 0
        if from_first and self._fixed_scenarios is not None:
            lengths, arrivals, factors, initial_states = self._fixed_scenarios
        else:
            generator = agent.env.arrival_generator
            generator_rng = generator.rng
            generator.rng = np.random.default_rng([agent.seed, 0, _TRAINING_STREAM]) if from_first else self.rng
            try:
                paths = sample_path_proposal.sample_paths(
                    arrival_generator=generator,
                    size=sample_path_number,
                    target_discount_factor=self.discount_factor,
                )
            finally:
                generator.rng = generator_rng
            if any(path.terminal == Terminal.TRUNCATED for path in paths):
                raise ValueError(
                    "The sample path proposal gives a truncated sample path. The cost from a visited state "
                    "onward has no term for the periods after the truncation, so PPO needs a proposal "
                    "without truncation.")
            if any(path.length < 1 for path in paths):
                raise ValueError("Every sample path needs at least one period.")
            lengths, arrivals, factors = map(torch.from_numpy, arrays_from_sample_paths(paths, agent.env.num_types))
            sampled_states = initial_state_sampler(0 if from_first else self.iteration, sample_path_number)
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
                # The first atomic action whose cumulative probability exceeds the uniform draw. An action of
                # probability zero is never drawn.
                cumulative = torch.cumsum(torch.exp(log_probabilities), dim=1)
                draws = torch.from_numpy(self.rng.random(len(running))) * cumulative[:, -1]
                actions = torch.clamp(torch.searchsorted(cumulative, draws[:, None], right=True)[:, 0], max=end)
                ends = actions == end

                # Both successors of every row, and the atomic action selects one: after the booking action
                # (the end-of-period rows book action 0 here, and its result is not used), and after the
                # end-of-period action, where the arrivals of the period are added to the waitlist. Computing
                # both for all rows takes fewer tensor operations than splitting the rows (about 5% of a pass).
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
                # The PPO algorithm with the penalty needs the log probability of every atomic action.
                columns['log_probabilities'].append(
                    log_probabilities if self.is_cv_included else log_probabilities.gather(1, actions[:, None])[:, 0])
                columns['costs'].append(costs)
                columns['scenario_index'].append(running)
                columns['weights'].append(factors[running, periods - 1])
                running = running[~ends | (periods < lengths[running])]

            # Each column is released once it is sorted, so that the table is not held twice.
            order = torch.argsort(torch.cat(columns['scenario_index']), stable=True)
            return tuple(torch.index_select(torch.cat(columns.pop(key)), 0, order) for key in list(columns))

    def fit_value_function(self, features, targets, value_epochs, batch_size, update_threads):
        """Step 2. Returns the sum of squared errors after the fit."""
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
        """The advantage estimates of Step 3 without the martingale control variate, with the current value
        function approximation: the action value of the selected action minus the value of the visited state.
        The action value of the end-of-period action takes the expectation over the arrival vector of the next
        period. The arrival vectors of a row have equal weights, or the weights that the value network gives.
        They are drawn when arrival_sample_number is given."""
        end_of_period = actions == agent.end_of_period_action
        with torch.no_grad():
            # One entry per row that ends its period, of shape (rows that end a period, arrival vectors, features).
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
        """Gradient steps on objective(rows) of the rows of a batch, divided by their number. Returns the
        objective of all rows, objective(None), after the steps."""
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
        """Step 3. Policy update. Returns the clipped objective after the update.

        Without the martingale control variate, log_probabilities and advantages hold the log probability and
        the advantage estimate of the selected action. With it, log_probabilities holds the log probabilities of
        all atomic actions, and advantages the two parts of the advantage estimate. The first is known for every
        atomic action: its action value minus the mean action value under the policy of Step 1. The second is
        known for the selected action: the penalized policy-path cost minus the mean action value.
        """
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
        """Runs the iterations up to max_iterations and returns the state after the last one.

        ``agent`` gives the atomic problem: the seed, the feasible atomic actions, the states after a booking
        action and after the end-of-period action, and the action values. sample_path_number,
        sample_path_proposal and initial_state_sampler give the scenarios of an iteration. scenarios: 'new'
        draws the scenarios of every iteration anew, and 'fixed' keeps those of the first iteration.
        arrival_sample_number: the number of sampled arrival vectors in the expectation over the arrival vector
        of the next period, or None for the sum over every arrival vector.

        ``state`` continues the training from a state that ``solve`` returned or gave to ``checkpoint``, with
        the random numbers that the training would have drawn without the interruption.
        update_threads: the number of threads of PyTorch during the action values of Step 1, the fit of the value
        network and the gradient steps of the policy update. None: all available cores.
        """
        update_threads = available_threads() if update_threads is None else int(update_threads)
        if state is not None:
            self.load_state(state)
        if self.rng is None:
            # One generator draws everything of the training in turn: the scenarios, the atomic actions, the
            # arrival vectors of a sampled expectation and the batches of the gradient steps.
            self.rng = np.random.default_rng([agent.seed, 0, _TRAINING_STREAM])
        while self.iteration < max_iterations:
            start = time.time()

            # Step 1. Policy evaluation.
            states, feasible, actions, log_probabilities, costs, scenario_index, weights = self.simulate(
                agent, scenarios, sample_path_number, sample_path_proposal, initial_state_sampler)
            features = states / agent.feature_scale
            policy_path_costs = cost_to_go(costs, weights, scenario_index)
            if self.is_cv_included:
                # The value function approximation is the one that Step 2 of the previous iteration fitted. In the
                # first iteration it is the value network with its initial parameters. Step 1 uses it at the first
                # states of the periods only: the first row of every scenario and the row after every
                # end-of-period action.
                values = self.value(features)
                end_of_period = actions == agent.end_of_period_action
                period_starts = torch.cat([torch.tensor([True]), end_of_period[:-1]])
                action_values = _with_update_threads(lambda: agent._action_values(
                    states, feasible, self.value, self.rng, self.value_network, arrival_sample_number), update_threads)
                # mul_ writes the products into the matrix of the probabilities, which saves a second matrix of
                # that size.
                mean_action_values = torch.exp(log_probabilities).mul_(action_values).sum(dim=1)
                # The penalized policy-path cost of a row: the sum of the atomic cost plus the martingale control
                # variate over the row and the later rows of its scenario, with the factors of the policy-path cost.
                penalized_costs = cost_to_go(
                    costs + martingale_cv(mean_action_values, action_values.gather(1, actions[:, None])[:, 0], costs,
                                          values, end_of_period, weights, scenario_index),
                    weights, scenario_index)

            # Step 2. Value function approximation, with the penalty at the first states of the periods.
            targets = penalized_costs if self.is_cv_included else policy_path_costs
            rows = period_starts if self.is_cv_included else slice(None)
            value_fit = self.fit_value_function(features[rows], targets[rows], value_epochs, batch_size, update_threads)

            # Step 3. Policy update.
            if self.is_cv_included:
                advantages = (action_values - mean_action_values[:, None], penalized_costs - mean_action_values)
            else:
                advantages = self.estimate_advantages(agent, states, features, actions, costs, arrival_sample_number)
            objective = self.update_policy(
                features, feasible, actions, log_probabilities, advantages, weights, clip_parameter, policy_epochs,
                batch_size, update_threads)

            # The row after the last row of a scenario is the first row of the next one.
            last_rows = torch.nonzero(last_rows_of_scenarios(scenario_index))[:, 0]
            first_rows = torch.cat([last_rows.new_zeros(1), last_rows[:-1] + 1])
            self.iteration += 1
            row = {'iteration': self.iteration, 'seconds': time.time() - start}
            row['policy_cost'], row['policy_cost_standard_error'] = mean_and_standard_error(
                policy_path_costs[first_rows])
            if self.is_cv_included:
                # The penalized policy-path cost at the first state of every scenario.
                row['penalized_policy_cost'], row['penalized_policy_cost_standard_error'] = (
                    mean_and_standard_error(penalized_costs[first_rows]))
                # How much of the variance of the penalized policy-path cost at the first states of the periods the
                # value function approximation of Step 1 explains; at most 1, and below 0 it adds variance.
                variance = torch.var(targets[rows])
                row['explained_variance'] = float(
                    1.0 - torch.var(targets[rows] - values[rows]) / variance) if variance > 0 else float('nan')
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
