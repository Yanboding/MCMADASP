import copy
import multiprocessing
import time

import numpy as np
import torch

from importance_sampling import Terminal, arrays_from_sample_paths
from metaheuristic_algorithm.ppo_solver import (_TRAINING_STREAM, _with_update_threads, available_threads,
                                                iteration_sample_paths, load_network_coefficients,
                                                network_coefficients)

_HELDOUT_STREAM = 2
_STATE_KEY_SEED = 20261213
CHUNK_PATHS = 32
FIRST_STEP = 2.0
ROUNDOFF = 1e-6
_SHARED = {}


def finish_period(agent, states):
    end, horizon = agent.end_of_period_action, agent.env.planning_horizon
    final = states.clone()
    costs = states.new_zeros(len(states))
    active, alive = states, torch.arange(len(states))
    with torch.no_grad():
        while len(alive):
            scores = agent.policy_network(active / agent.feature_scale)
            scores.masked_fill_(~agent._feasible(active), float('-inf'))
            actions = scores.argmax(dim=1)
            booking = actions != end
            final[alive[~booking]] = active[~booking]
            active, alive, actions = active[booking], alive[booking], actions[booking]
            if len(alive):
                active, booking_costs = agent._book(active, actions)
                costs[alive] += booking_costs
    return final, costs + final[:, 2 * horizon:] @ agent.postponing_costs


def next_period_first_states(agent, states, scenario, period, arrivals):
    horizon = agent.env.planning_horizon
    first = agent._next_period_states(states)
    first[:, 2 * horizon:] += arrivals[scenario, period - 1]
    return first


def greedy_cost(agent, states, scenario, period, scenarios):
    lengths, arrivals, factors = scenarios
    current, period = states.clone(), period.clone()
    total = states.new_zeros(len(states))
    running = torch.arange(len(states))
    while len(running):
        end_states, costs = finish_period(agent, current[running])
        total[running] += factors[scenario[running], period[running] - 1] * costs
        more = period[running] < lengths[scenario[running]]
        rows = running[more]
        current[rows] = next_period_first_states(agent, end_states[more], scenario[rows], period[rows], arrivals)
        period[rows] += 1
        running = rows
    return total


def state_keys(states):
    generator = torch.Generator().manual_seed(_STATE_KEY_SEED)
    coefficients = torch.randint(-2 ** 40, 2 ** 40, (2, states.shape[1]), generator=generator, dtype=torch.int64)
    integers = states.round().to(torch.int64)
    if len(integers) and int(integers.abs().max()) * int(coefficients.abs().sum(dim=1).max()) >= 2 ** 63:
        raise ValueError("The entries of the states are too large for exact int64 keys.")
    return integers @ coefficients.T


def share_with_workers(agent):
    _SHARED.update(agent=agent)


def worker_pool(workers):
    if workers <= 1:
        return None
    return multiprocessing.get_context('fork').Pool(workers, initializer=torch.set_num_threads, initargs=(1,))


def _map(pool, task, arguments):
    return list(map(task, arguments)) if pool is None else pool.map(task, arguments, chunksize=1)


def greedy_rows(agent, initial_states, scenarios):
    lengths, arrivals, factors = scenarios
    horizon, end = agent.env.planning_horizon, agent.end_of_period_action
    states = torch.tensor(np.array([np.concatenate(state) for state in initial_states], dtype=float))
    period = torch.ones(len(states), dtype=torch.int64)
    running = torch.arange(len(states))
    passes = []
    with torch.no_grad():
        while len(running):
            visited = states[running]
            feasible = agent._feasible(visited)
            scores = agent.policy_network(visited / agent.feature_scale).masked_fill(~feasible, float('-inf'))
            actions = scores.argmax(dim=1)
            ends = actions == end
            periods = period[running]
            booked, booking_costs = agent._book(visited, torch.where(ends, 0, actions))
            states[running] = torch.where(
                ends[:, None], next_period_first_states(agent, visited, running, periods, arrivals), booked)
            costs = torch.where(ends, visited[:, 2 * horizon:] @ agent.postponing_costs, booking_costs)
            period[running] += ends
            passes.append((visited, feasible, actions, costs, running, periods))
            running = running[~ends | (periods < lengths[running])]
    order = torch.argsort(torch.cat([rows[4] for rows in passes]), stable=True)
    states, feasible, actions, costs, scenario, period = (
        torch.index_select(torch.cat(column), 0, order) for column in zip(*passes))
    weights = factors[scenario, period - 1]
    path_costs = torch.zeros(len(initial_states), dtype=torch.float64).index_add_(0, scenario, weights * costs)
    return {'states': states, 'feasible': feasible, 'actions': actions, 'costs': costs, 'weights': weights,
            'scenario': scenario, 'period': period, 'path_costs': path_costs / factors[:, 0]}


def systematic_rows(scenario, booking, interval, rng):
    if bool((scenario[1:] < scenario[:-1]).any()):
        raise ValueError("The rows must be sorted by path.")
    paths = int(scenario.max()) + 1 if len(scenario) else 0
    start = torch.from_numpy(rng.integers(interval, size=paths))
    counted = torch.cumsum(booking.to(torch.int64), 0)
    first = torch.searchsorted(scenario, torch.arange(paths))
    before = torch.cat([counted.new_zeros(1), counted[:-1]])[first]
    rank = counted - 1 - before[scenario] - start[scenario]
    return booking & (rank >= 0) & (rank % interval == 0)


def sampled_rows(agent, rows, interval, rng):
    """The rows of the sampled states: every interval-th booking row of a path, and the rows where the greedy policy
    ends the period although a booking action is feasible. When these are more than the sampled booking rows, every
    m-th of them from a random start, with the smallest m that leaves at most as many."""
    end = agent.end_of_period_action
    booking = rows['actions'] != end
    sampled = systematic_rows(rows['scenario'], booking, interval, rng)
    early = torch.nonzero(~booking & rows['feasible'][:, :end].any(dim=1))[:, 0]
    count = int(sampled.sum())
    every = max(1, -(-len(early) // max(1, count)))
    sampled[early[int(rng.integers(every))::every][:count]] = True
    return sampled


def candidate_actions(agent, feasible, actions):
    candidates = feasible.clone()
    candidates[torch.arange(len(actions)), actions] = False
    return candidates


def interleaved_chunks(count):
    chunks = -(-count // CHUNK_PATHS)
    return [torch.arange(chunk, count, chunks) for chunk in range(chunks)]


def candidate_advantages(agent, rows, sampled, candidates, scenarios):
    lengths, arrivals, factors = scenarios
    end, horizon = agent.end_of_period_action, agent.env.planning_horizon
    states, actions, costs, weights = rows['states'], rows['actions'], rows['costs'], rows['weights']
    scenario, period = rows['scenario'], rows['period']
    advantages = torch.zeros(candidates.shape, dtype=torch.float64)
    branch_row, branch_action = torch.nonzero(candidates, as_tuple=True)
    branches = len(branch_row)
    if branches == 0:
        return advantages, 0, 0, np.zeros(0, dtype=np.int64)
    n = len(states)
    cumulative = torch.cumsum(weights * costs, 0)
    new_scenario = torch.ones(n, dtype=torch.bool)
    new_scenario[1:] = scenario[1:] != scenario[:-1]
    last_rows = torch.cat([torch.nonzero(new_scenario)[1:, 0] - 1, torch.tensor([n - 1])])
    last_of_row = last_rows[torch.cumsum(new_scenario.to(torch.int64), 0) - 1]

    k = sampled[branch_row]
    ends = branch_action == end
    state, candidate_cost = agent._book(states[k], torch.where(ends, 0, branch_action))
    candidate_cost = torch.where(ends, states[k][:, 2 * horizon:] @ agent.postponing_costs, candidate_cost)
    omega, branch_period, tau = scenario[k], period[k].clone(), lengths[scenario[k]]
    at_start = ends & (branch_period < tau)
    state[at_start] = next_period_first_states(agent, states[k][at_start], omega[at_start],
                                                       branch_period[at_start], arrivals)
    branch_period[at_start] += 1
    done = ends & ~at_start
    partial = torch.zeros(branches, dtype=torch.float64)
    rounds = torch.zeros(branches, dtype=torch.int64)
    visited = {}
    merged = [None] * branches
    first_rows = torch.nonzero(~new_scenario & torch.cat([torch.zeros(1, dtype=torch.bool), actions[:-1] == end]))[:, 0]
    for row, w, p, key in zip(first_rows.tolist(), scenario[first_rows].tolist(), period[first_rows].tolist(),
                              state_keys(states[first_rows]).tolist()):
        visited[(w, p, *key)] = (0, row, 0.0)
    while True:
        waiting = torch.nonzero(~done & at_start)[:, 0]
        if len(waiting):
            merging = []
            for branch, w, p, cost, key in zip(waiting.tolist(), omega[waiting].tolist(),
                                               branch_period[waiting].tolist(), partial[waiting].tolist(),
                                               state_keys(state[waiting]).tolist()):
                owner = visited.get((w, p, *key))
                if owner is None:
                    visited[(w, p, *key)] = (1, branch, cost)
                else:
                    merged[branch] = (owner, cost)
                    merging.append(branch)
            done[merging] = True
            at_start[waiting] = False
        running = torch.nonzero(~done)[:, 0]
        if len(running) == 0:
            break
        rounds[running] += 1
        end_states, period_costs = finish_period(agent, state[running])
        partial[running] += factors[omega[running], branch_period[running] - 1] * period_costs
        more = branch_period[running] < tau[running]
        done[running[~more]] = True
        continuing = running[more]
        state[continuing] = next_period_first_states(agent, end_states[more], omega[continuing],
                                                             branch_period[continuing], arrivals)
        branch_period[continuing] += 1
        at_start[continuing] = True

    total = partial.tolist()
    resolved = [m is None for m in merged]
    cumulative_list, last_of = cumulative.tolist(), last_of_row.tolist()
    before_list = [0.0] + cumulative_list[:-1]
    for branch in range(branches):
        stack = [branch]
        while stack:
            current = stack[-1]
            if resolved[current]:
                stack.pop()
                continue
            (kind, index, owner_partial), own_partial = merged[current]
            if kind == 1 and not resolved[index]:
                stack.append(index)
                continue
            if kind == 0:
                total[current] = own_partial + cumulative_list[last_of[index]] - before_list[index]
            else:
                total[current] = own_partial + total[index] - owner_partial
            resolved[current] = True
            stack.pop()
    total = torch.tensor(total, dtype=torch.float64)

    path_after = cumulative[last_of_row[k]] - cumulative[k]
    values = candidate_cost - costs[k] + (total - path_after) / weights[k]
    values[values.abs() < ROUNDOFF] = 0.0
    advantages[branch_row, branch_action] = values
    return advantages, branches, sum(m is not None for m in merged), rounds.numpy()


def arrivals_after_the_end(agent, scenarios, periods, rng):
    """The arrivals of the paths with new arrivals from the end of every path to periods periods after the longest."""
    lengths, arrivals, _ = scenarios
    extended = torch.cat([arrivals, arrivals.new_zeros((len(arrivals), periods, arrivals.shape[2]))], dim=1)
    after = torch.arange(extended.shape[1]) >= lengths[:, None] - 1
    extended[after] = agent.env.arrival_generator.rvs(int(after.sum()), rng, as_tensor=True)
    return extended


def truncated_advantages(agent, rows, sampled, candidates, arrivals, periods):
    """The advantages of the candidates from the costs of the sampled state's period and of the next periods, the j-th
    with weight discount_factor ** j. The work that is left after them pays the overtime cost of its day: every regular
    slot booked on a later day, and every slot of a waiting patient, as if the treatments started in the next period."""
    end, horizon, num_types = agent.end_of_period_action, agent.env.planning_horizon, agent.env.num_types
    every = torch.arange(len(sampled))
    actions = rows['actions'][sampled]
    compared = candidates.clone()
    compared[every, actions] = True
    row, action = torch.nonzero(compared, as_tuple=True)
    scenario, period = rows['scenario'][sampled][row], rows['period'][sampled][row]

    states = rows['states'][sampled][row]
    costs = states[:, 2 * horizon:] @ agent.postponing_costs
    booking = action != end
    booked, booking_costs = agent._book(states[booking], action[booking])
    states[booking], period_costs = finish_period(agent, booked)
    costs[booking] = booking_costs + period_costs
    for j in range(1, periods + 1):
        states, period_costs = finish_period(
            agent, next_period_first_states(agent, states, scenario, period + j - 1, arrivals))
        costs += agent.discount_factor ** j * period_costs
    slots_of_types = agent.booking_state_changes[:num_types, :horizon]
    costs += agent.discount_factor ** (periods + 1) * (
        states[:, 1:horizon] @ agent.overtime_costs[:horizon - 1]
        + states[:, 2 * horizon:] @ (slots_of_types @ agent.overtime_costs))

    advantages = torch.zeros(candidates.shape, dtype=torch.float64)
    advantages[row, action] = costs
    advantages = torch.where(candidates, advantages - advantages[every, actions][:, None], 0.0)
    advantages[advantages.abs() < ROUNDOFF] = 0.0
    return advantages


def shared_agent():
    if 'agent' not in _SHARED:
        raise RuntimeError("share_with_workers must give the worker processes the agent before a task runs.")
    return _SHARED['agent']


def _candidate_task(arguments):
    coefficients, initial_states, scenarios, seed, interval, advantage_periods = arguments
    agent = shared_agent()
    load_network_coefficients(agent.policy_network, coefficients)
    scenarios = tuple(map(torch.from_numpy, scenarios))
    rows = greedy_rows(agent, initial_states, scenarios)
    rng = np.random.default_rng(seed)
    sampled = torch.nonzero(sampled_rows(agent, rows, interval, rng))[:, 0]
    candidates = candidate_actions(agent, rows['feasible'][sampled], rows['actions'][sampled])
    if advantage_periods is None:
        advantages, _, coupled, _ = candidate_advantages(agent, rows, sampled, candidates, scenarios)
        compared_periods = scenarios[0][rows['scenario'][sampled]] - rows['period'][sampled] + 1
    else:
        arrivals = arrivals_after_the_end(agent, scenarios, advantage_periods, rng)
        advantages, coupled = truncated_advantages(agent, rows, sampled, candidates, arrivals, advantage_periods), 0
        compared_periods = torch.full((len(sampled),), advantage_periods + 1)
    return {'states': rows['states'][sampled].numpy(), 'feasible': rows['feasible'][sampled].numpy(),
            'actions': rows['actions'][sampled].numpy(), 'weights': rows['weights'][sampled].numpy(),
            'candidates': candidates.numpy(), 'advantages': advantages.numpy(),
            'compared_periods': compared_periods.numpy(), 'path_costs': rows['path_costs'].numpy(),
            'visited_pairs': len(rows['scenario']), 'branches': int(candidates.sum()), 'coupled': coupled}


def period_weights(scales, compared_periods):
    periods = compared_periods.to(torch.float64)
    used = scales > 0
    design = torch.stack([torch.ones(int(used.sum()), dtype=torch.float64), periods[used].log()], dim=1)
    slope = torch.linalg.lstsq(design, scales[used].log()[:, None], driver='gelsd').solution[1, 0]
    weights = periods ** slope
    return weights / weights.mean()


def heldout_paths(agent, sample_path_proposal, size, discount_factor, iteration):
    generator = agent.env.arrival_generator
    generator_rng = generator.rng
    generator.rng = np.random.default_rng([agent.seed, 0, _HELDOUT_STREAM, iteration])
    try:
        paths = sample_path_proposal.sample_paths(arrival_generator=generator, size=size,
                                                  target_discount_factor=discount_factor)
    finally:
        generator.rng = generator_rng
    return tuple(map(torch.from_numpy, arrays_from_sample_paths(paths, agent.env.num_types)))


def _heldout_task(arguments):
    coefficients, states, scenarios = arguments
    agent = shared_agent()
    load_network_coefficients(agent.policy_network, coefficients)
    size = len(states)
    return greedy_cost(agent, states, torch.arange(size), torch.ones(size, dtype=torch.int64), scenarios)


def heldout_costs(pool, coefficients, states, scenarios):
    lengths, arrivals, factors = scenarios
    chunks = interleaved_chunks(len(states))
    tasks = []
    for rows in chunks:
        longest = int(lengths[rows].max())
        tasks.append((coefficients, states[rows], (lengths[rows], arrivals[rows, :longest], factors[rows, :longest])))
    costs = torch.empty(len(states), dtype=torch.float64)
    costs[torch.cat(chunks)] = torch.cat(_map(pool, _heldout_task, tasks))
    return costs / factors[:, 0]


def paired_change(costs, reference):
    paired = costs - reference
    return float(paired.mean()), float(1.96 * paired.std(correction=1) / len(paired) ** 0.5)


def changed_greedy_actions(network, features, feasible, actions):
    with torch.no_grad():
        scores = network(features).masked_fill(~feasible, float('-inf'))
    return int((scores.argmax(dim=1) != actions).sum())


class PPOCandidateSolver:
    def __init__(self, policy_network, discount_factor, policy_learning_rate=3e-4, policy_step=1.0):
        self.policy_network = policy_network
        self.discount_factor = float(discount_factor)
        self.policy_learning_rate = float(policy_learning_rate)
        self.policy_step = float(policy_step)
        self.iteration = 0
        self.log = []
        self.rng = None
        self.costs_on_heldout = None
        self.iteration_coefficients = []
        self.kept = []

    def get_state(self, finished):
        return {
            'policy_coefficients': network_coefficients(self.policy_network),
            'iteration': self.iteration,
            'finished': finished,
            'log': [dict(row) for row in self.log],
            'rng_state': self.rng.bit_generator.state,
            'iteration_coefficients': copy.deepcopy(self.iteration_coefficients),
            'kept': [] if finished else [[column.numpy() for column in data] for data in self.kept],
        }

    def load_state(self, state):
        load_network_coefficients(self.policy_network, state['policy_coefficients'])
        self.iteration = int(state['iteration'])
        self.log = [dict(row) for row in state['log']]
        self.rng = np.random.default_rng()
        self.rng.bit_generator.state = state['rng_state']
        self.iteration_coefficients = copy.deepcopy(state['iteration_coefficients'])
        self.kept = [[torch.from_numpy(column) for column in data] for data in state['kept']]

    def policy_evaluation(self, agent, sample_path_number, sample_path_proposal, initial_state_sampler,
                          sampling_interval, advantage_periods, pool):
        paths = iteration_sample_paths(agent, sample_path_proposal, self.iteration, sample_path_number,
                                       self.discount_factor)
        if any(path.terminal == Terminal.TRUNCATED for path in paths):
            raise ValueError("The sample path proposal gives a truncated sample path. The rollout advantages follow "
                             "the paths to their end, so the training needs a proposal without truncation.")
        lengths, arrivals, factors = arrays_from_sample_paths(paths, agent.env.num_types)
        initial_states = initial_state_sampler(self.iteration, sample_path_number)
        chunks = interleaved_chunks(sample_path_number)
        seeds = self.rng.integers(2 ** 63 - 1, size=len(chunks))
        coefficients = network_coefficients(self.policy_network)
        tasks = []
        for rows, seed in zip(chunks, seeds):
            rows = rows.numpy()
            longest = int(lengths[rows].max())
            tasks.append((coefficients, [initial_states[row] for row in rows],
                          (lengths[rows], arrivals[rows, :longest], factors[rows, :longest]), int(seed),
                          sampling_interval, advantage_periods))
        chunks = _map(pool, _candidate_task, tasks)
        data = [torch.from_numpy(np.concatenate([chunk[key] for chunk in chunks])) for key in (
            'states', 'feasible', 'actions', 'weights', 'candidates', 'advantages', 'compared_periods')]
        if not len(data[0]):
            raise ValueError(f"No booking step of the {sample_path_number} sample paths was sampled: sampling_interval "
                             f"{sampling_interval} is larger than the booking steps of every path.")
        path_costs = np.concatenate([chunk['path_costs'] for chunk in chunks])
        branches = sum(chunk['branches'] for chunk in chunks)
        info = {
            'policy_cost': float(path_costs.mean()),
            'policy_cost_half_window': float(1.96 * path_costs.std(ddof=1) / np.sqrt(len(path_costs))),
            'visited_pairs': sum(chunk['visited_pairs'] for chunk in chunks),
            'sampled_states': len(data[0]),
            'candidate_pairs': branches,
            'improving_states': int((data[5].min(dim=1).values < 0).sum()),
            'coupled_fraction': sum(chunk['coupled'] for chunk in chunks) / branches if branches else 0.0,
        }
        return data, info

    def policy_update(self, features, actions, weights, candidates, advantages, compared_periods, policy_epochs,
                      batch_size, update_threads):
        scales = (advantages.abs() * candidates).sum(dim=1) / candidates.sum(dim=1).clamp(min=1)
        if not scales.any():
            return 0.0, 0
        weights = weights * period_weights(scales, compared_periods)
        fitted = candidates.clone()
        fitted[torch.arange(len(actions)), actions] = True
        with torch.no_grad():
            target = (self.policy_network(features)
                      - self.policy_step * advantages / torch.where(scales > 0, scales, 1)[:, None])
        order = torch.from_numpy(self.rng.permutation(len(features)))
        validation, training = order[:len(order) // 2], order[len(order) // 2:]
        start = network_coefficients(self.policy_network)

        def squares(rows):
            residuals = (self.policy_network(features[rows]) - target[rows]) ** 2
            return (weights[rows] * (residuals * fitted[rows]).sum(dim=1)).sum()

        def fit_epoch(optimizer, states):
            for rows in states[torch.from_numpy(self.rng.permutation(len(states)))].split(batch_size):
                optimizer.zero_grad()
                (squares(rows) / len(rows)).backward()
                optimizer.step()

        def fit_and_refit():
            optimizer = torch.optim.Adam(self.policy_network.parameters(), lr=self.policy_learning_rate)
            with torch.no_grad():
                values = [float(squares(validation))]
            for _ in range(policy_epochs):
                fit_epoch(optimizer, training)
                with torch.no_grad():
                    values.append(float(squares(validation)))
            epochs = int(np.argmin(values))
            load_network_coefficients(self.policy_network, start)
            optimizer = torch.optim.Adam(self.policy_network.parameters(), lr=self.policy_learning_rate)
            for _ in range(epochs):
                fit_epoch(optimizer, order)
            return values[epochs] / len(validation), epochs

        return _with_update_threads(fit_and_refit, update_threads)

    def step_search(self, pool, saved, features, feasible, actions, states, scenarios):
        fitted = network_coefficients(self.policy_network)
        costs = heldout_costs(pool, saved, states, scenarios)
        step, lowest, changes, selected = FIRST_STEP, np.inf, [], (0.0, 0, saved)
        while True:
            coefficients = {name: saved[name] + step * (fitted[name] - saved[name]) for name in saved}
            load_network_coefficients(self.policy_network, coefficients)
            changed = changed_greedy_actions(self.policy_network, features, feasible, actions)
            if changed == 0:
                break
            change, half_window = paired_change(heldout_costs(pool, coefficients, states, scenarios), costs)
            changes.append(change)
            if change + half_window >= lowest:
                break
            lowest = change + half_window
            selected = (step, changed, coefficients) if change < 0 else (0.0, 0, saved)
            step /= 2
        step, changed, coefficients = selected
        load_network_coefficients(self.policy_network, coefficients)
        return step, changed, changes

    def acceptance_test(self, pool, saved, states, scenarios):
        costs = heldout_costs(pool, network_coefficients(self.policy_network), states, scenarios)
        change, half_window = paired_change(costs, self.costs_on_heldout)
        accepted = change + half_window < 0
        if accepted:
            self.costs_on_heldout = costs
        else:
            load_network_coefficients(self.policy_network, saved)
        return accepted, change, half_window

    def solve(self, agent, sample_path_number, sample_path_proposal, initial_state_sampler, sampling_interval,
              advantage_periods=None, heldout_path_number=256, workers=None, max_iterations=400,
              max_iterations_without_update=10, policy_epochs=10, batch_size=4096, checkpoint=None,
              checkpoint_every=10, state=None, verbose=True, update_threads=None):
        update_threads = available_threads() if update_threads is None else int(update_threads)
        workers = available_threads() if workers is None else int(workers)
        if heldout_path_number < 2:
            raise ValueError(f"heldout_path_number must be at least 2, got {heldout_path_number}.")
        if sampling_interval < 1:
            raise ValueError(f"sampling_interval must be at least 1, got {sampling_interval}.")
        if advantage_periods is not None and advantage_periods < 0:
            raise ValueError(f"advantage_periods must be None or at least 0, got {advantage_periods}.")
        block_after_training = int(np.ceil((max_iterations + 1) * sample_path_number / heldout_path_number))
        heldout_states = torch.tensor(np.array([np.concatenate(first) for first in initial_state_sampler(
            block_after_training, heldout_path_number)], dtype=float))
        test_scenarios = heldout_paths(agent, sample_path_proposal, heldout_path_number, self.discount_factor, 0)
        share_with_workers(agent)
        pool = worker_pool(workers)
        try:
            if state is not None:
                self.load_state(state)
            else:
                self.rng = np.random.default_rng([agent.seed, 0, _TRAINING_STREAM])
            self.costs_on_heldout = heldout_costs(pool, network_coefficients(self.policy_network), heldout_states,
                                                  test_scenarios)
            finished = self.iteration >= max_iterations
            while not finished:
                start = time.time()
                self.iteration += 1
                self.iteration_coefficients.append(network_coefficients(self.policy_network))
                data, info = self.policy_evaluation(agent, sample_path_number, sample_path_proposal,
                                                    initial_state_sampler, sampling_interval, advantage_periods, pool)
                evaluated = time.time()

                self.kept.append(data)
                (states, feasible, actions, weights, candidates, advantages,
                 compared_periods) = map(torch.cat, zip(*self.kept))
                features = states / agent.feature_scale
                saved = network_coefficients(self.policy_network)
                objective, epochs = self.policy_update(features, actions, weights, candidates, advantages,
                                                       compared_periods, policy_epochs, batch_size, update_threads)
                if not np.isfinite(objective):
                    raise RuntimeError(f"The policy update of iteration {self.iteration} gave a non-finite objective, "
                                       "so the training stops.")
                updated = time.time()

                scenarios = heldout_paths(agent, sample_path_proposal, heldout_path_number, self.discount_factor,
                                          self.iteration)
                step, changed, selection_changes = self.step_search(pool, saved, features, feasible, actions,
                                                                    heldout_states, scenarios)
                searched = time.time()

                accepted, change, half_window = False, 0.0, 0.0
                if step:
                    accepted, change, half_window = self.acceptance_test(pool, saved, heldout_states, test_scenarios)
                tested = time.time()
                row = {'iteration': self.iteration, 'seconds': tested - start, **info,
                       'fitted_iterations': len(self.kept), 'objective': objective, 'epochs': epochs,
                       'selection_changes': selection_changes, 'step': step, 'accepted': int(accepted),
                       'changed_states': changed,
                       'heldout_cost': float(self.costs_on_heldout.mean()), 'heldout_change': change,
                       'heldout_half_window': half_window, 'evaluation_seconds': evaluated - start,
                       'update_seconds': updated - evaluated, 'selection_seconds': searched - updated,
                       'heldout_seconds': tested - searched}
                self.log.append(row)
                if verbose:
                    print(f"candidate iteration {row['iteration']}/{max_iterations}: policy cost "
                          f"{row['policy_cost']:.2f} +- {row['policy_cost_half_window']:.2f}, {row['visited_pairs']} "
                          f"visited pairs, {row['sampled_states']} sampled states, {row['candidate_pairs']} "
                          f"candidates, {row['improving_states']} improving states, coupled "
                          f"{row['coupled_fraction']:.2f}, objective {objective:.4g} after {epochs} epochs on the "
                          f"states of {row['fitted_iterations']} iterations, changes on the selection paths "
                          f"{[round(value, 2) for value in selection_changes]}, step {step:.3g} "
                          f"({'accepted' if accepted else 'not accepted'}, {changed} changed states), held-out "
                          f"{row['heldout_cost']:.2f} (change {change:+.2f} +- {half_window:.2f}), "
                          f"{row['seconds']:.1f}s (Step 1 {row['evaluation_seconds']:.1f}s, update "
                          f"{row['update_seconds']:.1f}s, selection {row['selection_seconds']:.1f}s, held-out "
                          f"{row['heldout_seconds']:.1f}s)", flush=True)
                if accepted:
                    self.kept = []
                finished = self.iteration >= max_iterations or len(self.kept) >= max_iterations_without_update
                if checkpoint is not None and (finished or self.iteration % checkpoint_every == 0):
                    checkpoint(self.get_state(finished))
            return self.get_state(finished)
        finally:
            if pool is not None:
                pool.close()
                pool.join()
