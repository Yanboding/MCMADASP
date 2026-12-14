"""Policy training with exact rollout advantages and an acceptance test on held-out sample paths (chapter 3).

An iteration draws K new sample paths with the stochastic atomic policy (Step 1). Every visited pair whose sampled
action is not the greedy action, the most probable one, gets its exact rollout advantage: the cost of the greedy
continuation after the sampled action minus the cost of the greedy continuation after the greedy action, both on
the arrivals of the pair's own sample path. The two continuations are followed until they reach the same first
state of a period, from where their costs are equal, or until the path ends; a pair whose sampled action is the
greedy one has advantage 0. Step 2 is the clipped PPO update with these advantages, with the step (learning rate) of
the optimizer. Step 3 accepts the update unless the cost of the greedy policy on a fixed set of held-out sample paths
rose significantly; a rejected update is proposed again from the same pairs with half the step, an accepted one
doubles the step up to its start value. The iterate with the lowest held-out cost is kept and restored after
`patience` iterations without a new best; the policy of a finished training is this best iterate. The random start
scales the output layer of the policy network so that the greedy action has a given mean probability on the held-out
states.

The sample paths of Step 1 and the held-out paths are computed in chunks of CHUNK_PATHS paths by `workers` forked
processes. Every chunk draws its atomic actions from its own seed, so a training does not depend on the number of
processes.
"""
import copy
import multiprocessing
import time

import numpy as np
import torch

from importance_sampling import Terminal, arrays_from_sample_paths
from metaheuristic_algorithm.ppo_solver import (available_threads, clipped_objective, feasible_log_probabilities,
                                                load_network_coefficients, network_coefficients)

# The generator of a training is default_rng([seed, 0, _TRAINING_STREAM]), as in PPOSolver; the arrivals of the
# held-out sample paths come from default_rng([seed, 0, _HELDOUT_STREAM]).
_TRAINING_STREAM = 1
_HELDOUT_STREAM = 2
_STATE_KEY_SEED = 20261213
# Sample paths per task of the worker processes.
CHUNK_PATHS = 32
# Proposals of an iteration at most; the last one has the step divided by 2 ** (MAX_PROPOSALS - 1).
MAX_PROPOSALS = 9
# Two continuations that book the same patients in another order cost the same, and their costs differ by roundoff
# only; an advantage below this magnitude is set to 0.
ROUNDOFF = 1e-6
# The atomic problem (agent) and the held-out set that the worker processes inherit when they are forked.
_SHARED = {}


# ----- the greedy policy on sample paths -----

def finish_period(agent, states):
    """The greedy atomic actions from the states to the end-of-period action. Returns the states before the
    end-of-period action and the atomic costs of the period from the states on: the booking costs, with the
    overtime they add, plus the postponing cost of the waitlist left at the end of the period."""
    end, horizon = agent.end_of_period_action, agent.env.planning_horizon
    final = states.clone()
    costs = states.new_zeros(len(states))
    active, alive = states, torch.arange(len(states))
    with torch.no_grad():
        while len(alive):   # one atomic action in every state that is still booking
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
    """The first states of the next period: u and v move one day forward and the arrivals of the period join w."""
    horizon = agent.env.planning_horizon
    first = agent._next_period_states(states)
    first[:, 2 * horizon:] += arrivals[scenario, period - 1]
    return first


def greedy_cost(agent, states, scenario, period, scenarios):
    """The cost of the greedy policy from the states, in the given periods of the given scenarios, to the end of
    the sample paths: the sum over the periods of the likelihood ratio factor of the period times its atomic
    costs. scenarios holds (lengths, arrivals, factors) of the sample paths."""
    lengths, arrivals, factors = scenarios
    current, period = states.clone(), period.clone()
    total = states.new_zeros(len(states))
    running = torch.arange(len(states))
    while len(running):   # one period of every path that has not ended
        end_states, costs = finish_period(agent, current[running])
        total[running] += factors[scenario[running], period[running] - 1] * costs
        more = period[running] < lengths[scenario[running]]
        rows = running[more]
        current[rows] = next_period_first_states(agent, end_states[more], scenario[rows], period[rows], arrivals)
        period[rows] += 1
        running = rows
    return total


def state_keys(states):
    """Two integer keys of integer-valued states, exact linear forms (entries below 2^8, coefficients below 2^40,
    at most 2^8 terms), so that equal states have equal keys and different states collide with probability about
    2^-100."""
    generator = torch.Generator().manual_seed(_STATE_KEY_SEED)
    coefficients = torch.randint(-2 ** 40, 2 ** 40, (2, states.shape[1]), generator=generator, dtype=torch.int64)
    return states.round().to(torch.int64) @ coefficients.T


def rollout_advantages(agent, states, actions, greedy, costs, weights, scenario, period, scenarios):
    """The exact rollout advantage of every visited pair, with one greedy continuation (branch) per deviation
    row, a row whose sampled action is not the greedy one. The rows are sorted by scenario and in path order.

    The continuation after the sampled action of a deviation row is the sampled path itself up to the next
    deviation row of the scenario (the sampled actions between them are the greedy ones), followed by that row's
    branch, so it needs no rollout. A branch stops when it reaches a first state of a period that a trajectory of
    the same scenario has already visited, the sampled path or the branch of another deviation row: the costs from
    there on are equal, and the branch takes over the other trajectory's cost from that point. Returns the
    advantages (0 at the rows whose sampled action is the greedy one), the number of deviation rows, the number of
    branches that merged into a visited first state, and the rounds (periods) of every branch."""
    lengths, arrivals, factors = scenarios
    horizon, end = agent.env.planning_horizon, agent.end_of_period_action
    n = len(states)
    advantages = torch.zeros(n, dtype=torch.float64)
    deviation = torch.nonzero(actions != greedy)[:, 0]
    if len(deviation) == 0:
        return advantages, 0, 0, np.zeros(0, dtype=np.int64)
    # The weighted sampled costs before every row and up to every row, the last row of every row's scenario, and
    # the first deviation row at or after every row within its scenario (-1 if there is none).
    cumulative = torch.cumsum(weights * costs, 0)
    before = torch.cat([cumulative.new_zeros(1), cumulative[:-1]])
    new_scenario = torch.ones(n, dtype=torch.bool)
    new_scenario[1:] = scenario[1:] != scenario[:-1]
    last_rows = torch.cat([torch.nonzero(new_scenario)[1:, 0] - 1, torch.tensor([n - 1])])
    last_of_row = last_rows[torch.cumsum(new_scenario.to(torch.int64), 0) - 1]
    position = torch.searchsorted(deviation, torch.arange(n))
    next_deviation = deviation[position.clamp(max=len(deviation) - 1)]
    next_deviation = torch.where((position < len(deviation)) & (next_deviation <= last_of_row), next_deviation, -1)

    # The branches: the state after the greedy action of every deviation row, the cost of that action, the period
    # of the branch and whether it is at the first state of a period (the greedy action ended the period).
    s, g, omega, t = states[deviation], greedy[deviation], scenario[deviation], period[deviation]
    is_end = g == end
    booked, booking_cost = agent._book(s, torch.where(is_end, 0, g))
    state = torch.where(is_end[:, None], next_period_first_states(agent, s, omega, t, arrivals), booked)
    greedy_action_cost = torch.where(is_end, s[:, 2 * horizon:] @ agent.postponing_costs, booking_cost)
    branches = len(deviation)
    branch_period = t.clone()
    at_start = is_end.clone()
    tau = lengths[omega]
    done = at_start & (branch_period >= tau)
    branch_period[at_start & ~done] += 1
    partial = torch.zeros(branches, dtype=torch.float64)   # the weighted cost of every branch so far
    rounds = torch.zeros(branches, dtype=torch.int64)
    # The first states of periods that a trajectory of the scenario visited: (scenario, period, keys) -> the
    # trajectory, (0, row, 0.0) for a row of the sampled path and (1, branch, its partial cost there) for a branch.
    # A branch that reaches a visited state merges into that trajectory: merged[branch] = (owner, own partial cost).
    visited = {}
    merged = [None] * branches
    first_rows = torch.nonzero(~new_scenario & torch.cat([torch.zeros(1, dtype=torch.bool), actions[:-1] == end]))[:, 0]
    for row, w, p, key in zip(first_rows.tolist(), scenario[first_rows].tolist(), period[first_rows].tolist(),
                              state_keys(states[first_rows]).tolist()):   # the table is a dict, filled row by row
        visited[(w, p, *key)] = (0, row, 0.0)
    while True:   # one period of every running branch per pass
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
        rows = running[more]
        state[rows] = next_period_first_states(agent, end_states[more], omega[rows], branch_period[rows], arrivals)
        branch_period[rows] += 1
        at_start[rows] = True

    # The cost of every branch to the end of its scenario. A branch that merged takes the other trajectory's cost
    # from the merge point: for a branch, its total minus its partial cost there; for a row of the sampled path,
    # the greedy continuation from that row, which is the sampled costs up to the next deviation row k, then the
    # greedy action at k and k's branch. The branches are resolved in dependency order.
    branch_of_row = torch.full((n,), -1, dtype=torch.int64)
    branch_of_row[deviation] = torch.arange(branches)
    total = partial.tolist()
    resolved = [m is None for m in merged]
    next_of, branch_of, last_of = next_deviation.tolist(), branch_of_row.tolist(), last_of_row.tolist()
    cumulative_list, before_list, weight_list, action_cost_list = (
        cumulative.tolist(), before.tolist(), weights.tolist(), greedy_action_cost.tolist())

    def dependency(branch):
        (kind, index, _), _ = merged[branch]
        if kind == 1:
            return index
        return branch_of[next_of[index]] if next_of[index] >= 0 else None

    def continuation(row):
        """The cost of the greedy continuation from sampled row row on."""
        k = next_of[row]
        if k < 0:
            return cumulative_list[last_of[row]] - before_list[row]
        return before_list[k] - before_list[row] + weight_list[k] * action_cost_list[branch_of[k]] + total[branch_of[k]]

    for branch in range(branches):   # every branch once, after the branches it depends on
        stack = [branch]
        while stack:
            current = stack[-1]
            if resolved[current]:
                stack.pop()
                continue
            needed = dependency(current)
            if needed is not None and not resolved[needed]:
                stack.append(needed)
                continue
            (kind, index, owner_partial), own_partial = merged[current]
            total[current] = own_partial + (continuation(index) if kind == 0 else total[index] - owner_partial)
            resolved[current] = True
            stack.pop()
    total = torch.tensor(total, dtype=torch.float64)

    # A_k = c(s_k, a_k) + continuation from row k + 1 - c(s_k, greedy action) - branch k, in the units of row k:
    # the weighted sums are divided by the factor of its period. Nothing follows the last row of a scenario.
    after = deviation + 1
    inside = after <= last_of_row[deviation]
    after = after.clamp(max=n - 1)
    k = next_deviation[after]
    k_row = k.clamp(min=0)
    k_branch = branch_of_row[k_row]
    from_next = torch.where(
        k >= 0,
        before[k_row] - before[after] + weights[k_row] * greedy_action_cost[k_branch] + total[k_branch],
        cumulative[last_of_row[after]] - before[after])
    from_next = torch.where(inside, from_next, 0.0)
    w = weights[deviation]
    advantages[deviation] = costs[deviation] - greedy_action_cost + (from_next - total) / w
    advantages[advantages.abs() < ROUNDOFF] = 0.0
    return advantages, branches, sum(m is not None for m in merged), rounds.numpy()


# ----- the worker processes -----

def share_with_workers(agent, heldout):
    """Gives the worker processes what they share: the atomic problem, whose policy network takes the coefficients
    of every task, and the held-out set. Call it before worker_pool, so that the forked processes inherit it."""
    _SHARED.update(agent=agent, heldout=heldout)


def worker_pool(workers):
    """The processes that compute the chunks, forked with one PyTorch thread each; None for one process."""
    if workers <= 1:
        return None
    return multiprocessing.get_context('fork').Pool(workers, initializer=torch.set_num_threads, initargs=(1,))


def _map(pool, task, arguments):
    return list(map(task, arguments)) if pool is None else pool.map(task, arguments, chunksize=1)


def sample_rows(initial_states, scenarios, seed):
    """Step 1 for one chunk of sample paths: the paths, (lengths, arrivals, factors) as NumPy arrays, are walked
    from their initial states with the atomic actions drawn from default_rng(seed), and every visited pair gets
    its rollout advantage. Returns NumPy arrays with one row per visited pair, sorted by path and in path order:
    states, feasible, actions, log_probabilities of the sampled actions, costs, weights (the likelihood ratio
    factor of the row's period), scenario (the path), period, advantages and deviation (whether the sampled action
    is not the greedy one); path_costs, the cost of every path; rounds, the periods of every branch, and coupled,
    the number of branches that merged into a visited first state of a period."""
    agent = _SHARED['agent']
    horizon, end = agent.env.planning_horizon, agent.end_of_period_action
    rng = np.random.default_rng(seed)
    lengths, arrivals, factors = map(torch.from_numpy, scenarios)
    states = torch.tensor(np.array([np.concatenate(state) for state in initial_states], dtype=float))
    period = torch.ones(len(states), dtype=torch.int64)
    running = torch.arange(len(states))
    passes = []   # the rows of every pass: states, feasible, actions, log probabilities, costs, scenario, period
    with torch.no_grad():
        while len(running):   # one atomic action in every path that has not ended
            visited = states[running]
            feasible = agent._feasible(visited)
            scores = agent.policy_network(visited / agent.feature_scale)
            log_probabilities = feasible_log_probabilities(scores, feasible)
            # The first atomic action whose cumulative probability exceeds the uniform draw.
            cumulative = torch.cumsum(torch.exp(log_probabilities), dim=1)
            draws = torch.from_numpy(rng.random(len(running))) * cumulative[:, -1]
            actions = torch.clamp(torch.searchsorted(cumulative, draws[:, None], right=True)[:, 0], max=end)
            ends = actions == end
            periods = period[running]
            booked, booking_costs = agent._book(visited, torch.where(ends, 0, actions))
            states[running] = torch.where(
                ends[:, None], next_period_first_states(agent, visited, running, periods, arrivals), booked)
            costs = torch.where(ends, visited[:, 2 * horizon:] @ agent.postponing_costs, booking_costs)
            period[running] += ends
            passes.append((visited, feasible, actions, log_probabilities, costs, running, periods))
            running = running[~ends | (periods < lengths[running])]
    order = torch.argsort(torch.cat([rows[5] for rows in passes]), stable=True)
    states, feasible, actions, log_probabilities, costs, scenario, period = (
        torch.index_select(torch.cat(column), 0, order) for column in zip(*passes))
    weights = factors[scenario, period - 1]
    greedy = log_probabilities.argmax(dim=1)
    advantages, pairs, coupled, rounds = rollout_advantages(
        agent, states, actions, greedy, costs, weights, scenario, period, (lengths, arrivals, factors))
    path_costs = torch.zeros(len(initial_states), dtype=torch.float64).index_add_(0, scenario, weights * costs)
    return {'states': states.numpy(), 'feasible': feasible.numpy(), 'actions': actions.numpy(),
            'log_probabilities': log_probabilities.gather(1, actions[:, None])[:, 0].numpy(), 'costs': costs.numpy(),
            'weights': weights.numpy(), 'scenario': scenario.numpy(), 'period': period.numpy(),
            'advantages': advantages.numpy(), 'deviation': (actions != greedy).numpy(),
            'path_costs': (path_costs / factors[:, 0]).numpy(), 'rounds': rounds, 'coupled': coupled}


def _load_coefficients(coefficients):
    load_network_coefficients(_SHARED['agent'].policy_network, coefficients)


def _sample_task(arguments):
    coefficients, initial_states, scenarios, seed = arguments
    _load_coefficients(coefficients)
    return sample_rows(initial_states, scenarios, seed)


def heldout_set(agent, sample_path_proposal, initial_state_sampler, size, discount_factor):
    """The fixed held-out sample paths of the acceptance test, the same at every launch of a training: their first
    states, the first size states of the sampler (block 0; iteration i draws block i of sample_path_number states, so
    the two are disjoint when size is at most sample_path_number), the likelihood ratio factors of their first
    periods, and (lengths, arrivals, factors) from default_rng([seed, 0, _HELDOUT_STREAM])."""
    generator = agent.env.arrival_generator
    generator_rng = generator.rng
    generator.rng = np.random.default_rng([agent.seed, 0, _HELDOUT_STREAM])
    try:
        paths = sample_path_proposal.sample_paths(arrival_generator=generator, size=size,
                                                  target_discount_factor=discount_factor)
    finally:
        generator.rng = generator_rng
    lengths, arrivals, factors = map(torch.from_numpy, arrays_from_sample_paths(paths, agent.env.num_types))
    states = torch.tensor(np.array([np.concatenate(state) for state in initial_state_sampler(0, size)], dtype=float))
    return states, factors[:, 0], (lengths, arrivals, factors)


def _heldout_task(arguments):
    coefficients, first = arguments
    _load_coefficients(coefficients)
    states, _, (lengths, arrivals, factors) = _SHARED['heldout']
    rows = slice(first, first + CHUNK_PATHS)
    size = len(states[rows])
    return greedy_cost(_SHARED['agent'], states[rows], torch.arange(size), torch.ones(size, dtype=torch.int64),
                       (lengths[rows], arrivals[rows], factors[rows]))


def heldout_costs(pool, coefficients):
    """The cost of the greedy policy of the network with these coefficients on every held-out path, in chunks."""
    states, first_factors, _ = _SHARED['heldout']
    costs = _map(pool, _heldout_task, [(coefficients, first) for first in range(0, len(states), CHUNK_PATHS)])
    return torch.cat(costs) / first_factors


# ----- the random start -----

def sharpen_policy(network, inputs, feasible, target, iterations=100):
    """Scales the weight and bias of the last linear layer of the network so that the mean probability of the
    greedy action over the inputs, infeasible actions masked, is target. The scale is found by bisection on its
    logarithm, since the mean grows with the scale; the greedy actions and the other layers do not change.
    Returns the scale."""
    last = [module for module in network.modules() if isinstance(module, torch.nn.Linear)][-1]
    with torch.no_grad():
        scores = network(inputs).masked_fill(~feasible, float('-inf'))

        def mean_greedy_probability(log_scale):
            return torch.softmax(scores * 2.0 ** log_scale, dim=-1).max(dim=-1).values.mean().item()

        low, high = -20.0, 20.0
        for _ in range(iterations):
            middle = (low + high) / 2
            if mean_greedy_probability(middle) < target:
                low = middle
            else:
                high = middle
        scale = 2.0 ** ((low + high) / 2)
        last.weight.mul_(scale)
        last.bias.mul_(scale)
    return scale


class PPORolloutSolver:
    """Proximal policy optimization with exact rollout advantages for a cost-minimizing randomized atomic policy.

    ``policy_network`` maps the features of a state to one score per atomic action, and the softmax of the scores
    over the feasible atomic actions gives the action probabilities. The caller builds the network, and ``solve``
    updates it.
    """

    def __init__(self, policy_network, discount_factor, policy_learning_rate=3e-4):
        self.policy_network = policy_network
        self.discount_factor = float(discount_factor)
        self.policy_optimizer = torch.optim.Adam(policy_network.parameters(), lr=policy_learning_rate)
        self.iteration = 0
        self.log = []
        # The generator of the training. solve defines it once, from the seed of the agent, and a training that is
        # continued takes its state from the saved state.
        self.rng = None
        # The acceptance test: the held-out costs of the current policy, the best iterate (its coefficients,
        # iteration and held-out costs) and the iterations since it was found.
        self.costs_on_heldout = None
        self.best_coefficients = None
        self.best_iteration = 0
        self.best_costs_on_heldout = None
        self.since_best = 0

    def get_state(self, max_iterations):
        return {
            'policy_coefficients': network_coefficients(self.policy_network),
            'optimizer_state': copy.deepcopy(self.policy_optimizer.state_dict()),
            'iteration': self.iteration,
            'finished': self.iteration >= max_iterations,
            'log': [dict(row) for row in self.log],
            'rng_state': self.rng.bit_generator.state,
            'best_coefficients': copy.deepcopy(self.best_coefficients),
            'best_iteration': self.best_iteration,
            'heldout_costs': self.costs_on_heldout.numpy().copy(),
            'best_heldout_costs': self.best_costs_on_heldout.numpy().copy(),
            'since_best': self.since_best,
        }

    def load_state(self, state):
        load_network_coefficients(self.policy_network, state['policy_coefficients'])
        self.policy_optimizer.load_state_dict(copy.deepcopy(state['optimizer_state']))
        self.iteration = int(state['iteration'])
        self.log = [dict(row) for row in state['log']]
        self.rng = np.random.default_rng()
        self.rng.bit_generator.state = state['rng_state']
        self.best_coefficients = copy.deepcopy(state['best_coefficients'])
        self.best_iteration = int(state['best_iteration'])
        self.costs_on_heldout = torch.as_tensor(state['heldout_costs'], dtype=torch.float64)
        self.best_costs_on_heldout = torch.as_tensor(state['best_heldout_costs'], dtype=torch.float64)
        self.since_best = int(state['since_best'])

    def policy_evaluation(self, agent, sample_path_number, sample_path_proposal, initial_state_sampler, pool):
        """Step 1. Draws the sample paths of the iteration (stratified lengths, arrivals and likelihood ratio
        factors) with the generator of the training and their initial states from initial_state_sampler, and
        walks them with the current policy network in chunks of CHUNK_PATHS paths, computed by the processes of
        pool (None: this process), every chunk from a seed drawn from the generator of the training.
        Returns tensors with one row per visited pair, sorted by path and in path order: states, feasible,
        actions, log_probabilities of the sampled actions, costs, weights (the likelihood ratio factor of the row's
        period), scenario (the path), advantages (the exact rollout advantages); and the info of the log."""
        generator = agent.env.arrival_generator
        generator_rng = generator.rng
        generator.rng = self.rng
        try:
            paths = sample_path_proposal.sample_paths(
                arrival_generator=generator, size=sample_path_number, target_discount_factor=self.discount_factor)
        finally:
            generator.rng = generator_rng
        if any(path.terminal == Terminal.TRUNCATED for path in paths):
            raise ValueError("The sample path proposal gives a truncated sample path. The rollout advantages follow "
                             "the paths to their end, so the training needs a proposal without truncation.")
        lengths, arrivals, factors = arrays_from_sample_paths(paths, agent.env.num_types)
        initial_states = initial_state_sampler(self.iteration, sample_path_number)
        firsts = range(0, sample_path_number, CHUNK_PATHS)
        seeds = self.rng.integers(2 ** 63 - 1, size=len(firsts))
        coefficients = network_coefficients(self.policy_network)
        tasks = []
        for first, seed in zip(firsts, seeds):   # one task per chunk, with the arrivals cut to its longest path
            rows = slice(first, first + CHUNK_PATHS)
            longest = int(lengths[rows].max())
            tasks.append((coefficients, initial_states[rows],
                          (lengths[rows], arrivals[rows, :longest], factors[rows, :longest]), int(seed)))
        chunks = _map(pool, _sample_task, tasks)
        joined = {key: torch.from_numpy(np.concatenate([chunk[key] for chunk in chunks]))
                  for key in ('states', 'feasible', 'actions', 'log_probabilities', 'costs', 'weights', 'advantages')}
        scenario = torch.from_numpy(np.concatenate([chunk['scenario'] + first for chunk, first in zip(chunks, firsts)]))
        path_costs = np.concatenate([chunk['path_costs'] for chunk in chunks])
        pairs = sum(int(chunk['deviation'].sum()) for chunk in chunks)
        info = {
            'policy_cost': float(path_costs.mean()),
            'policy_cost_half_window': float(1.96 * path_costs.std(ddof=1) / np.sqrt(len(path_costs))),
            'visited_pairs': len(scenario),
            'deviation_pairs': pairs,
            'coupled_fraction': sum(chunk['coupled'] for chunk in chunks) / pairs if pairs else 0.0,
        }
        return (*(joined[key] for key in ('states', 'feasible', 'actions', 'log_probabilities', 'costs', 'weights')),
                scenario, joined['advantages'], info)

    def policy_update(self, features, feasible, actions, log_probabilities, advantages, weights, clip_parameter,
                      policy_epochs, batch_size, update_threads):
        """Step 2. The clipped PPO update with the rollout advantages: policy_epochs passes over the rows in
        batches of batch_size, each a gradient step on the clipped objective of the batch divided by its size,
        with update_threads threads of PyTorch. The rows with a zero advantage add nothing to the clipped objective,
        so only the other rows of a batch go through the network. Returns the clipped objective of all rows after
        the update."""
        def objective(rows):
            selected = feasible_log_probabilities(
                self.policy_network(features[rows]), feasible[rows]).gather(1, actions[rows, None])[:, 0]
            return clipped_objective(torch.exp(selected - log_probabilities[rows]), advantages[rows], weights[rows],
                                     clip_parameter)

        nonzero = advantages != 0
        threads = torch.get_num_threads()
        torch.set_num_threads(update_threads)
        try:
            for _ in range(policy_epochs):
                for rows in torch.from_numpy(self.rng.permutation(len(features))).split(batch_size):   # one step each
                    loss = objective(rows[nonzero[rows]]) / len(rows)
                    self.policy_optimizer.zero_grad()
                    loss.backward()
                    self.policy_optimizer.step()
            with torch.no_grad():
                return float(objective(nonzero))
        finally:
            torch.set_num_threads(threads)

    def acceptance_test(self, pool, saved):
        """Step 3 for one proposal. The proposal is accepted unless the mean paired difference of the held-out costs,
        after minus before, is above its 95% half-window; a rejected proposal restores the network and the optimizer
        to saved (coefficients, optimizer state). Returns whether it was accepted, the mean difference and the
        half-window."""
        costs = heldout_costs(pool, network_coefficients(self.policy_network))
        paired = costs - self.costs_on_heldout
        half_window = float(1.96 * paired.std(correction=1) / len(paired) ** 0.5)
        accepted = float(paired.mean()) <= half_window
        if accepted:
            self.costs_on_heldout = costs
        else:
            load_network_coefficients(self.policy_network, saved[0])
            self.policy_optimizer.load_state_dict(copy.deepcopy(saved[1]))
        return accepted, float(paired.mean()), half_window

    def keep_best(self, accepted, patience):
        """The best iterate. An accepted proposal with a lower held-out cost than the best iterate is the new best;
        after patience iterations without a new best (0: never) the best iterate is restored. Returns the entries
        of the log."""
        new_best = accepted and float(self.costs_on_heldout.mean()) < float(self.best_costs_on_heldout.mean())
        if new_best:
            self.best_coefficients = network_coefficients(self.policy_network)
            self.best_iteration, self.best_costs_on_heldout, self.since_best = self.iteration, self.costs_on_heldout, 0
        else:
            self.since_best += 1
        returned = patience > 0 and self.since_best >= patience
        if returned:
            load_network_coefficients(self.policy_network, self.best_coefficients)
            self.costs_on_heldout, self.since_best = self.best_costs_on_heldout, 0
        return {
            'heldout_cost': float(self.costs_on_heldout.mean()), 'new_best': int(new_best),
            'best_heldout_cost': float(self.best_costs_on_heldout.mean()), 'best_iteration': self.best_iteration,
            'returned': int(returned),
        }

    def solve(self, agent, sample_path_number, sample_path_proposal, initial_state_sampler, heldout_path_number=256,
              patience=16, initial_greedy_probability=0.9, workers=None, max_iterations=400, clip_parameter=0.2,
              policy_epochs=10, batch_size=4096, checkpoint=None, checkpoint_every=10, state=None, verbose=True,
              update_threads=None):
        """Runs the iterations up to max_iterations and returns the state after the last one, whose policy is the
        best iterate on the held-out paths. An iteration is Step 1 once, then proposals (Step 2 and Step 3) until one
        is accepted or MAX_PROPOSALS were made: a rejected proposal halves the step of the optimizer and the next one
        starts again from the same rows, an accepted proposal doubles the step up to the learning rate given to
        __init__.

        ``agent`` gives the atomic problem: the seed, the feasible atomic actions, the states after a booking action
        and after the end-of-period action, and the policy network. sample_path_number, sample_path_proposal and
        initial_state_sampler give the sample paths of an iteration, and the proposal and the sampler also the
        heldout_path_number held-out paths. workers: the processes of Step 1 and of the held-out costs, and
        update_threads: the threads of PyTorch in the gradient steps; None takes the cores of the job (see
        available_threads). ``state`` continues the training from a state that ``solve`` returned or gave to
        ``checkpoint``, with the random numbers that the training would have drawn without the interruption."""
        update_threads = available_threads() if update_threads is None else int(update_threads)
        workers = available_threads() if workers is None else int(workers)
        if not 2 <= heldout_path_number <= sample_path_number:
            raise ValueError(f"heldout_path_number must be between 2 and sample_path_number, got {heldout_path_number} "
                             f"with sample_path_number {sample_path_number}.")
        heldout = heldout_set(agent, sample_path_proposal, initial_state_sampler, heldout_path_number,
                              self.discount_factor)
        share_with_workers(agent, heldout)
        pool = worker_pool(workers)
        try:
            if state is not None:
                self.load_state(state)
            else:
                # The start: one generator draws everything of the training in turn (the sample paths, the seeds of
                # the chunks and the batches of the gradient steps); the random start; the start is the first best.
                self.rng = np.random.default_rng([agent.seed, 0, _TRAINING_STREAM])
                states = heldout[0]
                sharpen_policy(self.policy_network, states / agent.feature_scale, agent._feasible(states),
                               initial_greedy_probability)
                self.costs_on_heldout = heldout_costs(pool, network_coefficients(self.policy_network))
                self.best_coefficients = network_coefficients(self.policy_network)
                self.best_iteration, self.best_costs_on_heldout, self.since_best = 0, self.costs_on_heldout, 0
            while self.iteration < max_iterations:
                start = time.time()
                self.iteration += 1

                # Step 1. Policy evaluation: the visited pairs of new sample paths and their rollout advantages.
                states, feasible, actions, log_probabilities, costs, weights, scenario, advantages, info = (
                    self.policy_evaluation(agent, sample_path_number, sample_path_proposal, initial_state_sampler,
                                           pool))

                # Step 2 and Step 3. Policy update with the step of the optimizer, then the acceptance test on the
                # held-out sample paths; a rejected proposal is made again from the same rows with half the step.
                features = states / agent.feature_scale
                for proposals in range(1, MAX_PROPOSALS + 1):   # one proposal per pass
                    saved = (network_coefficients(self.policy_network),
                             copy.deepcopy(self.policy_optimizer.state_dict()))
                    objective = self.policy_update(features, feasible, actions, log_probabilities, advantages, weights,
                                                   clip_parameter, policy_epochs, batch_size, update_threads)
                    accepted, change, half_window = self.acceptance_test(pool, saved)
                    if accepted or proposals == MAX_PROPOSALS:
                        break
                    self.policy_optimizer.param_groups[0]['lr'] /= 2
                learning_rate = self.policy_optimizer.param_groups[0]['lr']
                if accepted:
                    self.policy_optimizer.param_groups[0]['lr'] = min(2 * learning_rate,
                                                                      self.policy_optimizer.defaults['lr'])
                row = {'iteration': self.iteration, 'seconds': 0.0, **info, 'clipped_objective': objective,
                       'proposals': proposals, 'learning_rate': learning_rate, 'heldout_change': change,
                       'heldout_half_window': half_window, 'accepted': int(accepted)}
                row.update(self.keep_best(accepted, patience))
                row['seconds'] = time.time() - start
                self.log.append(row)
                if verbose:
                    print(f"rollout iteration {row['iteration']}/{max_iterations}: policy cost "
                          f"{row['policy_cost']:.2f} +- {row['policy_cost_half_window']:.2f}, {row['visited_pairs']} "
                          f"visited pairs, {row['deviation_pairs']} deviation pairs, coupled "
                          f"{row['coupled_fraction']:.2f}, clipped objective {objective:.4g}, step {learning_rate:.3g} "
                          f"({proposals} proposals), held-out {row['heldout_cost']:.2f} "
                          f"({'accepted' if row['accepted'] else 'rejected'}, change {row['heldout_change']:+.2f} +- "
                          f"{row['heldout_half_window']:.2f}), best {row['best_heldout_cost']:.2f} at iteration "
                          f"{row['best_iteration']}{', restored' if row['returned'] else ''}, {row['seconds']:.1f}s",
                          flush=True)
                finished = self.iteration >= max_iterations
                if finished:   # the policy of the finished training is the best iterate
                    load_network_coefficients(self.policy_network, self.best_coefficients)
                    self.costs_on_heldout = self.best_costs_on_heldout
                if checkpoint is not None and (self.iteration % checkpoint_every == 0 or finished):
                    checkpoint(self.get_state(max_iterations))
            return self.get_state(max_iterations)
        finally:
            if pool is not None:
                pool.close()
                pool.join()
