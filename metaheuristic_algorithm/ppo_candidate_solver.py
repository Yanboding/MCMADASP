"""Rollout policy iteration with a candidate set of atomic actions (chapter 3).

An iteration draws new sample paths and walks them with the greedy policy, the most probable atomic action in every
state (Step 1). Systematic sampling takes every k-th booking step of a path from a random start, so every booking
step of the paths is a sampled state with probability 1 / k. The candidate set of a sampled state holds the booking
actions of the type that the greedy policy books there, on every other feasible day, and the end-of-period action.
Every candidate gets its exact rollout advantage: the cost of the candidate action and of the greedy continuation
after it minus the cost of the greedy action and of the path after it, both on the arrivals of the path. The
continuation is followed until it reaches a first state of a period that the path or another continuation of the
same path has already visited, from where the costs are equal, or until the path ends. Step 2 moves the policy
network toward the candidates with a lower cost. The expected objective sums, over the sampled states, the advantages
of the candidates weighted by their probabilities under the new policy, renormalized over the candidate set and the
greedy action; the classification objective is the cross entropy toward the candidate with the lowest advantage,
weighted by the magnitude of that advantage, at the states where it is below 0; the pairwise objective sums, over
every pair of actions of the candidate set and the greedy action, the difference of their advantages times the
difference of their scores clipped to [-1, 1]; the hinge objective sums, over the feasible actions, the advantage of
the action minus that of the target times max(0, 1 - (score of the target - score of the action)), where the target
is the candidate with the lowest advantage when it is below 0 and else the greedy action, and an action outside the
candidate set has the advantage 0. The pairwise objective is linear in the advantages, so the noise of single sample
paths averages out over the states. Both stop moving an action once the action with the lower advantage leads it by 1
in score, so the probabilities do not sharpen further. Step 3 is the acceptance test of PPORolloutSolver on
the held-out paths with its step rule: a rejected update is proposed again from the same states with half the step
until one is accepted, an accepted one doubles the step up to its start value. The random start is the network as
built, and the policy of a finished training is the iterate with the lowest held-out cost.

The sample paths of Step 1 are computed in chunks of CHUNK_PATHS paths by the worker processes of PPORolloutSolver.
"""
import copy
import itertools
import time

import numpy as np
import torch

from importance_sampling import Terminal, arrays_from_sample_paths
from metaheuristic_algorithm import ppo_rollout_solver as rollout
from metaheuristic_algorithm.ppo_rollout_solver import PPORolloutSolver
from metaheuristic_algorithm.ppo_solver import (available_threads, feasible_log_probabilities,
                                                load_network_coefficients, network_coefficients)

OBJECTIVES = ('expected', 'classification', 'pairwise', 'hinge')


# ----- Step 1: the greedy sample paths, the sampled states and their candidate sets -----

def greedy_rows(agent, initial_states, scenarios):
    """The sample paths, (lengths, arrivals, factors) as tensors, walked from their initial states with the greedy
    policy. Returns tensors with one row per visited pair, sorted by path and in path order: states, feasible,
    actions, costs, weights (the likelihood ratio factor of the row's period), scenario (the path) and period; and
    path_costs, the cost of every path."""
    lengths, arrivals, factors = scenarios
    horizon, end = agent.env.planning_horizon, agent.end_of_period_action
    states = torch.tensor(np.array([np.concatenate(state) for state in initial_states], dtype=float))
    period = torch.ones(len(states), dtype=torch.int64)
    running = torch.arange(len(states))
    passes = []   # the rows of every pass: states, feasible, actions, costs, scenario, period
    with torch.no_grad():
        while len(running):   # one atomic action in every path that has not ended
            visited = states[running]
            feasible = agent._feasible(visited)
            scores = agent.policy_network(visited / agent.feature_scale).masked_fill(~feasible, float('-inf'))
            actions = scores.argmax(dim=1)
            ends = actions == end
            periods = period[running]
            booked, booking_costs = agent._book(visited, torch.where(ends, 0, actions))
            states[running] = torch.where(
                ends[:, None], rollout.next_period_first_states(agent, visited, running, periods, arrivals), booked)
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
    """The rows that systematic sampling takes: in every path, the booking rows in path order at the ranks start,
    start + interval, start + 2 interval, ..., with start drawn from rng uniformly on 0, ..., interval - 1 for every
    path, so that every booking row is taken with probability 1 / interval. scenario, the path of every row, is
    sorted, and booking marks the rows whose action is a booking action."""
    paths = int(scenario.max()) + 1 if len(scenario) else 0
    start = torch.from_numpy(rng.integers(interval, size=paths))
    counted = torch.cumsum(booking.to(torch.int64), 0)
    first = torch.searchsorted(scenario, torch.arange(paths))
    before = torch.cat([counted.new_zeros(1), counted[:-1]])[first]   # the booking rows before every path
    rank = counted - 1 - before[scenario] - start[scenario]   # the rank of a booking row in its path, from start
    return booking & (rank >= 0) & (rank % interval == 0)


def candidate_actions(agent, feasible, actions):
    """The candidate set of every row, whose action is a booking action: the feasible booking actions of the type
    of the row's action on the other days, and the end-of-period action. (rows, N * I + 1) bool."""
    num_types, end = agent.env.num_types, agent.end_of_period_action
    same_type = (torch.arange(end) % num_types)[None, :] == (actions % num_types)[:, None]
    candidates = feasible.clone()
    candidates[:, :end] &= same_type
    candidates[torch.arange(len(actions)), actions] = False
    return candidates


# ----- Step 1: the exact rollout advantages of the candidates -----

def candidate_advantages(agent, rows, sampled, candidates, scenarios):
    """The exact rollout advantage of every candidate at the sampled rows, with one greedy continuation (branch) per
    candidate. rows are the rows of the paths (greedy_rows), sampled the indices of the sampled rows, candidates the
    candidate set of every sampled row. A branch stops when it reaches a first state of a period that a trajectory
    of the same path has already visited, the path itself or the branch of another candidate: the costs from there
    on are equal, and the branch takes over the other trajectory's cost from that point. Returns the advantages, in
    the shape of candidates and 0 outside the candidate sets, the number of branches, the number of branches that
    merged into a visited first state, and the rounds (periods) of every branch."""
    lengths, arrivals, factors = scenarios
    end, horizon = agent.end_of_period_action, agent.env.planning_horizon
    states, actions, costs, weights = rows['states'], rows['actions'], rows['costs'], rows['weights']
    scenario, period = rows['scenario'], rows['period']
    advantages = torch.zeros(candidates.shape, dtype=torch.float64)
    branch_row, branch_action = torch.nonzero(candidates, as_tuple=True)   # the sampled row and the candidate
    branches = len(branch_row)
    if branches == 0:
        return advantages, 0, 0, np.zeros(0, dtype=np.int64)
    # The weighted costs of the path up to every row, and the last row of every row's path.
    n = len(states)
    cumulative = torch.cumsum(weights * costs, 0)
    new_scenario = torch.ones(n, dtype=torch.bool)
    new_scenario[1:] = scenario[1:] != scenario[:-1]
    last_rows = torch.cat([torch.nonzero(new_scenario)[1:, 0] - 1, torch.tensor([n - 1])])
    last_of_row = last_rows[torch.cumsum(new_scenario.to(torch.int64), 0) - 1]

    # The branches: the state after the candidate action, the cost of that action and the period of the branch. A
    # booking action keeps the period. The end-of-period action pays the postponing cost of the waitlist and starts
    # its branch at the first state of the next period, or ends the branch with the path in its last period.
    k = sampled[branch_row]
    ends = branch_action == end
    state, candidate_cost = agent._book(states[k], torch.where(ends, 0, branch_action))
    candidate_cost = torch.where(ends, states[k][:, 2 * horizon:] @ agent.postponing_costs, candidate_cost)
    omega, branch_period, tau = scenario[k], period[k].clone(), lengths[scenario[k]]
    at_start = ends & (branch_period < tau)
    state[at_start] = rollout.next_period_first_states(agent, states[k][at_start], omega[at_start],
                                                       branch_period[at_start], arrivals)
    branch_period[at_start] += 1
    done = ends & ~at_start
    partial = torch.zeros(branches, dtype=torch.float64)   # the weighted cost of every branch so far
    rounds = torch.zeros(branches, dtype=torch.int64)
    # The first states of periods that a trajectory of the path visited: (path, period, keys) -> the trajectory,
    # (0, row, 0.0) for a row of the path and (1, branch, its partial cost there) for a branch. A branch that reaches
    # a visited state merges into that trajectory: merged[branch] = (owner, own partial cost).
    visited = {}
    merged = [None] * branches
    first_rows = torch.nonzero(~new_scenario & torch.cat([torch.zeros(1, dtype=torch.bool), actions[:-1] == end]))[:, 0]
    for row, w, p, key in zip(first_rows.tolist(), scenario[first_rows].tolist(), period[first_rows].tolist(),
                              rollout.state_keys(states[first_rows]).tolist()):   # a dict, filled row by row
        visited[(w, p, *key)] = (0, row, 0.0)
    while True:   # one period of every running branch per pass
        waiting = torch.nonzero(~done & at_start)[:, 0]
        if len(waiting):
            merging = []
            for branch, w, p, cost, key in zip(waiting.tolist(), omega[waiting].tolist(),
                                               branch_period[waiting].tolist(), partial[waiting].tolist(),
                                               rollout.state_keys(state[waiting]).tolist()):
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
        end_states, period_costs = rollout.finish_period(agent, state[running])
        partial[running] += factors[omega[running], branch_period[running] - 1] * period_costs
        more = branch_period[running] < tau[running]
        done[running[~more]] = True
        continuing = running[more]
        state[continuing] = rollout.next_period_first_states(agent, end_states[more], omega[continuing],
                                                             branch_period[continuing], arrivals)
        branch_period[continuing] += 1
        at_start[continuing] = True

    # The cost of every branch to the end of its path. A branch that merged takes the other trajectory's cost from
    # the merge point: the path's cost from that row on, or the other branch's total minus its partial cost there.
    # The branches are resolved in dependency order.
    total = partial.tolist()
    resolved = [m is None for m in merged]
    cumulative_list, last_of = cumulative.tolist(), last_of_row.tolist()
    before_list = [0.0] + cumulative_list[:-1]
    for branch in range(branches):   # every branch once, after the branch it depends on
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

    # A(s, a) = c(s, a) + branch - c(s, greedy action) - path after the row, in the units of the row: the weighted
    # sums are divided by the factor of its period.
    path_after = cumulative[last_of_row[k]] - cumulative[k]
    values = candidate_cost - costs[k] + (total - path_after) / weights[k]
    values[values.abs() < rollout.ROUNDOFF] = 0.0
    advantages[branch_row, branch_action] = values
    return advantages, branches, sum(m is not None for m in merged), rounds.numpy()


def _candidate_task(arguments):
    """Step 1 for one chunk of sample paths in a worker process: the greedy rows, the sampled rows, their candidate
    sets and the advantages of the candidates, as NumPy arrays with one row per sampled state."""
    coefficients, initial_states, scenarios, seed, interval = arguments
    agent = rollout._SHARED['agent']   # the atomic problem that share_with_workers gave the worker processes
    load_network_coefficients(agent.policy_network, coefficients)
    scenarios = tuple(map(torch.from_numpy, scenarios))
    rows = greedy_rows(agent, initial_states, scenarios)
    booking = rows['actions'] != agent.end_of_period_action
    sampled = torch.nonzero(systematic_rows(rows['scenario'], booking, interval, np.random.default_rng(seed)))[:, 0]
    candidates = candidate_actions(agent, rows['feasible'][sampled], rows['actions'][sampled])
    advantages, branches, coupled, _ = candidate_advantages(agent, rows, sampled, candidates, scenarios)
    return {'states': rows['states'][sampled].numpy(), 'feasible': rows['feasible'][sampled].numpy(),
            'actions': rows['actions'][sampled].numpy(), 'weights': rows['weights'][sampled].numpy(),
            'candidates': candidates.numpy(), 'advantages': advantages.numpy(),
            'path_costs': rows['path_costs'].numpy(), 'visited_pairs': len(rows['scenario']),
            'branches': branches, 'coupled': coupled}


class PPOCandidateSolver(PPORolloutSolver):
    """Rollout policy iteration with a candidate set for a cost-minimizing randomized atomic policy, whose greedy
    policy is trained.

    ``policy_network`` maps the features of a state to one score per atomic action, and the softmax of the scores
    over the feasible atomic actions gives the action probabilities. ``objective`` is 'expected', 'classification',
    'pairwise' or 'hinge', the objective of Step 2 (see the module). The caller builds the network, and ``solve``
    updates it.
    """

    def __init__(self, policy_network, discount_factor, policy_learning_rate=3e-4, objective='expected'):
        if objective not in OBJECTIVES:
            raise ValueError(f"objective must be one of {OBJECTIVES}, got {objective!r}.")
        super().__init__(policy_network, discount_factor, policy_learning_rate)
        self.objective = objective

    def policy_evaluation(self, agent, sample_path_number, sample_path_proposal, initial_state_sampler,
                          sampling_interval, pool):
        """Step 1. Draws the sample paths of the iteration (stratified lengths, arrivals and likelihood ratio
        factors) with the generator of the training and their initial states from initial_state_sampler, and walks
        them with the greedy policy of the current network in chunks of CHUNK_PATHS paths, computed by the processes
        of pool (None: this process). Every chunk takes every sampling_interval-th booking step of its paths from a
        start drawn from a seed of the chunk, and computes the rollout advantages of the candidates of the sampled
        states. Returns tensors with one row per sampled state: states, feasible, actions (the greedy actions),
        weights (the likelihood ratio factor of the state's period), candidates (the candidate set, bool over the
        atomic actions) and advantages (the exact rollout advantages of the candidates, 0 elsewhere); and the info
        of the log."""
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
        firsts = range(0, sample_path_number, rollout.CHUNK_PATHS)
        seeds = self.rng.integers(2 ** 63 - 1, size=len(firsts))
        coefficients = network_coefficients(self.policy_network)
        tasks = []
        for first, seed in zip(firsts, seeds):   # one task per chunk, with the arrivals cut to its longest path
            rows = slice(first, first + rollout.CHUNK_PATHS)
            longest = int(lengths[rows].max())
            tasks.append((coefficients, initial_states[rows],
                          (lengths[rows], arrivals[rows, :longest], factors[rows, :longest]), int(seed),
                          sampling_interval))
        chunks = rollout._map(pool, _candidate_task, tasks)
        joined = tuple(torch.from_numpy(np.concatenate([chunk[key] for chunk in chunks]))
                       for key in ('states', 'feasible', 'actions', 'weights', 'candidates', 'advantages'))
        if not len(joined[0]):
            raise ValueError(f"No booking step of the {sample_path_number} sample paths was sampled: sampling_interval "
                             f"{sampling_interval} is larger than the booking steps of every path.")
        path_costs = np.concatenate([chunk['path_costs'] for chunk in chunks])
        branches = sum(chunk['branches'] for chunk in chunks)
        info = {
            'policy_cost': float(path_costs.mean()),
            'policy_cost_half_window': float(1.96 * path_costs.std(ddof=1) / np.sqrt(len(path_costs))),
            'visited_pairs': sum(chunk['visited_pairs'] for chunk in chunks),
            'sampled_states': len(joined[0]),
            'candidate_pairs': branches,
            'improving_states': int((joined[5].min(dim=1).values < 0).sum()),
            'coupled_fraction': sum(chunk['coupled'] for chunk in chunks) / branches if branches else 0.0,
        }
        return (*joined, info)

    def policy_update(self, features, feasible, actions, weights, candidates, advantages, policy_epochs, batch_size,
                      update_threads):
        """Step 2. policy_epochs passes over the sampled states in batches of batch_size, each a gradient step on
        the objective of the batch divided by its size, with update_threads threads of PyTorch. The expected
        objective of a state is its weight times the sum over its candidates of the advantage times the probability
        of the candidate under the network, renormalized over the candidate set and the greedy action. The
        classification objective of a state is its weight times the magnitude of the lowest advantage times minus
        the log probability of that candidate under the network, when the lowest advantage is below 0. The pairwise
        objective of a state is its weight times the sum, over every pair of actions of the candidate set and the
        greedy action taken once, of the difference of their advantages times the difference of their scores (the
        difference of their log probabilities) clipped to [-1, 1]. The hinge objective of a state is its weight times
        the sum, over the feasible actions, of the advantage of the action minus that of the target times
        max(0, 1 - (score of the target - score of the action)); the target is the candidate with the lowest
        advantage when it is below 0, else the greedy action, and an action outside the candidate set has the
        advantage 0. The states that add nothing (no candidate; no candidate below 0; every advantage 0) do not go
        through the network. Returns the objective per sampled state after the update."""
        if self.objective == 'expected':
            choice = candidates.clone()
            choice[torch.arange(len(actions)), actions] = True
            contributing = candidates.any(dim=1)

            def objective(rows):
                probabilities = torch.exp(feasible_log_probabilities(self.policy_network(features[rows]), choice[rows]))
                return (weights[rows] * (probabilities * advantages[rows]).sum(dim=1)).sum()
        elif self.objective == 'classification':
            lowest, target = advantages.min(dim=1)
            contributing = lowest < 0

            def objective(rows):
                log_probabilities = feasible_log_probabilities(self.policy_network(features[rows]), feasible[rows])
                return (weights[rows] * -lowest[rows] * -log_probabilities.gather(1, target[rows, None])[:, 0]).sum()
        elif self.objective == 'pairwise':
            # The actions of the candidate set and the greedy action of every state, first in the columns of members
            # (members_present marks them; the other columns hold actions outside the set and are masked out).
            choice = candidates.clone()
            choice[torch.arange(len(actions)), actions] = True
            members = torch.argsort(choice.to(torch.int8), dim=1, descending=True, stable=True)
            members = members[:, :int(choice.sum(dim=1).max())]
            members_present = choice.gather(1, members)
            members_advantages = advantages.gather(1, members)
            contributing = (advantages != 0).any(dim=1)

            def objective(rows):
                scores = self.policy_network(features[rows]).gather(1, members[rows])
                gaps = (scores[:, :, None] - scores[:, None, :]).clamp(-1, 1)
                differences = members_advantages[rows, :, None] - members_advantages[rows, None, :]
                pairs = members_present[rows, :, None] & members_present[rows, None, :]
                return (weights[rows] * (pairs * differences * gaps).sum(dim=(1, 2))).sum() / 2
        else:
            # The target of every state, and the excess of every action: its advantage minus that of the target, 0 at
            # the infeasible actions.
            lowest, best = advantages.min(dim=1)
            target = torch.where(lowest < 0, best, actions)
            excess = (advantages - advantages.gather(1, target[:, None])).masked_fill(~feasible, 0.0)
            contributing = (advantages != 0).any(dim=1)

            def objective(rows):
                scores = self.policy_network(features[rows])
                margins = (1 - (scores.gather(1, target[rows, None]) - scores)).clamp(min=0)
                return (weights[rows] * (excess[rows] * margins).sum(dim=1)).sum()

        threads = torch.get_num_threads()
        torch.set_num_threads(update_threads)
        try:
            for _ in range(policy_epochs):
                for rows in torch.from_numpy(self.rng.permutation(len(features))).split(batch_size):   # one step each
                    loss = objective(rows[contributing[rows]]) / len(rows)
                    self.policy_optimizer.zero_grad()
                    loss.backward()
                    self.policy_optimizer.step()
            with torch.no_grad():
                return float(objective(contributing)) / len(features)
        finally:
            torch.set_num_threads(threads)

    def solve(self, agent, sample_path_number, sample_path_proposal, initial_state_sampler, sampling_interval,
              heldout_path_number=256, workers=None, max_iterations=400, policy_epochs=10, batch_size=4096,
              checkpoint=None, checkpoint_every=10, state=None, verbose=True, update_threads=None):
        """Runs the iterations up to max_iterations and returns the state after the last one, whose policy is the
        best iterate on the held-out paths. An iteration is Step 1 once, then proposals (Step 2 and Step 3) until one
        is accepted: a rejected proposal halves the step of the optimizer and the next one starts again from the
        same states, an accepted proposal doubles the step up to the learning rate given to __init__. An iteration
        without a sampled state, or a proposal whose objective is not finite, stops the training with an error. The
        arguments are those of PPORolloutSolver.solve, with sampling_interval, the k of the systematic sampling of
        Step 1, and without the clip, the random start and the return to the best iterate."""
        update_threads = available_threads() if update_threads is None else int(update_threads)
        workers = available_threads() if workers is None else int(workers)
        if not 2 <= heldout_path_number <= sample_path_number:
            raise ValueError(f"heldout_path_number must be between 2 and sample_path_number, got {heldout_path_number} "
                             f"with sample_path_number {sample_path_number}.")
        if sampling_interval < 1:
            raise ValueError(f"sampling_interval must be at least 1, got {sampling_interval}.")
        heldout = rollout.heldout_set(agent, sample_path_proposal, initial_state_sampler, heldout_path_number,
                                      self.discount_factor)
        rollout.share_with_workers(agent, heldout)
        pool = rollout.worker_pool(workers)
        try:
            if state is not None:
                self.load_state(state)
            else:
                # The start: one generator draws everything of the training in turn (the sample paths, the seeds of
                # the chunks and the batches of the gradient steps); the network as built is the first best.
                self.rng = np.random.default_rng([agent.seed, 0, rollout._TRAINING_STREAM])
                self.costs_on_heldout = rollout.heldout_costs(pool, network_coefficients(self.policy_network))
                self.best_coefficients = network_coefficients(self.policy_network)
                self.best_iteration, self.best_costs_on_heldout, self.since_best = 0, self.costs_on_heldout, 0
            while self.iteration < max_iterations:
                start = time.time()
                self.iteration += 1

                # Step 1. Policy evaluation: the sampled states of new greedy sample paths and the rollout
                # advantages of their candidates.
                states, feasible, actions, weights, candidates, advantages, info = self.policy_evaluation(
                    agent, sample_path_number, sample_path_proposal, initial_state_sampler, sampling_interval, pool)

                # Step 2 and Step 3. Policy update with the step of the optimizer, then the acceptance test on the
                # held-out sample paths; a rejected proposal is made again from the same states with half the step.
                features = states / agent.feature_scale
                for proposals in itertools.count(1):   # one proposal per pass
                    saved = (network_coefficients(self.policy_network),
                             copy.deepcopy(self.policy_optimizer.state_dict()))
                    objective = self.policy_update(features, feasible, actions, weights, candidates, advantages,
                                                   policy_epochs, batch_size, update_threads)
                    if not np.isfinite(objective):
                        raise RuntimeError(f"The policy update of iteration {self.iteration} gave a non-finite "
                                           "objective, so the training stops instead of proposing again.")
                    accepted, change, half_window = self.acceptance_test(pool, saved)
                    if accepted:
                        break
                    self.policy_optimizer.param_groups[0]['lr'] /= 2
                learning_rate = self.policy_optimizer.param_groups[0]['lr']
                self.policy_optimizer.param_groups[0]['lr'] = min(2 * learning_rate,
                                                                  self.policy_optimizer.defaults['lr'])
                row = {'iteration': self.iteration, 'seconds': 0.0, **info, 'objective': objective,
                       'proposals': proposals, 'learning_rate': learning_rate, 'heldout_change': change,
                       'heldout_half_window': half_window}
                row.update(self.keep_best(True, patience=0))   # the best iterate is kept, never returned to
                row['seconds'] = time.time() - start
                self.log.append(row)
                if verbose:
                    print(f"candidate iteration {row['iteration']}/{max_iterations}: policy cost "
                          f"{row['policy_cost']:.2f} +- {row['policy_cost_half_window']:.2f}, {row['visited_pairs']} "
                          f"visited pairs, {row['sampled_states']} sampled states, {row['candidate_pairs']} "
                          f"candidates, {row['improving_states']} improving states, coupled "
                          f"{row['coupled_fraction']:.2f}, objective {objective:.4g}, step {learning_rate:.3g} "
                          f"({proposals} proposals), held-out {row['heldout_cost']:.2f} (change "
                          f"{row['heldout_change']:+.2f} +- {row['heldout_half_window']:.2f}), best "
                          f"{row['best_heldout_cost']:.2f} at iteration {row['best_iteration']}, "
                          f"{row['seconds']:.1f}s", flush=True)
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
