"""PPOCandidateSolver: rollout policy iteration with a candidate set of atomic actions at sampled states of the
greedy policy's sample paths, on the toy64 instance with a small policy network."""
import copy
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

torch = pytest.importorskip("torch")

from metaheuristic_algorithm import ppo_candidate_solver as candidate
from metaheuristic_algorithm import ppo_rollout_solver as rollout
from metaheuristic_algorithm.ppo_candidate_solver import PPOCandidateSolver
from metaheuristic_algorithm.ppo_rollout_solver import _TRAINING_STREAM, ROUNDOFF
from metaheuristic_algorithm.ppo_solver import feasible_log_probabilities, network_coefficients
from test.test_ppo_rollout_solver import (STATE_KEYS, constant_heldout_costs, env, greedy_cost_one_path,
                                          initial_state_sampler, make_agent, proposal, scenarios_of, state_rows)

LOG_KEYS = {'iteration', 'seconds', 'policy_cost', 'policy_cost_half_window', 'visited_pairs', 'sampled_states',
            'candidate_pairs', 'improving_states', 'coupled_fraction', 'objective', 'proposals', 'learning_rate',
            'heldout_cost', 'heldout_change', 'heldout_half_window', 'new_best', 'best_heldout_cost', 'best_iteration',
            'returned'}
INFO_KEYS = {'policy_cost', 'policy_cost_half_window', 'visited_pairs', 'sampled_states', 'candidate_pairs',
             'improving_states', 'coupled_fraction'}


def settings(env, **kwargs):
    options = dict(sample_path_number=8, sample_path_proposal=proposal(), sampling_interval=2, heldout_path_number=4,
                   initial_state_sampler=initial_state_sampler(env), workers=1, max_iterations=3, policy_epochs=2,
                   batch_size=64, checkpoint_every=1, verbose=False, update_threads=1)
    options.update(kwargs)
    return options


def greedy_actions(agent, states, feasible):
    return feasible_log_probabilities(agent.policy_network(states / agent.feature_scale), feasible).argmax(dim=1)


def greedy_rows_of(agent, size, seed, discount_factor_proposal=0.9):
    """The rows of size sample paths walked by the greedy policy, as greedy_rows returns them, with the scenarios
    of the paths."""
    scenarios = scenarios_of(agent, size, seed, discount_factor_proposal)
    return candidate.greedy_rows(agent, initial_state_sampler(agent.env)(1, size), scenarios), scenarios


def sampled_candidates(agent, size, seed, interval=2, discount_factor_proposal=0.95):
    """The greedy rows of size paths, their scenarios, the booking rows that the systematic sampling with the
    interval takes, and the candidate set of every sampled row."""
    rows, scenarios = greedy_rows_of(agent, size, seed, discount_factor_proposal)
    booking = rows['actions'] != agent.end_of_period_action
    taken = candidate.systematic_rows(rows['scenario'], booking, interval, np.random.default_rng(seed))
    sampled = torch.nonzero(taken)[:, 0]
    candidates = candidate.candidate_actions(agent, rows['feasible'][sampled], rows['actions'][sampled])
    return rows, scenarios, sampled, candidates


# ----- Step 1: the greedy sample paths, the sampled states and their candidate sets -----

def test_greedy_rows_are_the_visited_pairs_of_the_greedy_policy_in_path_order(env):
    agent = make_agent(env)
    rows, (lengths, arrivals, factors) = greedy_rows_of(agent, 6, seed=11)
    assert set(rows) == {'states', 'feasible', 'actions', 'costs', 'weights', 'scenario', 'period', 'path_costs'}
    end = agent.end_of_period_action
    assert torch.equal(rows['actions'], greedy_actions(agent, rows['states'], rows['feasible']))
    assert torch.equal(rows['feasible'], agent._feasible(rows['states']))
    assert bool((rows['scenario'][1:] >= rows['scenario'][:-1]).all())
    for omega in range(6):
        own = rows['scenario'] == omega
        actions, periods = rows['actions'][own], rows['period'][own]
        # every period ends with the end-of-period action, and the path has lengths[omega] periods
        assert int((actions == end).sum()) == int(lengths[omega])
        assert int(periods.max()) == int(lengths[omega])
        assert torch.equal(rows['weights'][own], factors[omega, periods - 1])
        assert rows['path_costs'][omega].item() == pytest.approx(
            float((rows['weights'][own] * rows['costs'][own]).sum() / factors[omega, 0]))
    states = state_rows(initial_state_sampler(env)(1, 6))
    expected = rollout.greedy_cost(agent, states, torch.arange(6), torch.ones(6, dtype=torch.int64),
                                   (lengths, arrivals, factors)) / factors[:, 0]
    torch.testing.assert_close(rows['path_costs'], expected, rtol=1e-12, atol=1e-9)


def test_systematic_rows_take_every_kth_booking_row_of_a_path_from_a_random_start():
    scenario = torch.tensor([0] * 7 + [1] * 10 + [2] * 3)
    booking = torch.tensor([1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0, 1, 1, 0], dtype=torch.bool)
    sampled = candidate.systematic_rows(scenario, booking, 3, np.random.default_rng(5))
    assert sampled.dtype == torch.bool and sampled.shape == scenario.shape
    assert not bool((sampled & ~booking).any())
    for omega in range(3):
        own = scenario == omega
        ranks = torch.nonzero(sampled[own][booking[own]])[:, 0].tolist()   # ranks among the booking rows of the path
        assert ranks, 'a path with at least 3 booking rows has a sampled row'
        assert ranks[0] < 3 and ranks == list(range(ranks[0], int(booking[own].sum()), 3))
    assert torch.equal(candidate.systematic_rows(scenario, booking, 1, np.random.default_rng(5)), booking)
    # every booking row is taken with probability 1 / k: the random start of a path is uniform on 0, ..., k - 1
    draws = torch.stack([candidate.systematic_rows(scenario, booking, 3, np.random.default_rng(seed))
                         for seed in range(3000)]).to(torch.float64)
    assert torch.allclose(draws.mean(dim=0)[booking], torch.full((int(booking.sum()),), 1 / 3, dtype=torch.float64),
                          atol=0.03)
    assert len({tuple(row.tolist()) for row in draws[:50]}) > 1


def test_candidate_actions_are_the_other_feasible_days_of_the_same_type_and_the_end_of_period_action(env):
    agent = make_agent(env)
    rows, _ = greedy_rows_of(agent, 6, seed=11)
    booking = rows['actions'] != agent.end_of_period_action
    feasible, actions = rows['feasible'][booking], rows['actions'][booking]
    candidates = candidate.candidate_actions(agent, feasible, actions)
    assert candidates.shape == feasible.shape and candidates.dtype == torch.bool
    num_types, end = env.num_types, agent.end_of_period_action
    for row in range(len(actions)):
        action = int(actions[row])
        expected = [a for a in range(end)
                    if a % num_types == action % num_types and a != action and bool(feasible[row, a])] + [end]
        assert torch.nonzero(candidates[row])[:, 0].tolist() == expected
    assert int(candidates[:, :end].sum()) > 0


# ----- Step 1: the exact rollout advantages of the candidates -----

def reference_candidate_advantages(agent, rows, scenarios, sampled, candidates):
    """The exact rollout advantage of every candidate with one full greedy branch from the state after the
    candidate action to the end of the sample path: the cost of the candidate action and of the greedy continuation
    after it, minus the cost of the greedy action and of the path after it, in the units of the row's period. The
    end-of-period action pays the postponing cost of the waitlist, and its branch starts at the first state of the
    next period, or ends with the path in its last period."""
    lengths, arrivals, _ = scenarios
    end, horizon = agent.end_of_period_action, agent.env.planning_horizon
    cumulative = torch.cumsum(rows['weights'] * rows['costs'], 0)
    advantages = torch.zeros(candidates.shape, dtype=torch.float64)
    for i, k in enumerate(sampled.tolist()):
        omega, t = int(rows['scenario'][k]), int(rows['period'][k])
        last = int(torch.nonzero(rows['scenario'] == omega)[-1])
        path_after = float(cumulative[last] - cumulative[k])
        state = rows['states'][k]
        for a in torch.nonzero(candidates[i])[:, 0].tolist():
            if a == end:
                cost = float(state[2 * horizon:] @ agent.postponing_costs)
                branch = 0.0
                if t < int(lengths[omega]):
                    first = rollout.next_period_first_states(agent, state[None, :], torch.tensor([omega]),
                                                             torch.tensor([t]), arrivals)[0]
                    branch = greedy_cost_one_path(agent, first, omega, t + 1, scenarios)
            else:
                booked, booking_cost = agent._book(state[None, :], torch.tensor([a]))
                cost = float(booking_cost[0])
                branch = greedy_cost_one_path(agent, booked[0], omega, t, scenarios)
            advantages[i, a] = cost - float(rows['costs'][k]) + (branch - path_after) / float(rows['weights'][k])
    advantages[advantages.abs() < ROUNDOFF] = 0.0
    return advantages


def test_candidate_advantages_equal_the_reference_with_one_full_greedy_branch_per_candidate(env):
    agent = make_agent(env)
    rows, scenarios, sampled, candidates = sampled_candidates(agent, 12, seed=7)
    advantages, pairs, coupled, rounds = candidate.candidate_advantages(agent, rows, sampled, candidates, scenarios)
    expected = reference_candidate_advantages(agent, rows, scenarios, sampled, candidates)
    assert pairs == int(candidates.sum()) > 20
    assert coupled > 0, 'no branch merged into a visited first state of a period'
    assert len(rounds) == pairs
    torch.testing.assert_close(advantages, expected, rtol=1e-9, atol=1e-9)
    assert torch.equal(advantages[~candidates], torch.zeros(int((~candidates).sum()), dtype=torch.float64))
    assert bool((advantages < 0).any()) and bool((advantages > 0).any())
    end, lengths = agent.end_of_period_action, scenarios[0]
    assert bool((advantages[:, end] != 0).any())
    in_last_period = rows['period'][sampled] == lengths[rows['scenario'][sampled]]
    assert bool(in_last_period.any()) and bool((~in_last_period).any()), 'both kinds of end-of-period branch'


def test_step_1_does_not_depend_on_the_number_of_worker_processes(env, monkeypatch):
    monkeypatch.setattr(rollout, 'CHUNK_PATHS', 3)
    results = []
    for workers in (1, 3):
        agent = make_agent(env)
        solver = PPOCandidateSolver(agent.policy_network, env.discount_factor)
        solver.rng = np.random.default_rng([agent.seed, 0, _TRAINING_STREAM])
        solver.iteration = 1
        rollout.share_with_workers(agent, None)
        pool = rollout.worker_pool(workers)
        try:
            result = solver.policy_evaluation(agent, 8, proposal(), initial_state_sampler(env), 2, pool)
        finally:
            if pool is not None:
                pool.close()
        results.append((result, solver.rng.bit_generator.state))
    (one, state_one), (three, state_three) = results
    assert state_one == state_three
    for tensor_one, tensor_three in zip(one[:-1], three[:-1]):
        assert torch.equal(tensor_one, tensor_three)
    assert one[-1] == three[-1]
    states, feasible, actions, weights, candidates, advantages, info = one
    assert set(info) == INFO_KEYS
    assert info['sampled_states'] == len(states) == len(advantages) > 0
    assert info['candidate_pairs'] == int(candidates.sum()) > 0
    assert info['improving_states'] == int((advantages.min(dim=1).values < 0).sum())
    assert bool((actions != agent.end_of_period_action).all())
    assert 0 < info['sampled_states'] < info['visited_pairs']


# ----- Step 2: the policy update -----

def update_inputs(agent):
    rows, scenarios, sampled, candidates = sampled_candidates(agent, 12, seed=7)
    advantages, *_ = candidate.candidate_advantages(agent, rows, sampled, candidates, scenarios)
    return (rows['states'][sampled] / agent.feature_scale, rows['feasible'][sampled], rows['actions'][sampled],
            rows['weights'][sampled], candidates, advantages)


def expected_objective(network, features, feasible, actions, weights, candidates, advantages):
    """The expected advantage of the candidate sets under the policy of the network, renormalized over the candidate
    set and the greedy action, summed over the rows."""
    choice = candidates.clone()
    choice[torch.arange(len(actions)), actions] = True
    probabilities = torch.exp(feasible_log_probabilities(network(features), choice))
    return (weights * (probabilities * advantages).sum(dim=1)).sum()


def classification_objective(network, features, feasible, actions, weights, candidates, advantages):
    """The violation-weighted classification loss toward the candidate with the lowest advantage, summed over the
    rows with a candidate below 0; the other rows add 0."""
    lowest, target = advantages.min(dim=1)
    violated = lowest < 0
    log_probabilities = feasible_log_probabilities(network(features[violated]), feasible[violated])
    return (weights[violated] * -lowest[violated] * -log_probabilities.gather(1, target[violated, None])[:, 0]).sum()


def pairwise_objective(network, features, feasible, actions, weights, candidates, advantages):
    """Over every pair of actions of the candidate set and the greedy action, taken once, the difference of their
    advantages times the difference of their scores clipped to [-1, 1], summed over the rows with their weights."""
    choice = candidates.clone()
    choice[torch.arange(len(actions)), actions] = True
    scores = network(features)
    total = scores.new_zeros(())
    for row in range(len(actions)):
        members = torch.nonzero(choice[row])[:, 0].tolist()
        for i, a in enumerate(members):
            for b in members[i + 1:]:
                gap = (scores[row, a] - scores[row, b]).clamp(-1, 1)
                total = total + weights[row] * (advantages[row, a] - advantages[row, b]) * gap
    return total


def hinge_objective(network, features, feasible, actions, weights, candidates, advantages):
    """Toward the target, the candidate with the lowest advantage when it is below 0 and else the greedy action: over
    the feasible actions, the advantage of the action minus that of the target (0 outside the candidate set) times
    max(0, 1 - (score of the target - score of the action)), summed over the rows with their weights."""
    scores = network(features)
    total = scores.new_zeros(())
    for row in range(len(actions)):
        target = int(actions[row])
        for a in torch.nonzero(candidates[row])[:, 0].tolist():
            if advantages[row, a] < advantages[row, target]:
                target = a
        for a in torch.nonzero(feasible[row])[:, 0].tolist():
            margin = (1 - (scores[row, target] - scores[row, a])).clamp(min=0)
            total = total + weights[row] * (advantages[row, a] - advantages[row, target]) * margin
    return total


def update_with_all_rows(solver, objective, inputs, policy_epochs, batch_size):
    def value(rows):
        return objective(solver.policy_network, *(tensor[rows] for tensor in inputs))

    for _ in range(policy_epochs):
        for rows in torch.from_numpy(solver.rng.permutation(len(inputs[0]))).split(batch_size):
            loss = value(rows) / len(rows)
            solver.policy_optimizer.zero_grad()
            loss.backward()
            solver.policy_optimizer.step()
    with torch.no_grad():
        return float(value(slice(None))) / len(inputs[0])


@pytest.mark.parametrize('objective, reference', [('expected', expected_objective),
                                                  ('classification', classification_objective),
                                                  ('pairwise', pairwise_objective),
                                                  ('hinge', hinge_objective)])
def test_policy_update_equals_the_update_with_the_hand_written_objective_on_all_rows(env, objective, reference):
    agent = make_agent(env)
    inputs = update_inputs(agent)
    control = PPOCandidateSolver(copy.deepcopy(agent.policy_network), agent.discount_factor, objective=objective)
    solver = PPOCandidateSolver(agent.policy_network, agent.discount_factor, objective=objective)
    control.rng, solver.rng = np.random.default_rng(3), np.random.default_rng(3)
    with torch.no_grad():
        at_start = float(reference(agent.policy_network, *inputs)) / len(inputs[0])
    assert at_start != 0
    assert solver.policy_update(*inputs, policy_epochs=0, batch_size=64, update_threads=1) == pytest.approx(at_start)
    expected = update_with_all_rows(control, reference, inputs, policy_epochs=2, batch_size=64)
    value = solver.policy_update(*inputs, policy_epochs=2, batch_size=64, update_threads=1)
    assert value == pytest.approx(expected, rel=1e-9)
    assert value < at_start
    for parameter, expected_parameter in zip(solver.policy_network.parameters(), control.policy_network.parameters()):
        torch.testing.assert_close(parameter, expected_parameter, rtol=1e-6, atol=1e-9)
    assert solver.rng.bit_generator.state == control.rng.bit_generator.state


def test_expected_objective_renormalizes_the_probabilities_over_the_candidates_and_the_greedy_action(env):
    agent = make_agent(env)
    features, feasible, actions, weights, candidates, advantages = update_inputs(agent)
    solver = PPOCandidateSolver(agent.policy_network, agent.discount_factor, objective='expected')
    value = solver.policy_update(features, feasible, actions, weights, candidates, advantages, policy_epochs=0,
                                 batch_size=64, update_threads=1)
    with torch.no_grad():
        over_feasible = torch.exp(feasible_log_probabilities(agent.policy_network(features), feasible))
    unnormalized = float((weights * (over_feasible * advantages).sum(dim=1)).sum()) / len(features)
    assert value != pytest.approx(unnormalized, rel=1e-6)
    assert value == pytest.approx(float(expected_objective(agent.policy_network, features, feasible, actions, weights,
                                                            candidates, advantages)) / len(features))


@pytest.mark.parametrize('objective', ['expected', 'classification', 'pairwise', 'hinge'])
def test_policy_update_evaluates_the_network_only_on_the_rows_that_contribute(env, objective):
    agent = make_agent(env)
    inputs = update_inputs(agent)
    candidates, advantages = inputs[4], inputs[5]
    if objective == 'expected':
        contributing = int(candidates.any(dim=1).sum())
    elif objective == 'classification':
        contributing = int((advantages.min(dim=1).values < 0).sum())
        assert contributing < len(advantages)
    else:   # a row whose candidates all have the advantage 0 adds 0
        advantages[::3] = 0.0
        contributing = int((advantages != 0).any(dim=1).sum())
        assert contributing < len(advantages)
    assert contributing > 0
    solver = PPOCandidateSolver(agent.policy_network, agent.discount_factor, objective=objective)
    solver.rng = np.random.default_rng(3)
    evaluated = []
    agent.policy_network.register_forward_pre_hook(lambda module, arguments: evaluated.append(len(arguments[0])))
    solver.policy_update(*inputs, policy_epochs=2, batch_size=64, update_threads=1)
    assert sum(evaluated) == 3 * contributing


def test_pairwise_objective_is_linear_in_the_advantages(env):
    agent = make_agent(env)
    features, feasible, actions, weights, candidates, advantages = update_inputs(agent)
    solver = PPOCandidateSolver(agent.policy_network, agent.discount_factor, objective='pairwise')
    noise = torch.from_numpy(np.random.default_rng(4).normal(0, 50, advantages.shape)) * candidates

    def value(of):
        return solver.policy_update(features, feasible, actions, weights, candidates, of, policy_epochs=0,
                                    batch_size=64, update_threads=1)

    assert value(advantages + noise) == pytest.approx(value(advantages) + value(noise), rel=1e-9)
    assert value(3 * advantages) == pytest.approx(3 * value(advantages), rel=1e-9)


def first_candidate_row(inputs):
    """The first sampled state with a candidate: its row, its greedy action, its first candidate and a feasible
    action that is neither."""
    _, feasible, actions, _, candidates, _ = inputs
    row = int(torch.nonzero(candidates.any(dim=1))[0, 0])
    greedy, first = int(actions[row]), int(torch.nonzero(candidates[row])[0, 0])
    other = next(a for a in torch.nonzero(feasible[row])[:, 0].tolist() if a not in (greedy, first))
    return row, greedy, first, other


def bias_change(agent, objective, inputs, row, candidate_action, advantage, scores):
    """Three epochs of the policy update on the state of row alone, whose only candidate is candidate_action with
    the given advantage, for a linear network whose weights start at 0, so that its biases are its scores there
    (scores: a dict by action, 0 for the other actions). Returns the change of the biases."""
    features, feasible, actions, weights, candidates, _ = inputs
    only = torch.zeros_like(candidates[row:row + 1])
    only[0, candidate_action] = True
    network = torch.nn.Linear(features.shape[1], feasible.shape[1], dtype=features.dtype)
    with torch.no_grad():
        network.weight.zero_()
        network.bias.zero_()
        for action, score in scores.items():
            network.bias[action] = score
    solver = PPOCandidateSolver(network, agent.discount_factor, objective=objective)
    solver.rng = np.random.default_rng(3)
    start = network.bias.detach().clone()
    solver.policy_update(features[row:row + 1], feasible[row:row + 1], actions[row:row + 1], weights[row:row + 1],
                         only, torch.where(only, advantage, 0.0).to(torch.float64), policy_epochs=3, batch_size=64,
                         update_threads=1)
    return network.bias.detach() - start


@pytest.mark.parametrize('lead, moves', [(1.5, False), (0.5, True)])
def test_pairwise_objective_stops_pushing_once_the_better_action_leads_by_one(env, lead, moves):
    """One state whose only candidate costs less than the greedy action: the scores move while the candidate leads
    the greedy action by less than 1, and stay once it leads by 1 or more."""
    agent = make_agent(env)
    inputs = update_inputs(agent)
    row, greedy, better, _ = first_candidate_row(inputs)
    change = bias_change(agent, 'pairwise', inputs, row, better, -10.0, {greedy: 2.0, better: 2.0 + lead})
    if moves:
        assert change[better] > 0 > change[greedy]
    else:
        assert torch.equal(change, torch.zeros_like(change))


@pytest.mark.parametrize('lead, moves', [(1.5, False), (0.5, True)])
def test_hinge_objective_stops_pushing_once_the_target_leads_every_feasible_action_by_one(env, lead, moves):
    """One state whose only candidate costs less than the greedy action, so the candidate is the target: the scores
    move while the target leads the greedy action and a feasible action outside the candidate set by less than 1,
    and stay once it leads every feasible action by 1 or more."""
    agent = make_agent(env)
    inputs = update_inputs(agent)
    row, greedy, better, other = first_candidate_row(inputs)
    change = bias_change(agent, 'hinge', inputs, row, better, -10.0, {greedy: 2.0, other: 2.0, better: 2.0 + lead})
    if moves:
        assert change[better] > 0 and change[greedy] < 0 and change[other] < 0
    else:
        assert torch.equal(change, torch.zeros_like(change))


def test_hinge_objective_keeps_the_greedy_action_ahead_when_no_candidate_costs_less(env):
    """One state whose only candidate costs more than the greedy action, so the greedy action is the target: the
    candidate, less than 1 behind it, is pushed down; the actions outside the candidate set add nothing."""
    agent = make_agent(env)
    inputs = update_inputs(agent)
    row, greedy, worse, other = first_candidate_row(inputs)
    change = bias_change(agent, 'hinge', inputs, row, worse, 10.0, {greedy: 2.0, other: 2.0, worse: 1.5})
    assert change[greedy] > 0 > change[worse]
    assert change[other] == 0


def test_the_objective_must_be_one_of_the_objectives(env):
    agent = make_agent(env)
    assert candidate.OBJECTIVES == ('expected', 'classification', 'pairwise', 'hinge')
    with pytest.raises(ValueError, match='objective'):
        PPOCandidateSolver(agent.policy_network, agent.discount_factor, objective='clipped')


# ----- training -----

def test_training_logs_every_iteration_and_ends_with_the_best_iterate(env):
    agent = make_agent(env)
    result = agent.train_candidate(**settings(env))
    assert set(result) == STATE_KEYS
    assert (result['iteration'], result['finished']) == (3, True)
    log = result['log']
    assert [row['iteration'] for row in log] == [1, 2, 3]
    for row in log:
        assert set(row) == LOG_KEYS
        assert row['visited_pairs'] > row['sampled_states'] > 0 and row['candidate_pairs'] > 0
        assert row['policy_cost'] > 0 and row['heldout_cost'] > 0
        assert row['new_best'] in (0, 1) and row['returned'] == 0
    assert result['best_iteration'] == log[-1]['best_iteration']
    for name, value in result['policy_coefficients'].items():
        np.testing.assert_array_equal(value, result['best_coefficients'][name])
    np.testing.assert_array_equal(result['heldout_costs'], result['best_heldout_costs'])
    assert float(np.mean(result['best_heldout_costs'])) == pytest.approx(log[-1]['best_heldout_cost'])
    again = agent.train_candidate(**settings(env, state=result))
    assert again['log'] == result['log']


def test_the_random_start_is_the_network_as_built(env):
    agent = make_agent(env)
    before = network_coefficients(agent.policy_network)
    result = agent.train_candidate(**settings(env, max_iterations=0))
    assert (result['iteration'], result['finished'], result['best_iteration']) == (0, True, 0)
    for name, value in result['policy_coefficients'].items():
        np.testing.assert_array_equal(value, before[name])


def test_a_rejected_proposal_is_re_proposed_with_half_the_step_until_one_is_accepted(env, monkeypatch):
    # more rejections than the proposals that PPORolloutSolver makes at most: this solver has no such cap
    rejected = range(2, 2 + rollout.MAX_PROPOSALS + 2)
    monkeypatch.setattr(rollout, 'heldout_costs', constant_heldout_costs(rejected_calls=rejected))
    agent = make_agent(env)
    solver = PPOCandidateSolver(agent.policy_network, env.discount_factor, policy_learning_rate=1e-3)
    log = solver.solve(agent, **settings(env, max_iterations=2))['log']
    halvings = len(rejected)
    assert [row['proposals'] for row in log] == [halvings + 1, 1]
    assert log[0]['learning_rate'] == pytest.approx(1e-3 / 2 ** halvings)
    assert log[1]['learning_rate'] == pytest.approx(1e-3 / 2 ** (halvings - 1))
    assert solver.policy_optimizer.param_groups[0]['lr'] == pytest.approx(1e-3 / 2 ** (halvings - 2))


def test_an_accepted_proposal_doubles_the_step_up_to_its_start_value(env, monkeypatch):
    monkeypatch.setattr(rollout, 'heldout_costs', constant_heldout_costs(rejected_calls=(2,)))
    agent = make_agent(env)
    solver = PPOCandidateSolver(agent.policy_network, env.discount_factor, policy_learning_rate=1e-3)
    log = solver.solve(agent, **settings(env, max_iterations=3))['log']
    assert [row['proposals'] for row in log] == [2, 1, 1]
    assert [row['learning_rate'] for row in log] == pytest.approx([5e-4, 1e-3, 1e-3])
    assert solver.policy_optimizer.param_groups[0]['lr'] == 1e-3


def test_a_proposal_with_a_non_finite_objective_stops_the_training(env, monkeypatch):
    monkeypatch.setattr(PPOCandidateSolver, 'policy_update', lambda self, *arguments: float('nan'))
    with pytest.raises(RuntimeError, match='non-finite'):
        make_agent(env).train_candidate(**settings(env, max_iterations=1))


def test_an_iteration_without_a_sampled_state_stops_the_training(env):
    with pytest.raises(ValueError, match='sampling_interval'):
        make_agent(env).train_candidate(**settings(env, max_iterations=1, sampling_interval=10 ** 9))


def test_resumed_training_equals_uninterrupted_training(env):
    saved = []
    uninterrupted = make_agent(env).train_candidate(**settings(env, max_iterations=4, checkpoint=saved.append))
    assert [state['iteration'] for state in saved] == [1, 2, 3, 4]
    assert [state['finished'] for state in saved] == [False, False, False, True]
    resumed = make_agent(env).train_candidate(**settings(env, max_iterations=4, state=saved[1]))
    assert (resumed['iteration'], resumed['finished']) == (4, True)
    without_seconds = lambda log: [{key: value for key, value in row.items() if key != 'seconds'} for row in log]
    assert without_seconds(resumed['log']) == without_seconds(uninterrupted['log'])
    for key in ('policy_coefficients', 'best_coefficients'):
        for name, value in uninterrupted[key].items():
            np.testing.assert_array_equal(resumed[key][name], value)
    np.testing.assert_array_equal(resumed['heldout_costs'], uninterrupted['heldout_costs'])
    assert resumed['rng_state'] == uninterrupted['rng_state']
