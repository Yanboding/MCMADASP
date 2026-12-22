"""PPOCandidateSolver: rollout policy iteration with a candidate set of atomic actions at sampled states of the
greedy policy's sample paths, on the toy64 instance with a small policy network."""
import copy
import itertools
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

torch = pytest.importorskip("torch")

from decision_maker.atomic_action_agent import AtomicActionAgent
from experiments import get_config_by_type
from importance_sampling import arrays_from_sample_paths, build_proposal
from metaheuristic_algorithm import ppo_candidate_solver as candidate
from metaheuristic_algorithm.ppo_candidate_solver import ROUNDOFF, PPOCandidateSolver
from metaheuristic_algorithm.ppo_solver import (_TRAINING_STREAM, feasible_log_probabilities, iteration_sample_paths,
                                                load_network_coefficients, network_coefficients)

STATE_KEYS = {'policy_coefficients', 'iteration', 'finished', 'log', 'rng_state', 'iteration_coefficients', 'kept'}

LOG_KEYS = {'iteration', 'seconds', 'policy_cost', 'policy_cost_half_window', 'visited_pairs', 'sampled_states',
            'candidate_pairs', 'improving_states', 'coupled_fraction', 'fitted_iterations', 'objective', 'epochs',
            'selection_changes', 'step', 'accepted', 'changed_states', 'heldout_cost', 'heldout_change',
            'heldout_half_window', 'evaluation_seconds', 'update_seconds', 'selection_seconds', 'heldout_seconds'}
INFO_KEYS = {'policy_cost', 'policy_cost_half_window', 'visited_pairs', 'sampled_states', 'candidate_pairs',
             'improving_states', 'coupled_fraction'}


@pytest.fixture
def env():
    return get_config_by_type("toy64").env


def make_agent(env, seed=0, hidden_sizes=(8,)):
    return AtomicActionAgent(env, discount_factor=env.discount_factor,
                             policy_network_spec={'hidden_sizes': list(hidden_sizes)}, seed=seed)


def initial_state_sampler(env):
    def sampler(iteration, size):
        env.reset_random_seeds()
        if iteration:
            env.init_state_qmc_sampler.fast_forward(iteration * size)
        return [env.generate_initial_state() for _ in range(size)]
    return sampler


def proposal(discount_factor_proposal=0.9):
    return build_proposal({"type": "geometric", "discount_factor_proposal": discount_factor_proposal})


def scenarios_of(agent, size, seed, discount_factor_proposal=0.9):
    generator = agent.env.arrival_generator
    saved = generator.rng
    generator.rng = np.random.default_rng(seed)
    try:
        paths = proposal(discount_factor_proposal).sample_paths(
            arrival_generator=generator, size=size, target_discount_factor=agent.discount_factor)
    finally:
        generator.rng = saved
    return tuple(map(torch.from_numpy, arrays_from_sample_paths(paths, agent.env.num_types)))


def state_rows(states):
    return torch.tensor(np.array([np.concatenate(state) for state in states], dtype=float))


def greedy_one_state(agent, state):
    current, cost = state.numpy().copy(), 0.0
    while True:
        feasible = agent._feasible_state(current)
        scores = agent.policy_network(torch.from_numpy(current)[None, :] / agent.feature_scale)[0].detach().numpy()
        action = int(np.argmax(np.where(feasible, scores, -np.inf)))
        if action == agent.end_of_period_action:
            return torch.from_numpy(current), cost + float(agent.postponing_costs.numpy() @ current[2 * agent.env.planning_horizon:])
        current, booking_cost = agent._book_state(current, action)
        cost += booking_cost


def greedy_cost_one_path(agent, state, scenario, period, scenarios):
    lengths, arrivals, factors = scenarios
    total, current = 0.0, state
    for t in range(period, int(lengths[scenario]) + 1):
        end_state, cost = greedy_one_state(agent, current)
        total += float(factors[scenario, t - 1]) * cost
        current = candidate.next_period_first_states(agent, end_state[None, :], torch.tensor([scenario]),
                                                     torch.tensor([t]), arrivals)[0]
    return total


def test_finish_period_takes_the_greedy_actions_to_the_end_of_period_action(env):
    agent = make_agent(env)
    states = state_rows(initial_state_sampler(env)(0, 6))
    end_states, costs = candidate.finish_period(agent, states)
    for row in range(len(states)):
        end_state, cost = greedy_one_state(agent, states[row])
        assert torch.equal(end_states[row], end_state)
        assert costs[row].item() == pytest.approx(cost, abs=1e-9)


def test_greedy_cost_is_the_weighted_sum_of_the_period_costs_to_the_end_of_the_sample_path(env):
    agent = make_agent(env)
    scenarios = scenarios_of(agent, 5, seed=3)
    states = state_rows(initial_state_sampler(env)(0, 5))
    scenario, period = torch.arange(5), torch.tensor([1, 1, 2, 1, 1])
    period = torch.minimum(period, scenarios[0][scenario])
    costs = candidate.greedy_cost(agent, states, scenario, period, scenarios)
    for row in range(5):
        assert costs[row].item() == pytest.approx(
            greedy_cost_one_path(agent, states[row], row, int(period[row]), scenarios), rel=1e-12)


def test_state_keys_are_equal_exactly_for_equal_states():
    states = torch.tensor([[0., 1., 2.], [0., 1., 2.], [0., 2., 1.]])
    keys = candidate.state_keys(states)
    assert torch.equal(keys[0], keys[1]) and not torch.equal(keys[0], keys[2])


def test_state_keys_need_entries_small_enough_for_exact_keys():
    with pytest.raises(ValueError, match="too large"):
        candidate.state_keys(torch.tensor([[2. ** 30, 0., 0.]]))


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
    expected = candidate.greedy_cost(agent, states, torch.arange(6), torch.ones(6, dtype=torch.int64),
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


def test_candidate_actions_are_the_feasible_actions_other_than_the_greedy_action(env):
    agent = make_agent(env)
    rows, _ = greedy_rows_of(agent, 6, seed=11)
    booking = rows['actions'] != agent.end_of_period_action
    feasible, actions = rows['feasible'][booking], rows['actions'][booking]
    candidates = candidate.candidate_actions(agent, feasible, actions)
    assert candidates.shape == feasible.shape and candidates.dtype == torch.bool
    for row in range(len(actions)):
        expected = [a for a in torch.nonzero(feasible[row])[:, 0].tolist() if a != int(actions[row])]
        assert torch.nonzero(candidates[row])[:, 0].tolist() == expected
    types = torch.arange(agent.end_of_period_action) % env.num_types
    other_type = candidates[:, :agent.end_of_period_action] & (types[None, :] != (actions % env.num_types)[:, None])
    assert int(other_type.sum()) > 0


# ----- Step 1: the rollout advantages of the candidates -----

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
                    first = candidate.next_period_first_states(agent, state[None, :], torch.tensor([omega]),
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


def test_arrivals_after_the_end_are_drawn_only_after_the_end_of_a_path(env):
    agent = make_agent(env)
    scenarios = scenarios_of(agent, 200, seed=7)
    lengths, arrivals, _ = scenarios
    extended = candidate.arrivals_after_the_end(agent, scenarios, 3, np.random.default_rng(5))
    assert extended.shape == (200, arrivals.shape[1] + 3, env.num_types)
    for path, length in enumerate(lengths.tolist()):
        assert torch.equal(extended[path, :length - 1], arrivals[path, :length - 1])
    drawn = torch.cat([extended[path, length - 1:] for path, length in enumerate(lengths.tolist())])
    mean = torch.as_tensor(env.arrival_generator.mean_by_type)
    assert bool(((drawn.mean(dim=0) - mean).abs() < 4 * drawn.std(dim=0) / len(drawn) ** 0.5).all())


def cost_of_periods(agent, state, action, arrivals, periods):
    """The cost of the action at the state and of the greedy policy after it to the end of the period and over the next
    periods, period j after it with weight discount_factor ** j, plus the overtime costs of the work left after them:
    every regular slot booked on a later day and every slot of a waiting patient whose treatments start in the next
    period."""
    horizon, overtime_costs = agent.env.planning_horizon, agent.env.overtime_cost_coeffs
    if action == agent.end_of_period_action:
        end_state, cost = state, float(state[2 * horizon:] @ agent.postponing_costs)
    else:
        booked, booking_cost = agent._book(state[None, :], torch.tensor([action]))
        end_state, cost = greedy_one_state(agent, booked[0])
        cost += float(booking_cost[0])
    for j in range(1, periods + 1):
        first = np.concatenate([end_state[1:horizon], [0.0], end_state[horizon + 1:2 * horizon], [0.0],
                                end_state[2 * horizon:] + arrivals[j - 1].numpy()])
        end_state, period_cost = greedy_one_state(agent, torch.from_numpy(first))
        cost += agent.discount_factor ** j * period_cost
    work_left = sum(float(end_state[day] * overtime_costs[day - 1]) for day in range(1, horizon))
    for day, slots_of_types in enumerate(agent.env.treatment_pattern):
        work_left += float(overtime_costs[day]) * sum(
            float(patients * slots) for patients, slots in zip(end_state[2 * horizon:], slots_of_types))
    return cost + agent.discount_factor ** (periods + 1) * work_left


@pytest.mark.parametrize('periods', [0, 1, 4])
def test_truncated_advantages_equal_the_costs_of_the_compared_periods_written_out(env, periods):
    agent = make_agent(env)
    rows, scenarios, sampled, candidates = sampled_candidates(agent, 12, seed=7)
    arrivals = candidate.arrivals_after_the_end(agent, scenarios, periods, np.random.default_rng(5))
    advantages = candidate.truncated_advantages(agent, rows, sampled, candidates, arrivals, periods)
    expected = torch.zeros(candidates.shape, dtype=torch.float64)
    for i, k in enumerate(sampled.tolist()):
        omega, t = int(rows['scenario'][k]), int(rows['period'][k])
        cost = lambda action: cost_of_periods(agent, rows['states'][k], action, arrivals[omega, t - 1:], periods)
        greedy = cost(int(rows['actions'][k]))
        for a in torch.nonzero(candidates[i])[:, 0].tolist():
            expected[i, a] = cost(a) - greedy
    expected[expected.abs() < ROUNDOFF] = 0.0
    torch.testing.assert_close(advantages, expected, rtol=1e-9, atol=1e-6)
    assert bool((advantages < 0).any()) and bool((advantages > 0).any())
    assert bool((advantages[:, agent.end_of_period_action] != 0).any())


def test_step_1_samples_the_steps_that_end_the_period_while_a_booking_is_feasible(env):
    agent = make_agent(env)
    end = agent.end_of_period_action
    rows, scenarios = greedy_rows_of(agent, 12, seed=7, discount_factor_proposal=0.95)
    booking = rows['actions'] != end
    early = ~booking & rows['feasible'][:, :end].any(dim=1)
    uniform = candidate.systematic_rows(rows['scenario'], booking, 2, np.random.default_rng(7))
    assert 0 < int(early.sum()) <= int(uniform.sum()), 'fewer early-ending rows than sampled booking rows'
    sampled = candidate.sampled_rows(agent, rows, 2, np.random.default_rng(7))
    assert torch.equal(sampled, uniform | early)

    taken = torch.nonzero(sampled & early)[:, 0]
    candidates = candidate.candidate_actions(agent, rows['feasible'][taken], rows['actions'][taken])
    assert torch.equal(candidates[:, :end], rows['feasible'][taken][:, :end]) and not bool(candidates[:, end].any())
    advantages = candidate.candidate_advantages(agent, rows, taken, candidates, scenarios)[0]
    torch.testing.assert_close(advantages, reference_candidate_advantages(agent, rows, scenarios, taken, candidates),
                               rtol=1e-9, atol=1e-9)

    few = candidate.systematic_rows(rows['scenario'], booking, 40, np.random.default_rng(7))
    assert 0 < int(few.sum()) < int(early.sum()), 'more early-ending rows than sampled booking rows'
    capped = candidate.sampled_rows(agent, rows, 40, np.random.default_rng(7))
    every = -(-int(early.sum()) // int(few.sum()))
    kept = torch.nonzero(capped & early)[:, 0]
    assert torch.equal(capped & booking, few)
    assert len(kept) <= int(few.sum())
    positions = torch.searchsorted(torch.nonzero(early)[:, 0], kept)
    assert bool((positions[1:] - positions[:-1] == every).all()) and int(positions[0]) < every


@pytest.mark.parametrize('advantage_periods', [None, 2])
def test_step_1_does_not_depend_on_the_number_of_worker_processes(env, monkeypatch, advantage_periods):
    monkeypatch.setattr(candidate, 'CHUNK_PATHS', 3)
    results = []
    for workers in (1, 3):
        agent = make_agent(env)
        solver = PPOCandidateSolver(agent.policy_network, env.discount_factor)
        solver.rng = np.random.default_rng([agent.seed, 0, _TRAINING_STREAM])
        solver.iteration = 1
        candidate.share_with_workers(agent)
        pool = candidate.worker_pool(workers)
        try:
            result = solver.policy_evaluation(agent, 8, proposal(), initial_state_sampler(env), 2, advantage_periods,
                                              pool)
        finally:
            if pool is not None:
                pool.close()
        results.append((result, solver.rng.bit_generator.state))
    (one, state_one), (three, state_three) = results
    assert state_one == state_three
    for tensor_one, tensor_three in zip(one[0], three[0]):
        assert torch.equal(tensor_one, tensor_three)
    assert one[1] == three[1]
    (states, feasible, actions, weights, candidates, advantages, compared_periods), info = one
    assert set(info) == INFO_KEYS
    assert len(compared_periods) == len(states)
    assert info['sampled_states'] == len(states) == len(advantages) > 0
    assert info['candidate_pairs'] == int(candidates.sum()) > 0
    assert info['improving_states'] == int((advantages.min(dim=1).values < 0).sum())
    ends = actions == agent.end_of_period_action
    assert bool(feasible[ends][:, :agent.end_of_period_action].any(dim=1).all())
    assert 0 < info['sampled_states'] < info['visited_pairs']


def test_step_1_gives_the_number_of_compared_periods_of_every_sampled_state(env):
    agent = make_agent(env)
    candidate.share_with_workers(agent)
    initial_states = initial_state_sampler(env)(1, 12)
    scenarios = scenarios_of(agent, 12, seed=7)
    task = (network_coefficients(agent.policy_network), initial_states,
            tuple(array.numpy() for array in scenarios), 5, 2)
    to_the_end, truncated = candidate._candidate_task((*task, None)), candidate._candidate_task((*task, 4))
    rows = candidate.greedy_rows(agent, initial_states, scenarios)
    rng = np.random.default_rng(5)
    sampled = torch.nonzero(candidate.sampled_rows(agent, rows, 2, rng))[:, 0]
    expected = [int(scenarios[0][omega]) - int(period) + 1
                for omega, period in zip(rows['scenario'][sampled], rows['period'][sampled])]
    assert to_the_end['compared_periods'].tolist() == expected
    assert min(expected) == 1 and max(expected) > 1
    assert truncated['compared_periods'].tolist() == [5] * len(sampled)
    np.testing.assert_array_equal(truncated['states'], to_the_end['states'])
    arrivals = candidate.arrivals_after_the_end(agent, scenarios, 4, rng)
    np.testing.assert_array_equal(truncated['advantages'], candidate.truncated_advantages(
        agent, rows, sampled, torch.from_numpy(truncated['candidates']), arrivals, 4).numpy())


def test_the_chunks_interleave_the_paths(monkeypatch):
    monkeypatch.setattr(candidate, 'CHUNK_PATHS', 32)
    chunks = candidate.interleaved_chunks(70)
    assert [chunk.tolist() for chunk in chunks] == [list(range(0, 70, 3)), list(range(1, 70, 3)),
                                                    list(range(2, 70, 3))]
    assert [len(chunk) for chunk in candidate.interleaved_chunks(64)] == [32, 32]


def test_step_1_gives_every_chunk_the_paths_of_interleaved_chunks(env, monkeypatch):
    monkeypatch.setattr(candidate, 'CHUNK_PATHS', 3)
    agent = make_agent(env)
    solver = PPOCandidateSolver(agent.policy_network, env.discount_factor)
    solver.rng = np.random.default_rng([agent.seed, 0, _TRAINING_STREAM])
    solver.iteration = 1
    candidate.share_with_workers(agent)
    tasks = []
    mapped = candidate._map
    monkeypatch.setattr(candidate, '_map', lambda pool, task, arguments: tasks.extend(arguments) or mapped(pool, task,
                                                                                                         arguments))
    solver.policy_evaluation(agent, 8, proposal(), initial_state_sampler(env), 2, None, None)
    lengths = np.concatenate([task[2][0] for task in tasks])
    order = np.concatenate([chunk.numpy() for chunk in candidate.interleaved_chunks(8)])
    paths = iteration_sample_paths(agent, proposal(), 1, 8, agent.discount_factor)
    np.testing.assert_array_equal(lengths, np.array([path.length for path in paths])[order])
    states = state_rows(initial_state_sampler(env)(1, 8))
    np.testing.assert_array_equal(np.concatenate([np.array([np.concatenate(s) for s in task[1]]) for task in tasks]),
                                  states.numpy()[order])


def test_heldout_costs_are_the_greedy_costs_of_the_paths_in_path_order(env, monkeypatch):
    monkeypatch.setattr(candidate, 'CHUNK_PATHS', 2)
    agent = make_agent(env)
    candidate.share_with_workers(agent)
    scenarios = scenarios_of(agent, 5, seed=4)
    states = state_rows(initial_state_sampler(env)(0, 5))
    costs = candidate.heldout_costs(None, network_coefficients(agent.policy_network), states, scenarios)
    expected = [greedy_cost_one_path(agent, states[omega], omega, 1, scenarios) / float(scenarios[2][omega, 0])
                for omega in range(5)]
    np.testing.assert_allclose(costs.numpy(), expected, rtol=1e-9)


# ----- Step 2: the policy update -----

def update_inputs(agent):
    rows, scenarios, sampled, candidates = sampled_candidates(agent, 12, seed=7)
    advantages, *_ = candidate.candidate_advantages(agent, rows, sampled, candidates, scenarios)
    compared_periods = scenarios[0][rows['scenario'][sampled]] - rows['period'][sampled] + 1
    return (rows['states'][sampled] / agent.feature_scale, rows['feasible'][sampled], rows['actions'][sampled],
            rows['weights'][sampled], candidates, advantages, compared_periods)


def without_feasible(inputs):
    features, _, *others = inputs
    return features, *others


def least_squares_update(network, inputs, step, policy_epochs, batch_size, rng, learning_rate):
    features, feasible, actions, weights, candidates, advantages, compared_periods = inputs
    choice = candidates.clone()
    choice[torch.arange(len(actions)), actions] = True
    scales = np.array([float(row[own].abs().mean()) if own.any() else 0.0
                       for row, own in zip(advantages, candidates)])
    remaining = compared_periods.numpy().astype(float)
    slope = np.polyfit(np.log(remaining[scales > 0]), np.log(scales[scales > 0]), 1)[0]
    weights = weights * torch.from_numpy(remaining ** slope / np.mean(remaining ** slope))
    with torch.no_grad():
        target = network(features).clone()
        for row in np.flatnonzero(scales):
            target[row] -= step * advantages[row] / scales[row]
    order = torch.from_numpy(rng.permutation(len(features)))
    validation, fit = order[:len(features) // 2], order[len(features) // 2:]

    def loss(rows):
        return (weights[rows] * ((network(features[rows]) - target[rows]) ** 2 * choice[rows]).sum(dim=1)).sum()

    start = network_coefficients(network)
    with torch.no_grad():
        values = [float(loss(validation))]
    optimizer = torch.optim.Adam(network.parameters(), lr=learning_rate)
    for _ in range(policy_epochs):
        for rows in fit[torch.from_numpy(rng.permutation(len(fit)))].split(batch_size):
            optimizer.zero_grad()
            (loss(rows) / len(rows)).backward()
            optimizer.step()
        with torch.no_grad():
            values.append(float(loss(validation)))
    epochs = values.index(min(values))
    load_network_coefficients(network, start)
    optimizer = torch.optim.Adam(network.parameters(), lr=learning_rate)
    for _ in range(epochs):
        for rows in order[torch.from_numpy(rng.permutation(len(order)))].split(batch_size):
            optimizer.zero_grad()
            (loss(rows) / len(rows)).backward()
            optimizer.step()
    return values[epochs] / len(validation), epochs


def test_least_squares_update_equals_the_update_written_out(env):
    agent = make_agent(env)
    inputs = update_inputs(agent)
    control = copy.deepcopy(agent.policy_network)
    solver = PPOCandidateSolver(agent.policy_network, agent.discount_factor, policy_learning_rate=1e-2,
                                policy_step=0.5)
    solver.rng = np.random.default_rng(3)
    calls = {'control': 0, 'solver': 0}
    control.register_forward_pre_hook(lambda module, arguments: calls.update(control=calls['control'] + 1))
    agent.policy_network.register_forward_pre_hook(lambda module, arguments: calls.update(solver=calls['solver'] + 1))
    expected, epochs = least_squares_update(control, inputs, 0.5, policy_epochs=60, batch_size=16,
                                            rng=np.random.default_rng(3), learning_rate=1e-2)
    assert 1 < epochs < 60
    value, fitted_epochs = solver.policy_update(*without_feasible(inputs), policy_epochs=60, batch_size=16,
                                                update_threads=1)
    assert (value, fitted_epochs) == (pytest.approx(expected, rel=1e-9), epochs)
    assert calls['solver'] == calls['control']
    for parameter, expected_parameter in zip(agent.policy_network.parameters(), control.parameters()):
        torch.testing.assert_close(parameter, expected_parameter, rtol=1e-6, atol=1e-9)


def test_the_fit_goes_on_when_the_validation_value_rises_before_it_falls():
    class Network(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.position = torch.nn.Parameter(torch.zeros(1, dtype=torch.float64))

        def forward(self, features):
            falls_then_rises = self.position * (self.position - 1) / 2
            scores = features[:, 0] * self.position + features[:, 1] * falls_then_rises
            return torch.stack([torch.zeros_like(scores), scores], dim=1)

    network = Network()
    solver = PPOCandidateSolver(network, 0.99, policy_learning_rate=0.1, policy_step=2.0)
    # the first half of the states is the validation half
    solver.rng = SimpleNamespace(permutation=np.arange)
    features = torch.tensor([[0.0, 1.0]] * 4 + [[1.0, 0.0]] * 4, dtype=torch.float64)
    value, epochs = solver.policy_update(
        features, torch.zeros(8, dtype=torch.int64), torch.ones(8, dtype=torch.float64),
        torch.tensor([[False, True]] * 8), torch.tensor([[0.0, -1.0]] * 8, dtype=torch.float64),
        torch.ones(8, dtype=torch.int64), policy_epochs=60, batch_size=8, update_threads=1)
    # the squares of a validation state start at 4, rise until the position is 1/2 and are below 4 from position 1 on
    assert epochs > 10 and value < 4
    assert float(network.position) > 1


def test_a_state_with_only_zero_advantages_keeps_its_scores_as_targets():
    network = torch.nn.Linear(4, 3, bias=False, dtype=torch.float64)
    before = network.weight.detach().clone()
    candidates = torch.tensor([[False, True, True]] * 4)
    advantages = torch.tensor([[0.0, -5.0, 2.0], [0.0, 0.0, 0.0], [0.0, 300.0, 100.0], [0.0, -1.0, 7.0]],
                              dtype=torch.float64)
    solver = PPOCandidateSolver(network, 0.99, policy_learning_rate=1e-2)
    solver.rng = np.random.default_rng(3)
    solver.policy_update(torch.eye(4, dtype=torch.float64).repeat(8, 1), torch.zeros(32, dtype=torch.int64),
                         torch.ones(32, dtype=torch.float64), candidates.repeat(8, 1), advantages.repeat(8, 1),
                         torch.tensor([1, 2, 3, 4]).repeat(8), policy_epochs=20, batch_size=4, update_threads=1)
    with torch.no_grad():
        assert torch.equal(network.weight[:, 1], before[:, 1])
        assert not torch.equal(network.weight, before)


def test_the_weights_are_a_power_of_the_compared_periods_with_the_slope_of_the_mean_absolute_advantages():
    compared_periods = torch.tensor([1, 2, 5, 9, 30])
    scales = 40.0 * compared_periods.to(torch.float64) ** 0.7
    scales[3] = 0.0
    weights = candidate.period_weights(scales, compared_periods)
    expected = compared_periods.numpy() ** 0.7
    np.testing.assert_allclose(weights.numpy(), expected / expected.mean(), rtol=1e-9)
    one_length = candidate.period_weights(torch.tensor([3.0, 8.0], dtype=torch.float64), torch.tensor([4, 4]))
    np.testing.assert_allclose(one_length.numpy(), 1.0, rtol=1e-12)


def test_the_fit_and_the_candidates_include_the_cost_coefficient(env):
    agent = AtomicActionAgent(env, discount_factor=env.discount_factor,
                              policy_network_spec={'hidden_sizes': [8], 'structure': 'atomic_cost'})
    features, feasible, actions, weights, candidates, _, compared_periods = update_inputs(agent)
    # The advantage of a candidate is its atomic cost minus that of the greedy action, so the targets are the scores
    # with a larger cost coefficient.
    with torch.no_grad():
        costs = agent.policy_network.atomic_costs(features)
    advantages = torch.where(candidates, costs - costs.gather(1, actions[:, None]), torch.zeros_like(costs))
    solver = PPOCandidateSolver(agent.policy_network, agent.discount_factor, policy_learning_rate=1e-3)
    solver.rng = np.random.default_rng(3)
    saved = network_coefficients(agent.policy_network)
    assert float(saved['cost_coefficient']) == 0.0
    solver.policy_update(features, actions, weights, candidates, advantages, compared_periods, policy_epochs=50,
                         batch_size=16, update_threads=1)
    fitted = float(agent.policy_network.cost_coefficient)
    assert fitted > 0.0
    candidate.share_with_workers(agent)
    scenarios = scenarios_of(agent, 8, seed=7)
    step, _, _ = solver.step_search(None, saved, features, feasible, actions, state_rows(
        initial_state_sampler(env)(1, 8)), scenarios)
    assert float(agent.policy_network.cost_coefficient) == pytest.approx(step * fitted)


def test_least_squares_update_does_not_depend_on_the_unit_of_the_advantages(env):
    agent = make_agent(env)
    inputs = update_inputs(agent)
    scaled = (*inputs[:5], 1000 * inputs[5], inputs[6])
    updated = []
    for of in (inputs, scaled):
        network = copy.deepcopy(agent.policy_network)
        solver = PPOCandidateSolver(network, agent.discount_factor, policy_step=0.5)
        solver.rng = np.random.default_rng(3)
        solver.policy_update(*without_feasible(of), policy_epochs=3, batch_size=16, update_threads=1)
        updated.append(network_coefficients(network))
    for name, value in updated[0].items():
        np.testing.assert_allclose(updated[1][name], value, rtol=1e-6, atol=1e-9)


def test_least_squares_update_moves_the_greedy_action_to_a_candidate_with_a_large_negative_advantage(env):
    agent = make_agent(env)
    inputs = update_inputs(agent)
    features, feasible, actions, weights, candidates, _, compared_periods = inputs
    row, greedy, better, _ = first_candidate_row(inputs)
    only = torch.zeros_like(candidates[row:row + 1])
    only[0, better] = True
    network = torch.nn.Linear(features.shape[1], feasible.shape[1], dtype=features.dtype)
    with torch.no_grad():
        network.weight.zero_()
        network.bias.zero_()
        network.bias[greedy] = 0.5
    solver = PPOCandidateSolver(network, agent.discount_factor, policy_learning_rate=1e-2, policy_step=1.5)
    solver.rng = np.random.default_rng(3)
    twice = lambda tensor: tensor[[row, row]]
    solver.policy_update(twice(features), twice(actions), twice(weights), only.repeat(2, 1),
                         torch.where(only, -10.0, 0.0).to(torch.float64).repeat(2, 1), twice(compared_periods),
                         policy_epochs=2000, batch_size=16, update_threads=1)
    with torch.no_grad():
        scores = network(features[row:row + 1])[0]
    assert float(scores[better] - scores[greedy]) == pytest.approx(1.5 - 0.5, abs=0.05)


def first_candidate_row(inputs):
    """The first sampled state with a candidate: its row, its greedy action, its first candidate and a feasible
    action that is neither."""
    _, feasible, actions, _, candidates, _, _ = inputs
    row = int(torch.nonzero(candidates.any(dim=1))[0, 0])
    greedy, first = int(actions[row]), int(torch.nonzero(candidates[row])[0, 0])
    other = next(a for a in torch.nonzero(feasible[row])[:, 0].tolist() if a not in (greedy, first))
    return row, greedy, first, other


# ----- training -----

def decreasing_heldout_costs(rejected_calls=(), calls=None):
    count = {'calls': 0}

    def costs(pool, coefficients, states, scenarios):
        count['calls'] += 1
        if calls is not None:
            calls.append((states, scenarios[0], scenarios[1]))
        return torch.full((len(states),), 1000.0 - count['calls']) + 1e6 * (count['calls'] in rejected_calls)
    return costs


def test_training_logs_every_iteration_and_ends_with_the_last_iterate(env, monkeypatch):
    monkeypatch.setattr(candidate, 'heldout_costs', decreasing_heldout_costs())
    agent = make_agent(env)
    result = agent.train_candidate(**settings(env, policy_epochs=20))
    assert set(result) == STATE_KEYS
    assert (result['iteration'], result['finished']) == (3, True)
    log = result['log']
    assert [row['iteration'] for row in log] == [1, 2, 3]
    for row in log:
        assert set(row) == LOG_KEYS
        assert row['visited_pairs'] > row['sampled_states'] > 0 and row['candidate_pairs'] > 0
        assert row['policy_cost'] > 0 and row['heldout_cost'] > 0
        assert row['accepted'] == 1
    again = agent.train_candidate(**settings(env, policy_epochs=20, state=result))
    assert again['log'] == result['log']


def test_the_random_start_is_the_network_as_built(env):
    agent = make_agent(env)
    before = network_coefficients(agent.policy_network)
    result = agent.train_candidate(**settings(env, max_iterations=0))
    assert (result['iteration'], result['finished']) == (0, True)
    for name, value in result['policy_coefficients'].items():
        np.testing.assert_array_equal(value, before[name])


@pytest.mark.parametrize('change, accepted', [([-1.0, 1.0, -1.0, 1.0], False), ([-3.0, 1.0, -3.0, 1.0], False),
                                              ([-10.0, -9.0, -11.0, -10.0], True)])
def test_a_proposal_is_accepted_only_when_the_upper_end_of_the_95_percent_interval_of_the_change_is_below_0(
        env, monkeypatch, change, accepted):
    agent = make_agent(env)
    solver = PPOCandidateSolver(agent.policy_network, env.discount_factor)
    solver.costs_on_heldout = torch.full((4,), 1000.0)
    after = 1000.0 + torch.tensor(change, dtype=torch.float64)
    monkeypatch.setattr(candidate, 'heldout_costs', lambda pool, coefficients, states, scenarios: after)
    result = solver.acceptance_test(None, network_coefficients(agent.policy_network), None, None)
    paired = torch.tensor(change, dtype=torch.float64)
    half_window = 1.96 * float(paired.std(correction=1)) / 2
    assert result == (accepted, pytest.approx(float(paired.mean())), pytest.approx(half_window))
    assert (float(paired.mean()) + half_window < 0) == accepted
    assert torch.equal(solver.costs_on_heldout, after if accepted else torch.full((4,), 1000.0))


def recorded_heldout_costs(monkeypatch, changes):
    """heldout_costs whose calls are recorded: 1,000 for the coefficients of the first call and for coefficients seen
    before, and 1,000 plus the next (mean, half width) of changes for new coefficients."""
    calls, seen, changes = [], [], iter(changes)

    def costs(pool, coefficients, states, scenarios):
        calls.append((coefficients, states, scenarios))
        key = np.concatenate([value.ravel() for value in coefficients.values()])
        if not any(np.array_equal(key, other) for other in seen):
            mean, half_width = next(changes) if seen else (0.0, 0.0)
            seen.append(key)
            spread = half_width * len(states) ** 0.5 / 1.96 * ((len(states) - 1) / len(states)) ** 0.5
            values = 1000.0 + mean + spread * torch.tensor([-1.0, 1.0], dtype=torch.float64).repeat(len(states) // 2)
            costs.values.append(values)
        return costs.values[[np.array_equal(key, other) for other in seen].index(True)]

    costs.values = []
    monkeypatch.setattr(candidate, 'heldout_costs', costs)
    return calls


def test_every_iteration_fits_the_policy_once(env, monkeypatch):
    recorded_heldout_costs(monkeypatch, [(5.0, 1.0)] * 20)
    updates, update = [], PPOCandidateSolver.policy_update
    monkeypatch.setattr(PPOCandidateSolver, 'policy_update',
                        lambda self, *arguments: updates.append(self.iteration) or update(self, *arguments))
    monkeypatch.setattr(candidate, 'changed_greedy_actions', lambda *arguments: 1)
    log = make_agent(env).train_candidate(**settings(env))['log']
    assert updates == [1, 2, 3]
    assert [row['accepted'] for row in log] == [0, 0, 0]


def shifted_update(solver, features, *arguments, shift=1.0):
    with torch.no_grad():
        for parameter in solver.policy_network.parameters():
            parameter += shift
    return 0.5, 7


def test_the_candidates_are_the_current_coefficients_plus_a_step_times_the_fitted_change(env, monkeypatch):
    calls = recorded_heldout_costs(monkeypatch, [(-1.0, 0.5), (-2.0, 0.5), (-1.5, 0.5)])
    monkeypatch.setattr(PPOCandidateSolver, 'policy_update', shifted_update)
    monkeypatch.setattr(candidate, 'changed_greedy_actions', lambda *arguments: 3)
    agent = make_agent(env)
    before = network_coefficients(agent.policy_network)
    result = agent.train_candidate(**settings(env, max_iterations=1))
    shifts = [np.unique(np.concatenate([(coefficients[name] - before[name]).round(12).ravel() for name in before]))
              for coefficients, _, _ in calls]
    # the test paths under the current policy, the selection paths under it and the candidates, the test of the best
    assert [shift.tolist() for shift in shifts] == [[0.0], [0.0], [2.0], [1.0], [0.5], [1.0]]
    row = result['log'][0]
    assert (row['objective'], row['epochs'], row['step'], row['changed_states'], row['accepted']) == (0.5, 7, 1.0, 3, 1)
    assert row['selection_changes'] == pytest.approx([-1.0, -2.0, -1.5])
    for name, value in result['policy_coefficients'].items():
        np.testing.assert_allclose(value, before[name] + 1.0, rtol=0, atol=1e-12)


@pytest.mark.parametrize('changes, step', [
    ([(-930, 324), (-584, 300)], 2.0),
    ([(694, 1031), (-1331, 871), (-1055, 736)], 1.0),
    ([(-35, 460), (-315, 244), (-356, 237), (-168, 99)], 0.5),
    ([(-302, 353), (-189, 224), (-279, 365)], 1.0),
])
def test_the_step_is_halved_while_the_upper_end_of_the_95_percent_interval_of_the_change_decreases(
        env, monkeypatch, changes, step):
    recorded_heldout_costs(monkeypatch, changes)
    monkeypatch.setattr(PPOCandidateSolver, 'policy_update', shifted_update)
    monkeypatch.setattr(candidate, 'changed_greedy_actions', lambda *arguments: 1)
    row = make_agent(env).train_candidate(**settings(env, max_iterations=1))['log'][0]
    assert row['selection_changes'] == pytest.approx([change for change, _ in changes])
    assert row['step'] == step


def test_the_search_stops_at_a_candidate_that_changes_no_greedy_action_at_the_sampled_states(env, monkeypatch):
    calls = recorded_heldout_costs(monkeypatch, [(9.0, 1.0), (4.0, 1.0)])
    changed = iter([5, 2, 0])
    monkeypatch.setattr(PPOCandidateSolver, 'policy_update', shifted_update)
    monkeypatch.setattr(candidate, 'changed_greedy_actions', lambda *arguments: next(changed))
    agent = make_agent(env)
    before = network_coefficients(agent.policy_network)
    result = agent.train_candidate(**settings(env, max_iterations=1))
    row = result['log'][0]
    assert row['selection_changes'] == pytest.approx([9.0, 4.0])
    # a candidate that is not cheaper on the selection paths is not tested
    assert len(calls) == 4
    assert (row['step'], row['changed_states'], row['accepted'], row['heldout_change']) == (0.0, 0, 0, 0.0)
    for name, value in result['policy_coefficients'].items():
        np.testing.assert_array_equal(value, before[name])


def test_every_iteration_selects_the_step_on_new_paths_and_tests_on_the_same_paths(env, monkeypatch):
    calls = recorded_heldout_costs(monkeypatch, [(-1.0, 0.5), (0.0, 0.5), (-2.0, 0.5), (0.0, 0.5), (-3.0, 0.5),
                                                 (0.0, 0.5)])
    monkeypatch.setattr(PPOCandidateSolver, 'policy_update', shifted_update)
    monkeypatch.setattr(candidate, 'changed_greedy_actions', lambda *arguments: 1)
    make_agent(env).train_candidate(**settings(env, max_iterations=3))
    # the test paths under the first policy, then in every iteration four sets of selection paths and the test paths
    assert len(calls) == 1 + 3 * 4
    paths = [np.concatenate([array.numpy().ravel() for array in scenarios]) for _, _, scenarios in calls]
    test, selection = [paths[0]] + paths[4::4], [paths[start:start + 3] for start in (1, 5, 9)]
    assert all(np.array_equal(test[0], other) for other in test)
    assert all(np.array_equal(own[0], other) for own in selection for other in own)
    assert not any(np.array_equal(one, other) for one, other in itertools.combinations(
        [test[0]] + [own[0] for own in selection], 2))
    assert all(torch.equal(calls[0][1], states) for _, states, _ in calls)


def test_the_states_of_the_test_paths_come_after_those_of_every_training_iteration(env):
    blocks, sampler = [], initial_state_sampler(env)
    make_agent(env).train_candidate(**settings(env, max_iterations=3, initial_state_sampler=lambda iteration, size: (
        blocks.append((iteration * size, (iteration + 1) * size)) or sampler(iteration, size))))
    test, *training = blocks
    assert training == [(8, 16), (16, 24), (24, 32)]
    assert test == (32, 36)


def test_the_test_cost_decreases_at_every_update_and_only_then(env):
    log = make_agent(env).train_candidate(**settings(env, sample_path_number=32, heldout_path_number=16,
                                                     max_iterations=6, policy_epochs=30))['log']
    assert 0 < sum(row['accepted'] for row in log)
    for before, row in zip(log, log[1:]):
        assert (row['heldout_cost'] < before['heldout_cost']) == bool(row['accepted'])
        assert row['heldout_cost'] == pytest.approx(before['heldout_cost'] + row['accepted'] * row['heldout_change'])


def recorded_fits(monkeypatch):
    """The features of the states that every policy update fits. Each update shifts the coefficients by a new amount."""
    fits = []
    monkeypatch.setattr(PPOCandidateSolver, 'policy_update', lambda self, features, *data: (
        fits.append(features) or shifted_update(self, features, shift=1 + 0.1 * len(fits))))
    monkeypatch.setattr(candidate, 'changed_greedy_actions', lambda *arguments: 1)
    return fits


def test_an_iteration_without_update_keeps_its_step_1_data_for_the_next_fit_until_an_update(env, monkeypatch):
    recorded_heldout_costs(monkeypatch, [(5.0, 1.0), (6.0, 1.0)] * 2 + [(-5.0, 1.0), (-3.0, 1.0)] + [(5.0, 1.0)] * 4)
    fits = recorded_fits(monkeypatch)
    log = make_agent(env).train_candidate(**settings(env, max_iterations=5))['log']
    assert [row['accepted'] for row in log] == [0, 0, 1, 0, 0]
    assert [row['fitted_iterations'] for row in log] == [1, 2, 3, 1, 2]
    own = [row['sampled_states'] for row in log]
    assert [len(features) for features in fits] == [own[0], sum(own[:2]), sum(own[:3]), own[3], sum(own[3:])]
    assert torch.equal(fits[1][:own[0]], fits[0]) and torch.equal(fits[2][:sum(own[:2])], fits[1])
    assert torch.equal(fits[4][:own[3]], fits[3])


def test_training_stops_after_the_set_number_of_iterations_without_update(env, monkeypatch):
    recorded_heldout_costs(monkeypatch, [(5.0, 1.0), (6.0, 1.0), (-5.0, 1.0), (-3.0, 1.0)] + [(5.0, 1.0)] * 6)
    recorded_fits(monkeypatch)
    saved = []
    result = make_agent(env).train_candidate(**settings(env, max_iterations=9, max_iterations_without_update=3,
                                                        checkpoint=saved.append, checkpoint_every=100))
    assert [row['accepted'] for row in result['log']] == [0, 1, 0, 0, 0]
    assert (result['iteration'], result['finished'], result['kept']) == (5, True, [])
    assert [(state['iteration'], state['finished']) for state in saved] == [(5, True)]


def test_the_solver_has_no_objective_but_the_least_squares_update(env):
    agent = make_agent(env)
    with pytest.raises(TypeError, match='objective'):
        PPOCandidateSolver(agent.policy_network, agent.discount_factor, objective='least_squares')
    with pytest.raises(TypeError, match='objective'):
        agent.train_candidate(**settings(env, objective='least_squares'))
    assert not hasattr(candidate, 'OBJECTIVES')


def test_a_proposal_with_a_non_finite_objective_stops_the_training(env, monkeypatch):
    monkeypatch.setattr(PPOCandidateSolver, 'policy_update', lambda self, *arguments: (float('nan'), 1))
    with pytest.raises(RuntimeError, match='non-finite'):
        make_agent(env).train_candidate(**settings(env, max_iterations=1))


def test_training_compares_the_set_number_of_periods(env, monkeypatch):
    compared, update = [], PPOCandidateSolver.policy_update
    monkeypatch.setattr(PPOCandidateSolver, 'policy_update', lambda self, *arguments: (
        compared.append(arguments[5]) or update(self, *arguments)))
    make_agent(env).train_candidate(**settings(env, max_iterations=2, advantage_periods=3))
    assert len(compared) == 2 and all(bool((periods == 4).all()) for periods in compared)


def test_advantage_periods_must_not_be_negative(env):
    with pytest.raises(ValueError, match='advantage_periods'):
        make_agent(env).train_candidate(**settings(env, advantage_periods=-1))


def test_an_iteration_without_a_sampled_state_stops_the_training(env):
    with pytest.raises(ValueError, match='sampling_interval'):
        make_agent(env).train_candidate(**settings(env, max_iterations=1, sampling_interval=10 ** 9))


def test_resumed_training_equals_uninterrupted_training(env):
    saved = []
    training = settings(env, sample_path_number=32, heldout_path_number=16, max_iterations=6,
                        max_iterations_without_update=3, policy_epochs=10)
    uninterrupted = make_agent(env).train_candidate(**training, checkpoint=saved.append)
    accepted = [row['accepted'] for row in uninterrupted['log']]
    assert [state['finished'] for state in saved] == [False] * (len(saved) - 1) + [True]
    interrupted = saved[accepted.index(0, accepted.index(1))]
    assert not interrupted['finished'] and accepted.count(1) > 1
    assert len(interrupted['kept']) == 1 and all(isinstance(column, np.ndarray) for column in interrupted['kept'][0])
    resumed = make_agent(env).train_candidate(**training, state=interrupted)
    timings = ('seconds', 'evaluation_seconds', 'update_seconds', 'selection_seconds', 'heldout_seconds')
    without_seconds = lambda log: [{key: value for key, value in row.items() if key not in timings} for row in log]
    assert without_seconds(resumed['log']) == without_seconds(uninterrupted['log'])
    assert (resumed['iteration'], resumed['finished']) == (uninterrupted['iteration'], True)
    for name, value in uninterrupted['policy_coefficients'].items():
        np.testing.assert_array_equal(resumed['policy_coefficients'][name], value)
    assert resumed['rng_state'] == uninterrupted['rng_state']
    assert len(resumed['iteration_coefficients']) == len(uninterrupted['iteration_coefficients']) == len(accepted)
    for resumed_iteration, uninterrupted_iteration in zip(resumed['iteration_coefficients'],
                                                          uninterrupted['iteration_coefficients']):
        for name, value in uninterrupted_iteration.items():
            np.testing.assert_array_equal(resumed_iteration[name], value)


def test_the_coefficients_of_every_iteration_are_those_its_step_1_follows(env, monkeypatch):
    monkeypatch.setattr(candidate, 'heldout_costs', decreasing_heldout_costs())
    agent = make_agent(env)
    before = network_coefficients(agent.policy_network)
    followed = []
    evaluation = PPOCandidateSolver.policy_evaluation

    def recording(solver, *arguments):
        followed.append(network_coefficients(solver.policy_network))
        return evaluation(solver, *arguments)

    monkeypatch.setattr(PPOCandidateSolver, 'policy_evaluation', recording)
    result = agent.train_candidate(**settings(env))
    assert len(result['iteration_coefficients']) == len(followed) == 3
    for name, value in before.items():
        np.testing.assert_array_equal(result['iteration_coefficients'][0][name], value)
    for saved, step_1 in zip(result['iteration_coefficients'], followed):
        for name, value in step_1.items():
            np.testing.assert_array_equal(saved[name], value)


def test_systematic_rows_needs_rows_sorted_by_path():
    with pytest.raises(ValueError, match="sorted by path"):
        candidate.systematic_rows(torch.tensor([0, 1, 0]), torch.tensor([True, True, True]), 2,
                                  np.random.default_rng(0))


@pytest.mark.parametrize('task', ['_candidate_task', '_heldout_task'])
def test_a_task_needs_the_agent_that_share_with_workers_gives(monkeypatch, task):
    monkeypatch.setattr(candidate, '_SHARED', {})
    with pytest.raises(RuntimeError, match="share_with_workers"):
        getattr(candidate, task)((None,) * (6 if task == '_candidate_task' else 3))
