"""PPORolloutSolver: policy training with exact rollout advantages and the acceptance test on held-out sample
paths, on the toy64 instance with a small policy network."""
import copy
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

torch = pytest.importorskip("torch")

from decision_maker.atomic_action_agent import AtomicActionAgent
from experiments import get_config_by_type
from importance_sampling import arrays_from_sample_paths, build_proposal
from metaheuristic_algorithm import ppo_rollout_solver as rollout
from metaheuristic_algorithm.ppo_rollout_solver import PPORolloutSolver, _TRAINING_STREAM, ROUNDOFF
from metaheuristic_algorithm.ppo_solver import feasible_log_probabilities, network_coefficients

STATE_KEYS = {'policy_coefficients', 'optimizer_state', 'iteration', 'finished', 'log', 'rng_state',
              'best_coefficients', 'best_iteration', 'heldout_costs', 'best_heldout_costs', 'since_best'}
LOG_KEYS = {'iteration', 'seconds', 'policy_cost', 'policy_cost_half_window', 'visited_pairs', 'deviation_pairs',
            'coupled_fraction', 'clipped_objective', 'proposals', 'learning_rate', 'heldout_cost', 'heldout_change',
            'heldout_half_window', 'accepted', 'new_best', 'best_heldout_cost', 'best_iteration', 'returned'}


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


def settings(env, **kwargs):
    options = dict(sample_path_number=8, sample_path_proposal=proposal(), initial_state_sampler=initial_state_sampler(env),
                   heldout_path_number=4, patience=2, initial_greedy_probability=0.6, workers=1, max_iterations=3,
                   clip_parameter=0.2, policy_epochs=2, batch_size=64, checkpoint_every=1, verbose=False,
                   update_threads=1)
    options.update(kwargs)
    return options


def scenarios_of(agent, size, seed, discount_factor_proposal=0.9):
    """(lengths, arrivals, factors) of size sample paths of the proposal, as float64 and int64 tensors."""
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
    """The greedy atomic actions of one state to the end-of-period action, one at a time as solve() takes them.
    Returns the state before the end-of-period action and the atomic costs of the period from the state on."""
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
    """The greedy policy's cost from the state in period period of scenario scenario to the end of its sample path,
    one period at a time: the likelihood ratio factor of a period times its atomic costs."""
    lengths, arrivals, factors = scenarios
    total, current = 0.0, state
    for t in range(period, int(lengths[scenario]) + 1):
        end_state, cost = greedy_one_state(agent, current)
        total += float(factors[scenario, t - 1]) * cost
        current = rollout.next_period_first_states(agent, end_state[None, :], torch.tensor([scenario]),
                                                   torch.tensor([t]), arrivals)[0]
    return total


# ----- the greedy policy on sample paths -----

def test_finish_period_takes_the_greedy_actions_to_the_end_of_period_action(env):
    agent = make_agent(env)
    states = state_rows(initial_state_sampler(env)(0, 6))
    end_states, costs = rollout.finish_period(agent, states)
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
    costs = rollout.greedy_cost(agent, states, scenario, period, scenarios)
    for row in range(5):
        assert costs[row].item() == pytest.approx(
            greedy_cost_one_path(agent, states[row], row, int(period[row]), scenarios), rel=1e-12)


# ----- Step 1: the visited rows and their exact rollout advantages -----

def sampled_rows(agent, size, seed, discount_factor_proposal=0.9):
    """The rows of size sample paths walked by the stochastic policy, as sample_rows returns them, with the
    scenarios of the paths."""
    scenarios = scenarios_of(agent, size, seed, discount_factor_proposal)
    initial_states = initial_state_sampler(agent.env)(1, size)
    rollout.share_with_workers(agent, None)
    rows = rollout.sample_rows(initial_states, tuple(array.numpy() for array in scenarios), seed)
    return {key: torch.as_tensor(value) if isinstance(value, np.ndarray) else value for key, value in rows.items()}, scenarios


def reference_advantages(agent, rows, scenarios):
    """The exact rollout advantage of every row with two full greedy branches per deviation row: the cost of the
    sampled action and of the greedy continuation after it, minus the same for the greedy action, both on the
    arrivals of the row's own sample path, divided by the likelihood ratio factor of the row's period."""
    lengths, arrivals, factors = scenarios
    horizon, end = agent.env.planning_horizon, agent.end_of_period_action
    states, actions, costs, weights = rows['states'], rows['actions'], rows['costs'], rows['weights']
    scenario, period = rows['scenario'], rows['period']
    greedy = feasible_log_probabilities(agent.policy_network(states / agent.feature_scale), rows['feasible']).argmax(dim=1)
    advantages = torch.zeros(len(states), dtype=torch.float64)
    for k in torch.nonzero(actions != greedy)[:, 0].tolist():
        state, omega, t = states[k], int(scenario[k]), int(period[k])
        continuation = {}
        for action in (int(actions[k]), int(greedy[k])):
            if action == end:
                if t >= int(lengths[omega]):
                    continuation[action] = (float(state[2 * horizon:] @ agent.postponing_costs), 0.0)
                    continue
                first = rollout.next_period_first_states(agent, state[None, :], torch.tensor([omega]), torch.tensor([t]), arrivals)[0]
                continuation[action] = (float(state[2 * horizon:] @ agent.postponing_costs),
                                        greedy_cost_one_path(agent, first, omega, t + 1, scenarios))
            else:
                booked, cost = agent._book(state[None, :], torch.tensor([action]))
                continuation[action] = (float(cost[0]), greedy_cost_one_path(agent, booked[0], omega, t, scenarios))
        (cost_a, after_a), (cost_g, after_g) = continuation[int(actions[k])], continuation[int(greedy[k])]
        assert cost_a == pytest.approx(float(costs[k]))
        advantages[k] = cost_a - cost_g + (after_a - after_g) / float(weights[k])
    advantages[advantages.abs() < ROUNDOFF] = 0.0
    return advantages, greedy


def test_rows_of_step_1_are_the_visited_pairs_of_the_sample_paths_in_path_order(env):
    agent = make_agent(env)
    rows, (lengths, arrivals, factors) = sampled_rows(agent, 6, seed=11)
    assert set(rows) == {'states', 'feasible', 'actions', 'log_probabilities', 'costs', 'weights', 'scenario',
                         'period', 'path_costs', 'advantages', 'deviation', 'rounds', 'coupled'}
    end = agent.end_of_period_action
    assert torch.equal(torch.unique(rows['scenario']), torch.arange(6))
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
    assert torch.equal(rows['feasible'].gather(1, rows['actions'][:, None])[:, 0], torch.ones(len(rows['actions']), dtype=torch.bool))
    assert bool((rows['log_probabilities'] <= 0).all())


def test_rollout_advantages_equal_the_reference_with_two_full_greedy_branches_per_deviation_row(env):
    agent = make_agent(env)
    rows, scenarios = sampled_rows(agent, 12, seed=7, discount_factor_proposal=0.95)
    expected, greedy = reference_advantages(agent, rows, scenarios)
    deviation = rows['actions'] != greedy
    assert torch.equal(rows['deviation'], deviation)
    assert int(rows['deviation'].sum()) > 20
    assert rows['coupled'] > 0, 'no branch merged into a visited first state of a period'
    assert len(rows['rounds']) == int(deviation.sum())
    torch.testing.assert_close(rows['advantages'], expected, rtol=1e-9, atol=1e-9)
    assert torch.equal(rows['advantages'][~deviation], torch.zeros(int((~deviation).sum()), dtype=torch.float64))


def test_rows_of_step_1_depend_on_the_seed_only(env):
    agent = make_agent(env)
    rows, _ = sampled_rows(agent, 4, seed=5)
    again, _ = sampled_rows(agent, 4, seed=5)
    other, _ = sampled_rows(agent, 4, seed=6)
    for key in rows:
        np.testing.assert_array_equal(np.asarray(rows[key]), np.asarray(again[key]))
    assert not torch.equal(rows['actions'], other['actions'])


def test_step_1_does_not_depend_on_the_number_of_worker_processes(env, monkeypatch):
    monkeypatch.setattr(rollout, 'CHUNK_PATHS', 3)
    results = []
    for workers in (1, 3):
        agent = make_agent(env)
        solver = PPORolloutSolver(agent.policy_network, env.discount_factor)
        solver.rng = np.random.default_rng([agent.seed, 0, _TRAINING_STREAM])
        solver.iteration = 1
        rollout.share_with_workers(agent, None)
        pool = rollout.worker_pool(workers)
        try:
            result = solver.policy_evaluation(agent, 8, proposal(), initial_state_sampler(env), pool)
        finally:
            if pool is not None:
                pool.close()
        results.append((result, solver.rng.bit_generator.state))
    (one, state_one), (three, state_three) = results
    assert state_one == state_three
    for tensor_one, tensor_three in zip(one[:-1], three[:-1]):
        assert torch.equal(tensor_one, tensor_three)
    assert one[-1] == three[-1]
    assert set(one[-1]) == {'policy_cost', 'policy_cost_half_window', 'visited_pairs', 'deviation_pairs', 'coupled_fraction'}


# ----- Step 2: the policy update -----

def update_inputs(agent):
    rows, _ = sampled_rows(agent, 12, seed=7, discount_factor_proposal=0.95)
    return (rows['states'] / agent.feature_scale, rows['feasible'], rows['actions'], rows['log_probabilities'],
            rows['advantages'], rows['weights'])


def update_with_all_rows(solver, features, feasible, actions, log_probabilities, advantages, weights,
                         clip_parameter, policy_epochs, batch_size):
    def objective(rows):
        selected = feasible_log_probabilities(
            solver.policy_network(features[rows]), feasible[rows]).gather(1, actions[rows, None])[:, 0]
        return rollout.clipped_objective(torch.exp(selected - log_probabilities[rows]), advantages[rows],
                                         weights[rows], clip_parameter)

    for _ in range(policy_epochs):
        for rows in torch.from_numpy(solver.rng.permutation(len(features))).split(batch_size):
            loss = objective(rows) / len(rows)
            solver.policy_optimizer.zero_grad()
            loss.backward()
            solver.policy_optimizer.step()
    with torch.no_grad():
        return float(objective(slice(None)))


def test_policy_update_evaluates_the_network_only_on_the_rows_with_a_nonzero_advantage(env):
    agent = make_agent(env)
    inputs = update_inputs(agent)
    nonzero = int((inputs[4] != 0).sum())
    assert 0 < nonzero < len(inputs[4])
    solver = PPORolloutSolver(agent.policy_network, agent.discount_factor)
    solver.rng = np.random.default_rng(3)
    evaluated = []
    agent.policy_network.register_forward_pre_hook(lambda module, arguments: evaluated.append(len(arguments[0])))
    solver.policy_update(*inputs, clip_parameter=0.2, policy_epochs=2, batch_size=64, update_threads=1)
    assert sum(evaluated) == 3 * nonzero


def test_policy_update_without_the_zero_advantage_rows_equals_the_update_with_all_rows(env):
    agent = make_agent(env)
    inputs = update_inputs(agent)
    reference = PPORolloutSolver(copy.deepcopy(agent.policy_network), agent.discount_factor)
    solver = PPORolloutSolver(agent.policy_network, agent.discount_factor)
    reference.rng, solver.rng = np.random.default_rng(3), np.random.default_rng(3)
    expected = update_with_all_rows(reference, *inputs, clip_parameter=0.2, policy_epochs=2, batch_size=64)
    objective = solver.policy_update(*inputs, clip_parameter=0.2, policy_epochs=2, batch_size=64, update_threads=1)
    assert objective == pytest.approx(expected, rel=1e-9)
    for parameter, expected_parameter in zip(solver.policy_network.parameters(),
                                             reference.policy_network.parameters()):
        torch.testing.assert_close(parameter, expected_parameter, rtol=1e-6, atol=1e-9)
    assert solver.rng.bit_generator.state == reference.rng.bit_generator.state


# ----- the held-out set -----

def test_heldout_set_is_fixed_by_the_seed_and_starts_from_the_first_states_of_the_sampler(env):
    agent = make_agent(env)
    sampler = initial_state_sampler(env)
    states, first_factors, (lengths, arrivals, factors) = rollout.heldout_set(agent, proposal(), sampler, 5, env.discount_factor)
    again = rollout.heldout_set(agent, proposal(), sampler, 5, env.discount_factor)
    assert torch.equal(states, again[0]) and torch.equal(arrivals, again[2][1])
    assert torch.equal(states, state_rows(sampler(0, 5)))
    assert torch.equal(first_factors, factors[:, 0])
    assert len(lengths) == 5 and arrivals.shape[:2] == (5, int(lengths.max()))
    # the training stream of the same seed gives other paths
    assert not torch.equal(arrivals[:, 0], scenarios_of(agent, 5, [agent.seed, 0, _TRAINING_STREAM])[1][:, 0])


def test_heldout_costs_by_chunks_equal_the_greedy_cost_of_all_held_out_paths(env, monkeypatch):
    monkeypatch.setattr(rollout, 'CHUNK_PATHS', 2)
    agent = make_agent(env)
    heldout = rollout.heldout_set(agent, proposal(), initial_state_sampler(env), 5, env.discount_factor)
    rollout.share_with_workers(agent, heldout)
    states, first_factors, scenarios = heldout
    expected = rollout.greedy_cost(agent, states, torch.arange(5), torch.ones(5, dtype=torch.int64), scenarios) / first_factors
    costs = rollout.heldout_costs(None, network_coefficients(agent.policy_network))
    torch.testing.assert_close(costs, expected, rtol=0, atol=0)
    assert float(costs.max()) > 0
    pool = rollout.worker_pool(2)
    try:
        torch.testing.assert_close(rollout.heldout_costs(pool, network_coefficients(agent.policy_network)), expected, rtol=0, atol=0)
    finally:
        pool.close()


# ----- the random start -----

def test_sharpen_policy_scales_the_output_layer_to_the_mean_greedy_probability_and_keeps_the_greedy_actions(env):
    agent = make_agent(env, hidden_sizes=(8, 8))
    states = state_rows(initial_state_sampler(env)(0, 50))
    features, feasible = states / agent.feature_scale, agent._feasible(states)
    before = copy.deepcopy(agent.policy_network.state_dict())
    greedy_before = feasible_log_probabilities(agent.policy_network(features), feasible).argmax(dim=1)
    scale = rollout.sharpen_policy(agent.policy_network, features, feasible, 0.8)
    probabilities = torch.exp(feasible_log_probabilities(agent.policy_network(features), feasible))
    assert probabilities.max(dim=1).values.mean().item() == pytest.approx(0.8, abs=1e-6)
    assert torch.equal(probabilities.argmax(dim=1), greedy_before)
    after = agent.policy_network.state_dict()
    last = [name for name in after if name.startswith('4.')]
    assert last == ['4.weight', '4.bias'] and scale > 1
    for name in after:
        expected = before[name] * scale if name in last else before[name]
        torch.testing.assert_close(after[name], expected, rtol=1e-12, atol=0)


# ----- training -----

def test_training_logs_every_iteration_and_ends_with_the_best_iterate(env):
    agent = make_agent(env)
    result = agent.train_rollout(**settings(env))
    assert set(result) == STATE_KEYS
    assert (result['iteration'], result['finished']) == (3, True)
    log = result['log']
    assert [row['iteration'] for row in log] == [1, 2, 3]
    for row in log:
        assert set(row) == LOG_KEYS
        assert row['visited_pairs'] > 0 and row['policy_cost'] > 0 and row['heldout_cost'] > 0
        assert row['accepted'] in (0, 1) and row['new_best'] in (0, 1) and row['returned'] in (0, 1)
    assert result['best_iteration'] == log[-1]['best_iteration']
    for name, value in result['policy_coefficients'].items():
        np.testing.assert_array_equal(value, result['best_coefficients'][name])
    np.testing.assert_array_equal(result['heldout_costs'], result['best_heldout_costs'])
    assert float(np.mean(result['best_heldout_costs'])) == pytest.approx(log[-1]['best_heldout_cost'])
    assert set(result['optimizer_state']) == {'state', 'param_groups'}


def test_random_start_sharpens_the_policy_on_the_held_out_states_before_the_first_iteration(env):
    agent = make_agent(env)
    states = state_rows(initial_state_sampler(env)(0, 4))
    features, feasible = states / agent.feature_scale, agent._feasible(states)
    greedy_before = feasible_log_probabilities(agent.policy_network(features), feasible).argmax(dim=1)
    agent.train_rollout(**settings(env, max_iterations=0, initial_greedy_probability=0.7))
    probabilities = torch.exp(feasible_log_probabilities(agent.policy_network(features), feasible))
    assert probabilities.max(dim=1).values.mean().item() == pytest.approx(0.7, abs=1e-6)
    assert torch.equal(probabilities.argmax(dim=1), greedy_before)


def test_a_rejected_update_restores_the_network_and_the_optimizer(env, monkeypatch):
    agent = make_agent(env)
    costs = {'calls': 0}
    heldout_costs = rollout.heldout_costs

    def rising_costs(pool, coefficients):
        costs['calls'] += 1
        # the start, then every proposal: a million more on every path, so the paired difference is above its
        # half-window whatever the update did
        return heldout_costs(pool, coefficients) + 1e6 * (costs['calls'] > 1)

    monkeypatch.setattr(rollout, 'heldout_costs', rising_costs)
    solver = PPORolloutSolver(agent.policy_network, env.discount_factor, policy_learning_rate=0.01)
    options = settings(env, max_iterations=2, initial_greedy_probability=0.6)
    result = solver.solve(agent, **options)
    coefficients_after_start = {name: value for name, value in result['best_coefficients'].items()}
    assert [row['accepted'] for row in result['log']] == [0, 0]
    assert [row['new_best'] for row in result['log']] == [0, 0]
    assert result['best_iteration'] == 0
    for name, value in result['policy_coefficients'].items():
        np.testing.assert_array_equal(value, coefficients_after_start[name])
    assert result['optimizer_state']['state'] == {}


def test_the_best_iterate_is_restored_after_patience_iterations_without_a_new_best(env, monkeypatch):
    agent = make_agent(env)
    # The start, a new best, then proposals without a new best. The paths alternate 100 above and below the mean, in
    # the opposite order at every call, so the paired differences have mean shift and half-window about 226: a rise
    # of 50 is accepted.
    shifts = iter([0.0, -50.0, 0.0, 0.0, 0.0])
    calls = {'count': 0}

    def shifted_costs(pool, coefficients):
        calls['count'] += 1
        pattern = torch.tensor([100.0, -100.0, 100.0, -100.0]) * (-1) ** calls['count']
        return 1000.0 + next(shifts) + pattern

    monkeypatch.setattr(rollout, 'heldout_costs', shifted_costs)
    solver = PPORolloutSolver(agent.policy_network, env.discount_factor)
    coefficients = []
    update = PPORolloutSolver.policy_update

    def recording_update(self, *arguments):
        objective = update(self, *arguments)
        coefficients.append(copy.deepcopy(self.policy_network.state_dict()))
        return objective

    monkeypatch.setattr(PPORolloutSolver, 'policy_update', recording_update)
    result = solver.solve(agent, **settings(env, max_iterations=3, patience=2))
    log = result['log']
    assert [row['accepted'] for row in log] == [1, 1, 1]
    assert [row['new_best'] for row in log] == [1, 0, 0]
    assert [row['returned'] for row in log] == [0, 0, 1]
    assert [row['best_iteration'] for row in log] == [1, 1, 1]
    assert [row['heldout_cost'] for row in log] == [950.0, 1000.0, 950.0]
    assert result['since_best'] == 0
    for name, value in result['policy_coefficients'].items():
        torch.testing.assert_close(torch.as_tensor(value), coefficients[0][name], rtol=0, atol=0)


def test_resumed_training_equals_uninterrupted_training(env):
    saved = []
    uninterrupted = make_agent(env).train_rollout(**settings(env, max_iterations=4, checkpoint=saved.append))
    assert [state['iteration'] for state in saved] == [1, 2, 3, 4]
    assert [state['finished'] for state in saved] == [False, False, False, True]
    resumed = make_agent(env).train_rollout(**settings(env, max_iterations=4, state=saved[1]))
    assert (resumed['iteration'], resumed['finished']) == (4, True)
    without_seconds = lambda log: [{key: value for key, value in row.items() if key != 'seconds'} for row in log]
    assert without_seconds(resumed['log']) == without_seconds(uninterrupted['log'])
    for key in ('policy_coefficients', 'best_coefficients'):
        for name, value in uninterrupted[key].items():
            np.testing.assert_array_equal(resumed[key][name], value)
    np.testing.assert_array_equal(resumed['heldout_costs'], uninterrupted['heldout_costs'])
    assert resumed['rng_state'] == uninterrupted['rng_state']


def test_a_finished_state_is_not_trained_again(env):
    agent = make_agent(env)
    result = agent.train_rollout(**settings(env))
    again = agent.train_rollout(**settings(env, state=result))
    assert again['log'] == result['log']
    for name, value in result['policy_coefficients'].items():
        np.testing.assert_array_equal(again['policy_coefficients'][name], value)


def test_solve_defines_one_generator_from_the_seed_and_saves_its_state(env):
    agent = make_agent(env, seed=3)
    solver = PPORolloutSolver(agent.policy_network, env.discount_factor)
    result = solver.solve(agent, **settings(env, max_iterations=1))
    assert result['rng_state'] == solver.rng.bit_generator.state
    assert result['rng_state'] != np.random.default_rng([3, 0, _TRAINING_STREAM]).bit_generator.state
    assert result['rng_state']['bit_generator'] == 'PCG64'


# ----- the step of the proposal -----

def constant_heldout_costs(rejected_calls):
    """A stand-in for heldout_costs: 1000 on every held-out path, a million more at the calls in rejected_calls (the
    start is call 1), so that those proposals are rejected and every other one is accepted with a change of 0."""
    calls = {'count': 0}

    def costs(pool, coefficients):
        calls['count'] += 1
        return torch.full((4,), 1000.0) + 1e6 * (calls['count'] in rejected_calls)
    return costs


def test_a_rejected_proposal_is_re_proposed_from_the_same_rows_with_half_the_step(env, monkeypatch):
    monkeypatch.setattr(rollout, 'heldout_costs', constant_heldout_costs(rejected_calls=(2, 3)))
    evaluations, updates = [], []
    evaluation, update = PPORolloutSolver.policy_evaluation, PPORolloutSolver.policy_update

    def recording_evaluation(self, *arguments):
        result = evaluation(self, *arguments)
        evaluations.append(result[0])
        return result

    def recording_update(self, features, *arguments):
        updates.append((features, self.policy_optimizer.param_groups[0]['lr']))
        return update(self, features, *arguments)

    monkeypatch.setattr(PPORolloutSolver, 'policy_evaluation', recording_evaluation)
    monkeypatch.setattr(PPORolloutSolver, 'policy_update', recording_update)
    agent = make_agent(env)
    solver = PPORolloutSolver(agent.policy_network, env.discount_factor, policy_learning_rate=1e-3)
    log = solver.solve(agent, **settings(env, max_iterations=2, patience=0))['log']
    # iteration 1: two rejected proposals, then an accepted one at a quarter of the step; iteration 2: accepted at
    # half the step, which doubles back to the start value
    assert len(evaluations) == 2 and len(updates) == 4
    assert all(torch.equal(features, updates[0][0]) for features, _ in updates[:3])
    assert not torch.equal(updates[3][0], updates[0][0])
    assert [step for _, step in updates] == [1e-3, 5e-4, 2.5e-4, 5e-4]
    assert [row['proposals'] for row in log] == [3, 1]
    assert [row['learning_rate'] for row in log] == [2.5e-4, 5e-4]
    assert [row['accepted'] for row in log] == [1, 1]
    assert [row['heldout_change'] for row in log] == [0.0, 0.0]
    assert solver.policy_optimizer.param_groups[0]['lr'] == 1e-3


def test_re_proposals_stop_after_the_last_halving_and_keep_the_iterate(env, monkeypatch):
    monkeypatch.setattr(rollout, 'heldout_costs', constant_heldout_costs(rejected_calls=range(2, 100)))
    agent = make_agent(env)
    solver = PPORolloutSolver(agent.policy_network, env.discount_factor, policy_learning_rate=1e-3)
    result = solver.solve(agent, **settings(env, max_iterations=1))
    row = result['log'][0]
    assert (row['proposals'], row['accepted'], row['new_best']) == (rollout.MAX_PROPOSALS, 0, 0)
    assert row['learning_rate'] == pytest.approx(1e-3 / 2 ** (rollout.MAX_PROPOSALS - 1))
    assert solver.policy_optimizer.param_groups[0]['lr'] == pytest.approx(1e-3 / 2 ** (rollout.MAX_PROPOSALS - 1))
    for name, value in result['policy_coefficients'].items():
        np.testing.assert_array_equal(value, result['best_coefficients'][name])
    assert result['best_iteration'] == 0 and result['since_best'] == 1
