"""CoupledRolloutSolver on the toy64 instance with small networks."""
import copy
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

torch = pytest.importorskip("torch")

from decision_maker.atomic_value_agent import AtomicValueAgent
from decision_maker.greedy_simulation import simulated_branches, simulated_update
from experiments import get_config_by_type
from importance_sampling import build_proposal
from metaheuristic_algorithm import coupled_rollout_solver
from metaheuristic_algorithm.coupled_rollout_solver import CoupledRolloutSolver
from metaheuristic_algorithm.ppo_solver import load_network_coefficients, network_coefficients
from test.test_atomic_value_agent import (NETWORK_SPEC, enumerated_action_values, feasible_costs_to_go, make_agent,
                                          periods_of_solve, states_of_period)

STATE_KEYS = {'policy_coefficients', 'value_coefficients', 'iteration', 'finished', 'log', 'iteration_coefficients'}


@pytest.fixture
def env():
    return get_config_by_type("toy64").env


def initial_state_sampler(env):
    def sampler(iteration, size):
        env.reset_random_seeds()
        if iteration:
            env.init_state_qmc_sampler.fast_forward(iteration * size)
        return [env.generate_initial_state() for _ in range(size)]
    return sampler


def proposal(discount_factor_proposal=0.9):
    return build_proposal({"type": "geometric", "discount_factor_proposal": discount_factor_proposal})


def settings(env, **changes):
    return {'sample_path_number': 8, 'sample_path_proposal': proposal(),
            'initial_state_sampler': initial_state_sampler(env), 'sampling_interval': 3, 'max_iterations': 3,
            'policy_epochs': 2, 'batch_size': 32, 'update_threads': 1, **changes}


def new_agent(env, seed=0):
    return AtomicValueAgent(env, env.discount_factor, NETWORK_SPEC, seed=seed)


def sampled_states(agent):
    """A solver, scenarios, and what its line 3 returns for them."""
    solver = CoupledRolloutSolver(agent)
    solver.rng = np.random.default_rng(0)
    scenarios = agent.scenarios(proposal(), 1, initial_state_sampler(agent.env)(1, 6))
    return solver, scenarios, *solver.sampled_states(scenarios, 2)


def same_coefficients(first, second):
    return first.keys() == second.keys() and all(np.array_equal(first[name], second[name]) for name in first)


def without_times(log):
    return [{key: value for key, value in row.items() if key != 'seconds'} for row in log]


def test_line_3_samples_the_atomic_states_that_the_policy_visits(env):
    agent = make_agent(env)
    _, (rows, borders, arrivals, _), states, t, path_states, path_costs = sampled_states(agent)
    visited, periods, first_states, costs = [], [], [], []
    for state, begin, end in zip(agent.tensors(rows), borders, borders[1:]):
        period_costs, later_states = periods_of_solve(agent, state, arrivals[begin:end])
        costs += list(period_costs)
        for period, state in enumerate(torch.cat([state[None], later_states[:-1]]), begin):
            first_states.append(state)
            visited += states_of_period(agent, state)
            periods += [period] * (len(visited) - len(periods))
    np.testing.assert_array_equal(agent.tensors(path_states).numpy(), torch.stack(first_states).numpy())
    np.testing.assert_allclose(path_costs, costs, rtol=1e-6)
    first = np.random.default_rng(0).integers(2)
    visited, periods = torch.stack(visited)[first::2], np.array(periods)[first::2]
    has_booking = agent._feasible(visited).sum(dim=1).numpy() > 1
    np.testing.assert_array_equal(agent.tensors(states).numpy(), visited[has_booking].numpy())
    np.testing.assert_array_equal(t, periods[has_booking])


def test_line_4_follows_a_branch_from_every_sampled_state(env, monkeypatch):
    agent, calls = make_agent(env), []
    monkeypatch.setattr(coupled_rollout_solver, 'simulated_branches',
                        lambda *arguments: calls.append(arguments) or simulated_branches(*arguments))
    solver, scenarios, states, t, *paths = sampled_states(agent)
    *found, weights = solver.policy_evaluation(scenarios, states, t, *paths)
    (*sampled, actions, path_states, path_costs, borders, arrivals, likelihood_ratios, network, _), = calls
    for given, taken in zip((states, t, *paths, *scenarios[1:]), (*sampled, path_states, path_costs, borders, arrivals,
                                                                  likelihood_ratios), strict=True):
        assert given is taken
    np.testing.assert_array_equal(network.outputs, agent.compiled(agent.policy_network).outputs)

    ends = actions == agent.end_of_period_action
    assert 0.3 < ends.mean() < 0.7
    assert agent.feasible_bookings(states[~ends])[np.arange(np.sum(~ends)), actions[~ends]].all()
    assert len(set(actions[~ends])) > 1

    G, *expected = simulated_branches(*calls[0])
    rows = expected[0] >= 0
    for values, expected_values in zip(found, expected, strict=True):
        np.testing.assert_array_equal(values[rows], expected_values[rows])
    np.testing.assert_allclose(weights[rows], (1 / (G ** 2 + np.median(G[G != 0] ** 2)))[expected[0][rows]])


@pytest.mark.parametrize('iteration', [1, 2])
def test_line_5_fits_the_differences_between_the_branches_and_the_sample_path(env, monkeypatch, iteration):
    agent, losses = make_agent(env), []
    solver, scenarios, states, t, path_states, path_costs = sampled_states(agent)
    solver.iteration, minimize = iteration, solver._minimize
    monkeypatch.setattr(solver, '_minimize', lambda loss, network, size, *settings: (
        losses.append(loss(np.arange(size)).item()), minimize(loss, network, size, *settings)))
    branches = solver.policy_evaluation(scenarios, states, t, path_states, path_costs)
    n, t, first_states, costs, totals, weights = (part[branches[0] >= 0] for part in branches)

    def squares():
        """The mean weighted square of equation (3) over the periods of the branches that have a next one."""
        with torch.no_grad():
            V, path_V = (solver.value_network(agent.tensors(rows))[:, 0].numpy()
                         for rows in (first_states, path_states[t]))
        later = totals if iteration == 1 else V - path_V
        G = costs[:-1] + env.discount_factor * later[1:]
        return np.mean((weights[:-1] * ((V - path_V)[:-1] - G) ** 2)[n[1:] == n[:-1]])

    before, policy = squares(), network_coefficients(solver.fitted_network)
    for _ in range(10):
        solver.fit_value_function(path_states, *branches, 32, 3e-3)
    assert losses[0] == pytest.approx(before, rel=1e-4)
    assert squares() < 0.2 * before
    assert same_coefficients(network_coefficients(solver.fitted_network), policy)


def test_the_selection_loss_bounds_what_the_selected_atomic_action_costs_more_than_the_best_one():
    Q, G = torch.randn(2, 200, 9, generator=torch.Generator().manual_seed(0))
    feasible = torch.rand(200, 9, generator=torch.Generator().manual_seed(1)) < 0.5
    feasible[:, 0] = True
    losses = coupled_rollout_solver.selection_loss(Q, G, feasible)
    for loss, q, g, mask in zip(losses, Q, G, feasible):
        q, g = q[mask], g[mask]
        assert loss.item() == pytest.approx(((g - 2 * q).max() + 2 * q[g.argmin()] - g.min()).item(), abs=1e-5)
        assert loss >= g[q.argmin()] - g.min() - 1e-5
    assert torch.equal(coupled_rollout_solver.selection_loss(G, G, feasible), torch.zeros(200))


def test_the_selection_loss_is_lowest_at_the_mean_if_the_errors_are_symmetric():
    mean = torch.tensor([[0.0, 0.3, 0.5, 0.9]], dtype=torch.float64)
    errors = torch.randn(1000, 4, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    Q, G = mean.clone().requires_grad_(), mean + torch.cat([errors, -errors])
    coupled_rollout_solver.selection_loss(Q.expand(G.shape), G, torch.ones(G.shape, dtype=bool)).mean().backward()
    np.testing.assert_allclose(Q.grad, 0, atol=1e-12)


@pytest.mark.parametrize('iteration, steps', [(1, [1]), (2, [0.25, 0.5, 0.75, 1])])
def test_line_6_lowers_the_weighted_sum_of_the_selected_atomic_actions_at_every_step(env, iteration, steps):
    agent, solver_agent = make_agent(env), make_agent(env)
    solver, _, states, *_ = sampled_states(solver_agent)
    solver.iteration = iteration
    arrival_vectors = agent.arrival_vectors(copy.deepcopy(solver.rng))
    present, value = network_coefficients(solver.policy_network), network_coefficients(solver.value_network)
    G = feasible_costs_to_go(agent, agent.value_network, states[:20], arrival_vectors)
    Q = [enumerated_action_values(agent, state) for state in agent.tensors(states[:20])]

    def additional_costs(step):
        """What the atomic actions of the coefficients of this step cost more than the best ones, by the sum."""
        for name, coefficients in agent.policy_network.state_dict().items():
            coefficients.copy_(torch.from_numpy(present[name]).lerp(solver.fitted_network.state_dict()[name], step))
        total = 0.0
        for state, values, costs in zip(agent.tensors(states[:20]), Q, G):
            sums = {action: (1 - step) * values[action] + step * costs[action] for action in values}
            selected = enumerated_action_values(agent, state)
            total += sums[min(selected, key=selected.get)] - min(sums.values())
        return total

    before = np.array([additional_costs(step) for step in steps])
    solver.policy_update(states, 60, 32, 3e-3)
    after = np.array([additional_costs(step) for step in steps])
    assert np.all(after < before) and after.sum() < 0.35 * before.sum()
    fitted = network_coefficients(solver.fitted_network)
    assert same_coefficients(network_coefficients(solver.policy_network), present)
    assert same_coefficients(network_coefficients(solver.value_network), value)
    assert not np.array_equal(fitted['0.weight'], present['0.weight'])
    assert np.array_equal(fitted['2.weight'], present['2.weight']) == (iteration > 1)


def test_line_7_weights_both_predictions_so_that_they_give_the_cost_changes_of_two_steps(env):
    agent = make_agent(env)
    solver, (rows, borders, arrivals, _), *_ = sampled_states(agent)
    solver.iteration, solver.fitted_network = 2, make_agent(env, seed=1).policy_network
    likelihood_ratios = 1.1 ** np.arange(len(arrivals))
    scenarios = rows, borders, arrivals, likelihood_ratios
    cost, change, *weights, step = solver.calibrated_step(scenarios)
    middle = copy.deepcopy(solver.policy_network)
    for coefficients, present, fitted in zip(*(network.parameters() for network in (
            middle, solver.policy_network, solver.fitted_network))):
        coefficients.data[:] = (present + fitted) / 2
    costs = np.array([agent.path_costs(network, scenarios)
                      for network in (solver.policy_network, solver.fitted_network, middle)])
    others = np.arange(len(rows)) != costs[0].argmax()
    changes = (costs[1:] - costs[0])[:, others].mean(axis=1)
    np.testing.assert_allclose([cost, change], [costs[0].mean(), changes[0]])
    present, fitted, middle = (agent.compiled(network) for network in (
        solver.policy_network, solver.fitted_network, middle))
    predictions = [np.add.reduceat(likelihood_ratios * simulated_update(
        rows, borders, arrivals, present, fitted, network, agent.problem)[1:], borders[:-1], axis=1)[:, others].mean(
            axis=1) for network in (fitted, middle)]
    np.testing.assert_allclose(np.array(predictions) @ weights, changes, rtol=1e-3)
    assert step == pytest.approx(max(weights[1], 0) / sum(max(weight, 0) for weight in weights))


@pytest.mark.parametrize('iteration, weights, expected', [
    (2, (0.1, 0.3), 0.75), (2, (0.2, 0.0), 0), (2, (-0.2, 0.1), 1), (2, (0.1, -0.2), 0), (2, (-0.1, -0.2), 0),
    (2, (-0.2, -0.1), 1), (1, (0.1, 0.3), 1)])
def test_the_step_of_line_7(env, monkeypatch, iteration, weights, expected):
    solver, (rows, borders, arrivals, _), *_ = sampled_states(make_agent(env))
    solver.iteration = iteration
    monkeypatch.setattr(AtomicValueAgent, 'path_costs', lambda *arguments: np.full(len(rows), 100.0))
    predictions = iter([(1600.0, -1300.0), (400.0, -1000.0)])
    first_periods = np.isin(np.arange(len(arrivals)), borders)

    def update(*arguments):
        prediction = next(predictions)
        return np.outer([100 + np.dot(prediction, weights), *prediction], first_periods)

    monkeypatch.setattr(coupled_rollout_solver, 'simulated_update', update)
    result = solver.calibrated_step((rows, borders, arrivals, np.ones(len(arrivals))))
    np.testing.assert_allclose(result, [100, np.dot((1600.0, -1300.0), weights), *weights, expected], atol=1e-9)


def test_the_most_expensive_scenario_does_not_count_in_line_7(env, monkeypatch):
    solver, (rows, borders, arrivals, _), *_ = sampled_states(make_agent(env))
    solver.iteration, periods = 2, np.diff(borders)
    costs, expensive = 100.0 * periods, np.arange(len(rows)) == 2
    costs[2] *= 1000
    monkeypatch.setattr(AtomicValueAgent, 'path_costs', lambda *arguments: costs)
    steps, first_periods = iter([1, 0.5]), np.isin(np.arange(len(arrivals)), borders)

    def update(*arguments):
        step, result = next(steps), np.zeros((3, len(arrivals)))
        changes = np.where(expensive, costs * step, -periods * step * (2 - step))
        result[:, first_periods] = costs + changes, periods * step ** 2, -periods * step * (2 - step)
        return result

    monkeypatch.setattr(coupled_rollout_solver, 'simulated_update', update)
    *_, step = solver.calibrated_step((rows, borders, arrivals, np.ones(len(arrivals))))
    assert step == pytest.approx(1)


def test_the_step_of_line_7_is_zero_without_a_new_atomic_action(env):
    solver, scenarios, *_ = sampled_states(make_agent(env))
    solver.iteration = 2
    np.testing.assert_allclose(solver.calibrated_step(scenarios)[1:], 0, atol=1e-6)


@pytest.mark.parametrize('step_rule, costs, expected', [
    ('one', (110, 90), 1), ('halved', (80, 70), 1), ('halved', (110, 90), 0.5), ('halved', (110, 105, 90), 0.25),
    ('halved', (110, 105, 102, 99), 0.125), ('halved', (110, 105, 102, 101), 0)])
def test_the_step_rules_of_the_trials(env, monkeypatch, step_rule, costs, expected):
    solver, (rows, borders, arrivals, _), *_ = sampled_states(make_agent(env))
    solver.iteration = 2
    monkeypatch.setattr(AtomicValueAgent, 'path_costs', lambda *arguments: np.full(len(rows), 100.0))
    first_periods, simulated = np.isin(np.arange(len(arrivals)), borders), iter(costs)
    monkeypatch.setattr(coupled_rollout_solver, 'simulated_update',
                        lambda *arguments: np.outer([next(simulated), 1600.0, -1300.0], first_periods))
    assert solver.calibrated_step((rows, borders, arrivals, np.ones(len(arrivals))), step_rule)[-1] == expected


@pytest.mark.parametrize('iteration', [1, 2])
def test_the_trial_fits_the_policy_cost_on_the_branch_and_on_the_sample_path(env, monkeypatch, iteration):
    agent, losses = make_agent(env), []
    solver, scenarios, states, t, path_states, path_costs = sampled_states(agent)
    likelihood_ratios = 0.9 ** np.arange(len(path_costs))
    scenarios = *scenarios[:3], likelihood_ratios
    solver.iteration, minimize = iteration, solver._minimize
    monkeypatch.setattr(solver, '_minimize', lambda loss, network, size, *settings: (
        losses.append(loss(np.arange(size)).item()), minimize(loss, network, size, *settings)))
    branches = solver.policy_evaluation(scenarios, states, t, path_states, path_costs)
    n, t, first_states, costs, totals, _ = (part[branches[0] >= 0] for part in branches)
    path_totals = np.concatenate([[np.dot(0.9 ** np.arange(end - period), path_costs[period:end])
                                   for period in range(begin, end)]
                                  for begin, end in zip(scenarios[1], scenarios[1][1:])])

    def squares():
        """The mean square over the periods of the branches that have a next one and those of their sample paths."""
        with torch.no_grad():
            V, path_V = (solver.value_network(agent.tensors(rows))[:, 0].numpy()
                         for rows in (first_states, path_states[t]))
        followed, gamma = n[1:] == n[:-1], env.discount_factor
        later, path_later = (path_totals[t] + totals, path_totals[t]) if iteration == 1 else (V, path_V)
        return (np.mean((V[:-1] - path_costs[t[:-1]] - costs[:-1] - gamma * later[1:])[followed] ** 2)
                + np.mean((path_V[:-1] - path_costs[t[:-1]] - gamma * path_later[1:])[followed] ** 2)) / 2

    solver.fit_policy_cost(scenarios, path_states, path_costs, *branches, 32, 0.0)
    with torch.no_grad():
        assert solver.value_network(agent.tensors(path_states)).mean() == pytest.approx(path_totals.mean(), rel=1e-4)
    before = squares()
    assert losses[0] == pytest.approx(before, rel=1e-4)
    for _ in range(10):
        solver.fit_policy_cost(scenarios, path_states, path_costs, *branches, 32, 3e-3)
    assert squares() < 0.5 * before


def test_the_options_of_the_trials_reach_the_solver(env, monkeypatch):
    fits, differences = record_calls(monkeypatch, 'fit_policy_cost'), record_calls(monkeypatch, 'fit_value_function')
    result = new_agent(env).train(**settings(env, step_rule='one', fit_policy_cost=True))
    assert [row['step'] for row in result['log']] == [1, 1, 1]
    assert len(fits) == 3 and not differences


def record_calls(monkeypatch, name):
    """The arguments of every call of the method, what it returns, and the coefficients of the fitted network after
    it."""
    method, calls = getattr(CoupledRolloutSolver, name), []

    def recorded(self, *arguments):
        result = method(self, *arguments)
        calls.append((arguments, result, network_coefficients(self.fitted_network)))
        return result

    monkeypatch.setattr(CoupledRolloutSolver, name, recorded)
    return calls


def test_the_first_sampled_states_standardize_the_fitted_networks(env, monkeypatch):
    calls = record_calls(monkeypatch, 'sampled_states')
    agent = new_agent(env)
    result = agent.train(**settings(env))
    states = agent.tensors(calls[0][1][0])
    for coefficients in (*result['iteration_coefficients'][1:], result['policy_coefficients'],
                         result['value_coefficients']):
        np.testing.assert_allclose(coefficients['mean'], states.mean(dim=0), rtol=1e-5)
        np.testing.assert_allclose(coefficients['scale'], states.std(dim=0).clamp(min=1.0), rtol=1e-5)


def test_every_iteration_moves_the_coefficients_by_the_step_of_line_7(env, monkeypatch):
    steps, saved = iter([1.0, 0.25, 0.0, 0.5]), []
    monkeypatch.setattr(CoupledRolloutSolver, 'calibrated_step', lambda *arguments: (100, -1, 2, -3, next(steps)))
    updates = record_calls(monkeypatch, 'policy_update')
    result = new_agent(env).train(**settings(env, max_iterations=4, checkpoint=saved.append))
    policies = result['iteration_coefficients'] + [result['policy_coefficients']]
    for b, step in enumerate([1.0, 0.25, 0.0, 0.5]):
        for name, coefficients in updates[b][2].items():
            np.testing.assert_allclose(policies[b + 1][name], policies[b][name]
                                       + step * (coefficients - policies[b][name]), rtol=1e-5, atol=1e-6)
    assert [row['step'] for row in result['log']] == [1.0, 0.25, 0.0, 0.5]
    assert [(state['iteration'], state['finished']) for state in saved] == [
        (1, False), (2, False), (3, False), (4, True)]
    for b, state in enumerate(saved):
        assert same_coefficients(state['policy_coefficients'], policies[b + 1])


def test_line_7_takes_the_new_scenarios_that_the_next_iteration_continues_on(env, monkeypatch):
    steps, sampling = record_calls(monkeypatch, 'calibrated_step'), record_calls(monkeypatch, 'sampled_states')
    evaluations, drawn, scenarios = record_calls(monkeypatch, 'policy_evaluation'), [], AtomicValueAgent.scenarios
    monkeypatch.setattr(AtomicValueAgent, 'scenarios', lambda *arguments: (
        drawn.append((arguments[2], scenarios(*arguments))) or drawn[-1][1]))
    new_agent(env).train(**settings(env))
    assert [iteration for iteration, _ in drawn] == [1, 2, 3, 4]
    for b in range(3):
        assert sampling[b][0][0] is evaluations[b][0][0] is drawn[b][1]
        assert steps[b][0][0] is drawn[b + 1][1]


def test_a_continued_training_equals_an_uninterrupted_one(env):
    saved = []
    uninterrupted = new_agent(env).train(**settings(env, max_iterations=4, checkpoint=saved.append))
    assert set(uninterrupted) == STATE_KEYS and len(saved) == 4
    resumed = new_agent(env).train(**settings(env, max_iterations=4, state=copy.deepcopy(saved[1])))
    for name in ('policy_coefficients', 'value_coefficients'):
        assert same_coefficients(resumed[name], uninterrupted[name])
    assert without_times(resumed['log']) == without_times(uninterrupted['log'])
    assert len(resumed['iteration_coefficients']) == 4


def test_training_lowers_the_policy_cost(env):
    result = new_agent(env).train(**settings(
        env, sample_path_number=64, sample_path_proposal=proposal(env.discount_factor), sampling_interval=4,
        max_iterations=3, policy_epochs=10, value_learning_rate=3e-3, batch_size=64))
    agent, sampler = new_agent(env), initial_state_sampler(env)
    scenarios, costs = agent.scenarios(proposal(env.discount_factor), 9, sampler(9, 256)), []
    for coefficients in (*result['iteration_coefficients'], result['policy_coefficients']):
        load_network_coefficients(agent.policy_network, coefficients)
        costs.append(agent.path_costs(agent.policy_network, scenarios).mean())
    assert costs[1] < 0.95 * costs[0] and costs[2] < costs[1] and costs[3] < 0.8 * costs[0]


def test_line_5_makes_one_pass_and_each_fit_takes_its_own_learning_rate(env, monkeypatch):
    calls = []
    monkeypatch.setattr(
        CoupledRolloutSolver, '_minimize', lambda self, loss, network, size, epochs, batch_size, learning_rate:
        calls.append((network is self.value_network, epochs, batch_size, learning_rate)))
    new_agent(env).train(**settings(env, max_iterations=1, value_learning_rate=0.1, policy_learning_rate=0.2))
    assert calls == [(True, 1, 32, 0.1), (False, 2, 32, 0.2)]


def test_a_truncated_sample_path_is_an_error(env):
    with pytest.raises(ValueError, match="truncat"):
        new_agent(env).train(**settings(env, sample_path_proposal=build_proposal({"type": "fixed", "max_length": 5})))


@pytest.mark.parametrize('changes, message', [
    ({'sampling_interval': 0}, 'sampling_interval'), ({'sampling_interval': 10 ** 9}, 'No atomic state'),
    ({'step_rule': 'best'}, 'step_rule')])
def test_wrong_settings_are_errors(env, changes, message):
    with pytest.raises(ValueError, match=message):
        new_agent(env).train(**settings(env, **changes))
