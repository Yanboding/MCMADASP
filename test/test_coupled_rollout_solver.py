"""CoupledRolloutSolver on the toy64 instance with small networks."""
import copy
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

torch = pytest.importorskip("torch")

from decision_maker.atomic_value_agent import AtomicValueAgent
from decision_maker.greedy_simulation import GREEDY, finished_periods, simulated_branches
from experiments import get_config_by_type
from importance_sampling import build_proposal
from metaheuristic_algorithm import coupled_rollout_solver
from metaheuristic_algorithm.coupled_rollout_solver import CoupledRolloutSolver
from metaheuristic_algorithm.ppo_solver import network_coefficients
from test.test_atomic_value_agent import (NETWORK_SPEC, enumerated_action_values, feasible_costs_to_go,
                                          greedy_costs_to_go, make_agent, periods_of_solve, states_of_period)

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
            'initial_state_sampler': initial_state_sampler(env), 'sampling_interval': 3, 'branch_interval': 2,
            'heldout_path_number': 16, 'max_iterations': 3, 'steps': [1], 'policy_epochs': 2, 'batch_size': 32,
            'update_threads': 1, **changes}


def new_agent(env, seed=0):
    return AtomicValueAgent(env, env.discount_factor, NETWORK_SPEC, seed=seed)


def sampled_states(agent, fitted):
    """A solver with the networks of the two agents, scenarios, and the states and periods that it samples on them."""
    solver = CoupledRolloutSolver(agent)
    solver.fitted_network, solver.rng = fitted.policy_network, np.random.default_rng(0)
    scenarios = agent.scenarios(proposal(), 1, initial_state_sampler(agent.env)(1, 6))
    return solver, scenarios, *solver.sampled_states(scenarios, 2)


def same_coefficients(first, second):
    return first.keys() == second.keys() and all(np.array_equal(first[name], second[name]) for name in first)


def without_times(log):
    return [{key: value for key, value in row.items() if key != 'seconds'} for row in log]


def test_line_3_samples_the_atomic_states_that_the_fitted_policy_visits(env):
    agent, fitted = make_agent(env), make_agent(env, seed=3)
    _, (rows, borders, arrivals, _), states, t = sampled_states(agent, fitted)
    visited, periods = [], []
    for state, begin, end in zip(fitted.tensors(rows), borders, borders[1:]):
        for period in range(begin, end):
            visited += states_of_period(fitted, state)
            periods += [period] * (len(visited) - len(periods))
            state = periods_of_solve(fitted, state, arrivals[period:period + 1])[1][0]
    visited = torch.stack(visited)[np.random.default_rng(0).integers(2)::2]
    periods = np.array(periods)[np.random.default_rng(0).integers(2)::2]
    has_booking = agent._feasible(visited).sum(dim=1).numpy() > 1
    np.testing.assert_array_equal(agent.tensors(states).numpy(), visited[has_booking].numpy())
    np.testing.assert_array_equal(t, periods[has_booking])


def test_line_4_follows_three_branches_from_a_part_of_the_sampled_states(env, monkeypatch):
    agent, calls = make_agent(env), []
    monkeypatch.setattr(coupled_rollout_solver, 'simulated_branches',
                        lambda *arguments: calls.append(arguments) or simulated_branches(*arguments))
    solver, scenarios, states, t = sampled_states(agent, make_agent(env, seed=3))
    first_states, costs, weights, groups = solver.policy_evaluation(scenarios, states, t, 3, 4)
    (followed, begin, actions, borders, arrivals, likelihood_ratios, network, _), = calls
    np.testing.assert_array_equal(followed, states[::3])
    np.testing.assert_array_equal(begin, t[::3])
    assert borders is scenarios[1] and arrivals is scenarios[2] and likelihood_ratios is scenarios[3]
    np.testing.assert_array_equal(network.outputs, agent.compiled(agent.policy_network).outputs)

    assert np.all(actions[:, 0] == GREEDY) and np.all(actions[:, 1] == agent.end_of_period_action)
    assert agent.feasible_bookings(followed)[np.arange(len(actions)), actions[:, 2]].all()
    assert len(set(actions[:, 2])) > 1

    totals, number, all_first_states, all_costs = simulated_branches(*calls[0])
    np.testing.assert_array_equal(first_states, all_first_states)
    np.testing.assert_array_equal(costs, all_costs)
    squares = totals.var(axis=1)
    np.testing.assert_allclose(weights, (1 / (squares + np.median(squares)))[number])
    paths = [np.flatnonzero(borders <= period)[-1] for period in begin]
    np.testing.assert_array_equal(groups, np.array(paths)[number] % 4)
    assert set(groups) == {0, 1, 2, 3}


@pytest.mark.parametrize('iteration, complete_costs, epochs',
                         [(1, False, 4), (1, True, 1), (2, False, 3), (2, True, 3)])
def test_every_batch_of_line_5_and_line_6_take_new_arrival_vectors(env, monkeypatch, iteration, complete_costs, epochs):
    agent = make_agent(env)
    solver, scenarios, states, t = sampled_states(agent, agent)
    solver.iteration = iteration
    first_states, costs, weights, groups = solver.policy_evaluation(scenarios, states, t, 1)
    vectors = []

    def record(name, position):
        function = getattr(coupled_rollout_solver, name)

        def recorded(*arguments):
            vectors.append(arguments[position].tobytes())
            return function(*arguments)

        monkeypatch.setattr(coupled_rollout_solver, name, recorded)

    record('next_units', 1)
    record('costs_to_go', 2)
    solver.fit_value_function(first_states, costs, weights, groups, 2, 32, 1e-3, complete_costs)
    # Two epochs, and the output coefficients after them. In the first iteration, the output coefficients before them
    # too, or the two epochs without equation (2).
    batches = epochs * int(np.ceil(len(first_states) / 32))
    assert len(vectors) == batches > 4
    solver.policy_update(states, states[:0], 2, 32, 1e-3)
    assert len(vectors) == len(set(vectors)) == batches + 1


@pytest.mark.parametrize('iteration', [1, 2])
def test_line_5_fits_the_differences_between_the_branches_to_those_of_equation_2(env, iteration):
    agent = make_agent(env)
    solver, scenarios, states, t = sampled_states(agent, agent)
    solver.iteration = iteration
    first_states, costs, weights, groups = solver.policy_evaluation(scenarios, states, t, 1)
    arrival_vectors = env.arrival_generator.rvs(1000, np.random.default_rng(1)).astype(np.float32)

    def squares():
        with torch.no_grad():
            values = solver.value_network(agent.tensors(first_states))[..., 0].numpy()
        targets = greedy_costs_to_go(agent, agent.value_network, first_states, arrival_vectors)
        return np.mean(weights * np.var(values - targets, axis=1))

    before, policy = squares(), network_coefficients(solver.fitted_network)
    solver.fit_value_function(first_states, costs, weights, groups, 5, 32, 3e-3, False)
    assert squares() < 0.1 * before
    assert same_coefficients(network_coefficients(solver.fitted_network), policy)


def test_the_gradient_steps_of_the_first_iteration_fit_the_costs_until_the_branches_meet(env, monkeypatch):
    agent = make_agent(env)
    solver, scenarios, states, t = sampled_states(agent, agent)
    solver.iteration = 1
    first_states, costs, weights, groups = solver.policy_evaluation(scenarios, states, t, 1)
    monkeypatch.setattr(solver, 'solve_output_coefficients', lambda *arguments: None)

    def squares():
        with torch.no_grad():
            values = solver.value_network(agent.tensors(first_states))[..., 0].numpy()
        return np.mean(weights * np.var(values - costs, axis=1))

    before = squares()
    solver.fit_value_function(first_states, costs, weights, groups, 5, 32, 3e-3, True)
    assert squares() < 0.5 * before


def test_the_output_coefficients_of_line_5_solve_equation_3(env, monkeypatch):
    agent = make_agent(env)
    solver, scenarios, states, t = sampled_states(agent, agent)
    first_states, costs, weights, groups = solver.policy_evaluation(scenarios, states, t, 1)
    # With the same arrival vectors in every batch, the solution has no sampling error.
    arrival_vectors = agent.arrival_vectors(np.random.default_rng(1))
    monkeypatch.setattr(agent, 'arrival_vectors', lambda rng: arrival_vectors)
    solver.fit_value_function(first_states, costs, weights, groups, 1, 32, 3e-3, False)
    network, inputs = solver.value_network, agent.tensors(first_states)
    with torch.no_grad():
        units = network.units(inputs).numpy()
        errors = network(inputs)[..., 0].numpy() - greedy_costs_to_go(agent, network, first_states, arrival_vectors)
    terms = weights[:, None, None] * (errors - errors.mean(axis=1, keepdims=True))[..., None] * units
    assert np.all(np.abs(terms.sum(axis=(0, 1))) <= 1e-3 * np.abs(terms).sum(axis=(0, 1)))


def test_line_5_solves_equation_3_again_without_every_group_of_sample_paths(env, monkeypatch):
    agent = make_agent(env)
    solver, scenarios, states, t = sampled_states(agent, agent)
    first_states, _, weights, groups = solver.policy_evaluation(scenarios, states, t, 1, 3)
    arrival_vectors = agent.arrival_vectors(np.random.default_rng(1))
    monkeypatch.setattr(agent, 'arrival_vectors', lambda rng: arrival_vectors)
    data = (first_states, *finished_periods(first_states, agent.compiled(agent.policy_network), agent.problem),
            torch.from_numpy(weights))
    outputs = solver.solve_output_coefficients(*data, groups, 32)
    assert outputs.shape == (4, 16) and outputs.dtype == np.float32
    np.testing.assert_allclose(outputs[:1], agent.compiled(solver.value_network).outputs, rtol=1e-6)
    for left_out, found in zip((None, 0, 1, 2), outputs):
        kept = groups != left_out
        expected = solver.solve_output_coefficients(*(rows[kept] for rows in data), 0 * groups[kept], 32)
        np.testing.assert_allclose(found, expected[0], atol=1e-3 * np.abs(found).max())
    assert np.abs(outputs[1:] - outputs[0]).max() > 0.01 * np.abs(outputs[0]).max()


def test_the_selection_loss_bounds_what_the_selected_atomic_action_costs_more_than_the_best_one():
    Q, G = torch.randn(2, 200, 9, generator=torch.Generator().manual_seed(0))
    feasible = torch.rand(200, 9, generator=torch.Generator().manual_seed(1)) < 0.5
    feasible[:, 0] = True
    best = G.masked_fill(~feasible, torch.inf).argmin(dim=1, keepdim=True)
    losses = coupled_rollout_solver.selection_loss(Q, G, best, feasible)
    for loss, q, g, mask in zip(losses, Q, G, feasible):
        q, g = q[mask], g[mask]
        assert loss.item() == pytest.approx(((g - 2 * q).max() + 2 * q[g.argmin()] - g.min()).item(), abs=1e-5)
        assert loss >= g[q.argmin()] - g.min() - 1e-5
    assert torch.equal(coupled_rollout_solver.selection_loss(G, G, best, feasible), torch.zeros(200))


def test_line_6_lowers_equation_2_of_the_selected_atomic_actions(env):
    agent, fitted = make_agent(env), make_agent(env)
    solver, _, states, _ = sampled_states(agent, fitted)
    arrival_vectors = agent.arrival_vectors(copy.deepcopy(solver.rng))

    def additional_costs():
        total = 0.0
        for row in states[:20]:
            values = enumerated_action_values(fitted, agent.tensors(row[None])[0])
            costs = feasible_costs_to_go(agent, agent.value_network, row[None], arrival_vectors)[0, list(values)]
            total += costs[np.argmin(list(values.values()))] - costs.min()
        return total

    before, value = additional_costs(), network_coefficients(agent.value_network)
    solver.policy_update(states, states[:0], 60, 32, 3e-3)
    assert additional_costs() < 0.2 * before
    assert same_coefficients(network_coefficients(agent.value_network), value)


def test_line_6_can_keep_the_atomic_action_of_psi_b_if_no_other_one_has_a_lower_equation_2(env, monkeypatch):
    agent = make_agent(env)
    solver, _, states, _ = sampled_states(agent, make_agent(env))
    monkeypatch.setattr(coupled_rollout_solver, 'costs_to_go',
                        lambda states, feasible, *arguments: np.ones(feasible.shape, np.float32))
    for keep_present_action in (True, False):
        solver.fitted_network.load_state_dict(solver.policy_network.state_dict())
        solver.policy_update(states, states[:0], 2, 32, 3e-3, keep_present_action)
        assert same_coefficients(network_coefficients(solver.fitted_network),
                                 network_coefficients(solver.policy_network)) == keep_present_action


def test_line_6_can_take_another_atomic_action_only_if_its_equation_2_is_surely_lower(env):
    agent = make_agent(env)
    solver, _, states, _ = sampled_states(agent, make_agent(env))
    feasible = agent._feasible(agent.tensors(states))
    network, rng, changed = agent.compiled(agent.value_network), np.random.default_rng(0), []

    def selected(policy_network):
        values = agent.action_values(policy_network, states, feasible).detach()
        return values.masked_fill(~feasible, torch.inf).argmin(dim=1)

    for noise in (0, 0.1, 10):
        outputs = np.repeat(network.outputs, 5, axis=0)
        outputs[1:] *= 1 + noise * rng.normal(size=(4, 16)).astype(np.float32)
        solver.fitted_network.load_state_dict(solver.policy_network.state_dict())
        solver.policy_update(states, states[:0], 30, 32, 3e-3, True, outputs)
        changed.append((selected(solver.fitted_network) != selected(solver.policy_network)).sum().item())
    assert changed[0] > changed[1] > 5 * changed[2]


def test_the_uncovered_states_are_from_periods_that_start_outside_the_range_of_the_sampled_states(env):
    agent = make_agent(env)
    solver, scenarios, states, _ = sampled_states(agent, agent)
    states = np.repeat(states[:3], 1000, axis=0)
    expected = []
    initial_states, borders, arrivals, _ = scenarios
    for state, begin, end in zip(agent.tensors(initial_states), borders, borders[1:]):
        _, next_states = periods_of_solve(agent, state, arrivals[begin:end])
        for first_state in (state, *next_states[:-1]):
            if (agent.rows(first_state[None])[0] > states.max(axis=0)).any():
                visited = agent.rows(torch.stack(states_of_period(agent, first_state)))
                expected += list(visited[agent.feasible_bookings(visited).any(axis=1)])
    assert 0 < len(expected)
    np.testing.assert_array_equal(solver.uncovered_states(scenarios, states), expected)
    # There are never more of them than sampled states.
    part = solver.uncovered_states(scenarios, states[::1000])
    assert 0 < len(part) <= 3 < len(expected)
    assert all((np.array(expected) == state).all(axis=1).any() for state in part)


def test_line_6_keeps_the_old_values_in_the_uncovered_states(env):
    def change(kept):
        agent, fitted = make_agent(env), make_agent(env)
        solver, _, states, _ = sampled_states(agent, fitted)
        covered, uncovered = np.array_split(states[np.argsort(states.sum(axis=1))], 2)
        solver.policy_update(covered, uncovered[:len(uncovered) * kept], 60, 32, 3e-3)
        total = 0.0
        for row in uncovered[-20:]:
            new, old = (list(enumerated_action_values(policy, agent.tensors(row[None])[0]).values())
                        for policy in (fitted, agent))
            total += np.var(np.array(new) - old) / np.var(old)
        return total

    assert change(True) < 0.2 * change(False)


def replace_path_costs(monkeypatch, means):
    """The policy costs on the held-out paths have the given means, one for every call."""
    means = iter(means)
    monkeypatch.setattr(AtomicValueAgent, 'path_costs', lambda self, *arguments: next(means) + np.arange(16.0))


def record_calls(monkeypatch, name):
    """The coefficients of the fitted network before and after every call of the method, and what it returns."""
    method, calls = getattr(CoupledRolloutSolver, name), []

    def recorded(self, *arguments):
        before = network_coefficients(self.fitted_network)
        result = method(self, *arguments)
        calls.append((before, network_coefficients(self.fitted_network), result))
        return result

    monkeypatch.setattr(CoupledRolloutSolver, name, recorded)
    return calls


def test_the_first_sampled_states_standardize_the_fitted_networks(env, monkeypatch):
    replace_path_costs(monkeypatch, [100, 90, 80, 70])
    calls = record_calls(monkeypatch, 'sampled_states')
    agent = new_agent(env)
    result = agent.train(**settings(env))
    assert same_coefficients(calls[0][0], result['iteration_coefficients'][0])
    states = agent.tensors(calls[0][2][0])
    for coefficients in (*result['iteration_coefficients'][1:], result['policy_coefficients'],
                         result['value_coefficients']):
        np.testing.assert_allclose(coefficients['mean'], states.mean(dim=0), rtol=1e-5)
        np.testing.assert_allclose(coefficients['scale'], states.std(dim=0).clamp(min=1.0), rtol=1e-5)


def test_only_a_lower_policy_cost_on_the_heldout_paths_updates_the_policy(env, monkeypatch):
    replace_path_costs(monkeypatch, [100, 90, 95, 94, 80])
    sampling, updates, saved = (record_calls(monkeypatch, 'sampled_states'), record_calls(monkeypatch, 'policy_update'),
                                [])
    result = new_agent(env).train(**settings(env, max_iterations=4, checkpoint=saved.append))
    log, policies = result['log'], result['iteration_coefficients'] + [result['policy_coefficients']]
    assert [row['accepted'] for row in log] == [1, 0, 0, 1]
    assert [row['heldout_cost'] for row in log] == [97.5, 97.5, 97.5, 87.5]
    assert same_coefficients(policies[1], policies[2]) and same_coefficients(policies[1], policies[3])
    assert same_coefficients(policies[1], updates[0][1]) and same_coefficients(policies[4], updates[3][1])
    # After a rejected iteration, the next one samples states of its fitted policy too, and fits again from psi_b.
    assert all(same_coefficients(sampling[b][0], updates[b - 1][1]) for b in (1, 2, 3))
    assert all(same_coefficients(updates[b][0], policies[b]) for b in (1, 2, 3))
    states = np.array([len(call[2][0]) for call in sampling])
    assert [row['sampled_states'] for row in log] == [states[0], states[1], states[1:3].sum(), states[1:].sum()]
    assert [(state['iteration'], state['finished']) for state in saved] == [(1, False), (4, False), (4, True)]


def test_line_3_can_always_follow_the_policy_of_psi_b(env, monkeypatch):
    # Only the first iteration updates the policy.
    replace_path_costs(monkeypatch, [100, 90, 95, 95])
    sampling = record_calls(monkeypatch, 'sampled_states')
    result = new_agent(env).train(**settings(env, max_iterations=3, follow_rejected_policy=False))
    assert [row['accepted'] for row in result['log']] == [1, 0, 0]
    for (followed, _, _), policy in zip(sampling, result['iteration_coefficients'], strict=True):
        assert same_coefficients(followed, policy)


def test_the_policy_takes_the_step_with_the_lowest_upper_confidence_bound(env, monkeypatch):
    # The full step lowers the policy cost most on average, but the half step more surely.
    spread = np.tile([-1, 1], 8)
    replace_path_costs(monkeypatch, [100, 80 + 60 * spread, 90 + 4 * spread, 95, 99, 101, 102])
    sampling, updates = record_calls(monkeypatch, 'sampled_states'), record_calls(monkeypatch, 'policy_update')
    result = new_agent(env).train(**settings(env, max_iterations=2, steps=[1, 0.5, 0.25]))
    log, policy, fitted = result['log'], result['iteration_coefficients'][0], updates[0][1]
    assert [(row['accepted'], row['step'], row['heldout_change']) for row in log] == [(1, 0.5, -10), (0, 1, 9)]
    for name, coefficients in result['policy_coefficients'].items():
        np.testing.assert_allclose(coefficients, (policy[name] + fitted[name]) / 2, rtol=1e-5)
    assert same_coefficients(sampling[1][0], result['policy_coefficients'])


def test_line_7_halves_the_step_as_long_as_the_upper_confidence_bound_falls(env, monkeypatch):
    # In the first iteration, the full step lowers the policy cost most on average, but the half step more surely.
    # In the second one, the full step makes some paths so expensive that its bound is lower than that of the half step
    # in standard errors, but both costs are surely higher. In the third one, small steps no longer change the policy.
    spread = np.tile([-1, 1], 8)
    half = 90 + 4 * spread
    quarter = half - 3
    replace_path_costs(monkeypatch, [100, 80 + 60 * spread, half, 95, half + 50 + 60 * spread, half + 9 + spread,
                                     quarter, half - 1, 98, 94, quarter, quarter])
    sampling, updates = record_calls(monkeypatch, 'sampled_states'), record_calls(monkeypatch, 'policy_update')
    result = new_agent(env).train(**settings(env, steps=None))
    assert [(row['accepted'], row['step'], row['heldout_change']) for row in result['log']] == [
        (1, 0.5, -10), (1, 0.25, -3), (0, 0.25, 0)]
    first, second, third = result['iteration_coefficients']
    for policy, (_, fitted, _), step, updated in ((first, updates[0], 0.5, second), (second, updates[1], 0.25, third)):
        for name, coefficients in updated.items():
            np.testing.assert_allclose(coefficients, policy[name] + step * (fitted[name] - policy[name]), rtol=1e-5)
    assert same_coefficients(sampling[1][0], second) and same_coefficients(sampling[2][0], third)


@pytest.mark.parametrize('changes, accepted', [([-2.3, 0], 1), ([-2.2, 0], 0), ([0, -2.6, 0], 1), ([0, -2.4, 0], 0)])
def test_the_error_probabilities_of_all_steps_add_up_to_2_5_percent(env, monkeypatch, changes, accepted):
    # In standard errors, 1.25% for the step 1 needs a mean change below -2.24, and 0.625% for 1/2 one below -2.50.
    spread = np.tile([-1, 1], 8) / np.std(np.tile([-1, 1], 8), ddof=1)
    replace_path_costs(monkeypatch, [100, *(100 + change / 4 + spread for change in changes)])
    row, = new_agent(env).train(**settings(env, max_iterations=1, steps=None))['log']
    assert row['accepted'] == accepted


@pytest.mark.parametrize('steps, accepted', [([1], 1), ([1, 0.5, 0.25], 0)])
def test_the_confidence_level_holds_for_all_steps_together(env, monkeypatch, steps, accepted):
    # The mean change is -2.2 standard errors: 1.96 are enough for one step, three steps need 2.39.
    spread = np.tile([-1, 1], 8) / np.std(np.tile([-1, 1], 8), ddof=1)
    replace_path_costs(monkeypatch, [100, 100 - 2.2 / 4 + spread, 100, 100])
    row, = new_agent(env).train(**settings(env, max_iterations=1, steps=steps))['log']
    assert row['accepted'] == accepted


def test_halving_stops_early_if_no_step_can_lower_the_policy_cost(env, monkeypatch):
    # The upper confidence bound falls towards zero with the step, but not in units of its standard error.
    spread = np.tile([-1, 1], 8)
    replace_path_costs(monkeypatch, [100] + [100 + step * (0.5 + spread) for step in (1, 0.5)])
    row, = new_agent(env).train(**settings(env, max_iterations=1, steps=None))['log']
    assert (row['accepted'], row['step']) == (0, 1)


@pytest.mark.parametrize('kept_data', ['none', 'share', 'half', 'all'])
def test_the_data_that_stay(env, monkeypatch, kept_data):
    # The first iteration updates the policy with the step 1/2, the second one does not, the third one with the step 1.
    spread = np.tile([-1, 1], 8)
    lower = 90 + 4 * spread
    higher = lower + 0.5 + spread
    replace_path_costs(monkeypatch, [100, 80 + 60 * spread, lower, 95, higher, higher, 80 + spread, 85, 70, 75])
    sampling = record_calls(monkeypatch, 'sampled_states')
    log = new_agent(env).train(**settings(env, max_iterations=4, steps=None, kept_data=kept_data))['log']
    assert [(row['accepted'], row['step']) for row in log] == [(1, 0.5), (0, 1), (1, 1), (1, 1)]
    new, found = [len(states) for _, _, (states, _) in sampling], [row['sampled_states'] for row in log]
    if kept_data == 'share':
        kept = found[1] - new[1]
        assert 0.3 * new[0] < kept < 0.7 * new[0]
        assert found == [new[0], kept + new[1], kept + new[1] + new[2], new[3]]
    else:
        sets = {'none': [[0], [1], [1, 2], [3]], 'half': [[0], [1], [1, 2], [2, 3]],
                'all': [[0], [0, 1], [0, 1, 2], [0, 1, 2, 3]]}[kept_data]
        assert found == [sum(new[n] for n in numbers) for numbers in sets]


def test_the_kept_data_need_no_more_gradient_steps(env, monkeypatch):
    gradient_steps, step = [], torch.optim.Adam.step
    monkeypatch.setattr(torch.optim.Adam, 'step', lambda self, *arguments: gradient_steps.append(1) or
                        step(self, *arguments))
    numbers = []
    for changes in ({}, {'more_gradient_steps': False}):
        replace_path_costs(monkeypatch, [100, 90, 80, 70])
        gradient_steps.clear()
        new_agent(env).train(**settings(env, kept_data='all', **changes))
        numbers.append(len(gradient_steps))
    more, same = numbers
    assert 0.4 * more < same < 0.6 * more


@pytest.mark.parametrize('path_groups, kept_data', [(1, 'none'), (4, 'none'), (4, 'half')])
def test_training_can_leave_out_every_group_of_sample_paths_in_turn(env, monkeypatch, path_groups, kept_data):
    fits, given = record_calls(monkeypatch, 'fit_value_function'), []
    update = CoupledRolloutSolver.policy_update
    monkeypatch.setattr(CoupledRolloutSolver, 'policy_update',
                        lambda self, *arguments: given.append(arguments[-1]) or update(self, *arguments))
    new_agent(env).train(**settings(env, path_groups=path_groups, kept_data=kept_data))
    assert len(given) == 3
    for (*_, outputs), used in zip(fits, given):
        assert outputs.shape == (path_groups + (path_groups > 1), 16)
        assert used is (outputs if path_groups > 1 else None)


def test_training_stops_after_the_given_number_of_iterations_without_an_update(env, monkeypatch):
    replace_path_costs(monkeypatch, [100, 90] + [100] * 9)
    saved = []
    result = new_agent(env).train(**settings(env, max_iterations=9, max_iterations_without_update=3,
                                             checkpoint=saved.append))
    assert result['finished'] and result['iteration'] == 4
    assert [state['iteration'] for state in saved] == [1, 4]


def test_a_continued_training_equals_an_uninterrupted_one(env, monkeypatch):
    replace_path_costs(monkeypatch, [100, 90, 95, 94, 80, 85])
    saved = []
    uninterrupted = new_agent(env).train(**settings(env, max_iterations=5, checkpoint=saved.append))
    assert set(uninterrupted) == STATE_KEYS and saved[0]['iteration'] == 1
    replace_path_costs(monkeypatch, [90, 95, 94, 80, 85])
    resumed = new_agent(env).train(**settings(env, max_iterations=5, state=copy.deepcopy(saved[0])))
    for name in ('policy_coefficients', 'value_coefficients'):
        assert same_coefficients(resumed[name], uninterrupted[name])
    assert without_times(resumed['log']) == without_times(uninterrupted['log'])
    assert len(resumed['iteration_coefficients']) == 5


def test_training_lowers_the_policy_cost(env):
    result = new_agent(env).train(**settings(
        env, sample_path_number=64, sample_path_proposal=proposal(env.discount_factor), heldout_path_number=256,
        sampling_interval=4, max_iterations=2, policy_epochs=10, value_epochs=2, value_learning_rate=3e-3,
        batch_size=64))
    first, second = result['log']
    assert first['accepted'] and second['accepted']
    assert second['heldout_cost'] < 0.8 * (first['heldout_cost'] - first['heldout_change'])


def test_each_fit_takes_its_own_epochs_and_learning_rate(env, monkeypatch):
    calls = []
    monkeypatch.setattr(
        CoupledRolloutSolver, '_minimize', lambda self, loss, network, size, epochs, batch_size, learning_rate:
        calls.append((network is self.value_network, epochs, batch_size, learning_rate)))
    new_agent(env).train(**settings(env, max_iterations=1, value_epochs=3, value_learning_rate=0.1,
                                    policy_learning_rate=0.2))
    assert calls == [(True, 3, 32, 0.1), (False, 2, 32, 0.2)]


@pytest.mark.parametrize('hold_uncovered_states', [True, False])
def test_line_6_takes_uncovered_states_after_the_first_iteration(env, monkeypatch, hold_uncovered_states):
    replace_path_costs(monkeypatch, [100, 90, 80, 70])
    found, updates = record_calls(monkeypatch, 'uncovered_states'), record_calls(monkeypatch, 'policy_update')
    minimized = []
    minimize = CoupledRolloutSolver._minimize
    monkeypatch.setattr(CoupledRolloutSolver, '_minimize', lambda self, loss, network, size, *arguments: (
        minimized.append(size), minimize(self, loss, network, size, *arguments)))
    log = new_agent(env).train(**settings(env, hold_uncovered_states=hold_uncovered_states))['log']
    assert len(updates) == 3 and len(found) == 2 * hold_uncovered_states
    uncovered = [0] + ([len(states) for _, _, states in found] or [0, 0])
    assert minimized[1::2] == [row['sampled_states'] + number for row, number in zip(log, uncovered)]


def test_the_heldout_and_the_other_paths_are_drawn_once_and_are_none_of_the_training(env, monkeypatch):
    sampler, blocks, numbers = initial_state_sampler(env), [], []

    def recording(iteration, size):
        blocks.append((iteration * size, (iteration + 1) * size))
        return sampler(iteration, size)

    scenarios = AtomicValueAgent.scenarios
    monkeypatch.setattr(AtomicValueAgent, 'scenarios', lambda self, proposal, number, initial_states: (
        numbers.append(number), scenarios(self, proposal, number, initial_states))[1])
    new_agent(env).train(**settings(env, initial_state_sampler=recording, heldout_path_number=20))
    others = [block for block in blocks if block[1] - block[0] == 20]
    training = [block for block in blocks if block[1] - block[0] == 8]
    assert len(others) == len(set(others)) == 2 and len(set(training)) == 3
    assert min(others)[0] >= max(end for _, end in training)
    assert len(numbers) == len(set(numbers)) == 5


def test_a_truncated_sample_path_is_an_error(env):
    with pytest.raises(ValueError, match="truncat"):
        new_agent(env).train(**settings(env, sample_path_proposal=build_proposal({"type": "fixed", "max_length": 5})))


@pytest.mark.parametrize('changes, message', [
    ({'sampling_interval': 0}, 'sampling_interval'), ({'branch_interval': 0}, 'branch_interval'),
    ({'heldout_path_number': 1}, 'heldout_path_number'), ({'sampling_interval': 10 ** 9}, 'No atomic state')])
def test_wrong_settings_are_errors(env, changes, message):
    with pytest.raises(ValueError, match=message):
        new_agent(env).train(**settings(env, **changes))
