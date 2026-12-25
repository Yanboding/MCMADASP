"""CoupledRolloutSolver on the toy64 instance with small networks."""
import copy
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

torch = pytest.importorskip("torch")

from decision_maker.atomic_value_agent import AtomicValueAgent
from decision_maker.greedy_simulation import compared_actions, simulated_branches, simulated_paths, simulated_periods
from experiments import get_config_by_type
from importance_sampling import build_proposal
from metaheuristic_algorithm import coupled_rollout_solver
from metaheuristic_algorithm.coupled_rollout_solver import CoupledRolloutSolver, rest_of_scenarios
from metaheuristic_algorithm.ppo_solver import load_network_coefficients, network_coefficients
from test.test_atomic_value_agent import (NETWORK_SPEC, enumerated_action_values, feasible_costs_to_go, make_agent,
                                          mean_after_arrivals, periods_of_solve, state_constant, states_of_period)

STATE_KEYS = {'policy_coefficients', 'value_coefficients', 'iteration_coefficients', 'new_coefficients', 'iteration',
              'finished', 'log', 'kept', 'added'}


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
            'initial_state_sampler': initial_state_sampler(env), 'sampling_interval': 2, 'branch_interval': 2,
            'compared_number': 3, 'max_iterations': 4, 'least_decrease': -1e12, 'value_epochs': 2, 'policy_epochs': 2,
            'batch_size': 32, 'update_threads': 1, **changes}


def new_agent(env, seed=0):
    return AtomicValueAgent(env, env.discount_factor, NETWORK_SPEC, seed=seed)


def second_iteration(env, **changes):
    """A solver in its second iteration, whose best policy is the greedy policy of the agent, and scenarios."""
    agent = make_agent(env, **changes)
    solver = CoupledRolloutSolver(agent)
    solver.iteration, solver.rng = 2, np.random.default_rng(1)
    solver.policy, solver.best = agent.compiled_policy(False), (network_coefficients(agent.policy_network), None)
    return solver, agent.scenarios(proposal(), 1, initial_state_sampler(env)(1, 6))


def same_coefficients(first, second):
    return first.keys() == second.keys() and all(np.array_equal(first[name], second[name]) for name in first)


def without_times(log):
    return [{key: value for key, value in row.items() if key != 'seconds'} for row in log]


def test_line_4_samples_the_atomic_states_that_the_greedy_policy_visits(env):
    solver, (rows, borders, arrivals, _) = second_iteration(env)
    agent = solver.agent
    states, begin = solver.sample_states(simulated_paths(rows, borders, arrivals, *solver.policy, agent.problem), 2)
    visited, periods = [], []
    for state, first, last in zip(agent.tensors(rows), borders, borders[1:]):
        _, later_states = periods_of_solve(agent, state, arrivals[first:last])
        for period, state in enumerate(torch.cat([state[None], later_states[:-1]]), first):
            visited += states_of_period(agent, state)
            periods += [period] * (len(visited) - len(periods))
    offset = np.random.default_rng(1).integers(2)
    visited, periods = torch.stack(visited)[offset::2], np.array(periods)[offset::2]
    has_booking = agent._feasible(visited).sum(dim=1).numpy() > 1
    np.testing.assert_array_equal(agent.tensors(states).numpy(), visited[has_booking].numpy())
    np.testing.assert_array_equal(begin, periods[has_booking])


def longest_twice(scenarios):
    initial_states, borders, *periods = scenarios
    lengths = np.diff(borders)
    longest = lengths.argmax()
    return (initial_states[[longest, longest]], np.arange(3) * lengths[longest],
            *(np.concatenate([rows[borders[longest]:borders[longest + 1]]] * 2) for rows in periods))


@pytest.mark.parametrize('better, clear', [(True, True), (False, True), (False, False)])
def test_line_3_goes_back_only_if_the_interval_lies_above_0(env, better, clear):
    """The new policy uses V_theta. It is better than the greedy policy, and worse than the policy with V_theta = 0. The
    difference comes from the longest scenario, so 24 scenarios do not show it, but this one two times does."""
    solver, _ = second_iteration(env, with_value=True)
    agent, coefficients = solver.agent, solver.coefficients()
    scenarios = agent.scenarios(proposal(), 1, initial_state_sampler(env)(1, 24))
    if clear:
        scenarios = longest_twice(scenarios)
    if not better:
        with torch.no_grad():
            agent.value_network[2].weight *= 0
        solver.policy = agent.compiled_policy(True)
        solver.load_coefficients(coefficients)
    old_policy, new_coefficients = solver.policy, solver.coefficients()
    new_paths, measured, predicted = solver.compare_policies(scenarios)
    new_policy = agent.compiled_policy(True)
    borders, likelihood_ratios = scenarios[1], scenarios[3]

    def errors(states, policy):
        """What a period from every state costs, plus the mean of V_theta after it, minus V_theta at the state."""
        last_states, costs = simulated_periods(states, *policy, agent.problem)
        with torch.no_grad():
            values = agent.value_network(agent.tensors(states))[:, 0].numpy() - state_constant(agent)
        return costs + mean_after_arrivals(agent, agent.tensors(last_states)) - values

    def totals(costs):
        return np.add.reduceat(likelihood_ratios * costs, borders[:-1])

    expected = [simulated_paths(*scenarios[:3], *policy, agent.problem) for policy in (new_policy, old_policy)]
    new_errors = errors(expected[0][0], new_policy)
    for (mean, half_width), states in ((measured, expected[1][0]), (predicted, expected[0][0])):
        changes = totals(new_errors - errors(states, old_policy))
        assert mean == pytest.approx(changes.mean(), rel=0.05)
        assert half_width == pytest.approx(1.96 * changes.std(ddof=1) / len(changes) ** 0.5, rel=0.05, abs=0.01)
    kept = simulated_paths(*scenarios[:3], *solver.policy, agent.problem)
    for found, path in ((new_paths, expected[0]), (kept, expected[0 if better or not clear else 1])):
        np.testing.assert_array_equal(found[0], path[0])
        np.testing.assert_allclose(found[3], path[3])
    assert np.sign(measured[0]) == (-1 if better else 1)
    assert (abs(measured[0]) > measured[1]) == clear
    assert (solver.best[1] is not None) == (better or not clear)
    assert not (better or not clear) or all(same_coefficients(*pair) for pair in zip(solver.best, new_coefficients))


def test_line_5_follows_the_best_policy_and_follows_it_after_another_atomic_action(env, monkeypatch):
    solver, scenarios = second_iteration(env)
    agent, calls = solver.agent, []
    monkeypatch.setattr(coupled_rollout_solver, 'simulated_branches',
                        lambda *arguments: calls.append(arguments) or simulated_branches(*arguments))
    states, begin = solver.sample_states(simulated_paths(*scenarios[:3], *solver.policy, agent.problem), 2)
    *found, weights = solver.policy_evaluation(scenarios, states, begin)
    (starts, actions, *rest), = calls
    assert starts is states
    for part, expected in zip(rest, rest_of_scenarios(scenarios, begin)):
        np.testing.assert_array_equal(part, expected)
    greedy = compared_actions(states, 1, np.zeros(len(states), int), solver.policy[0], agent.problem)[:, 0]
    assert (actions != greedy).all() and (actions >= 0).all() and (actions != agent.end_of_period_action).any()
    number, *expected, G = simulated_branches(*calls[0])
    differ = number >= 0
    for part, values in zip(found, expected, strict=True):
        np.testing.assert_array_equal(part, values[differ])
    assert (found[0][:, 0] != found[0][:, 1]).any(axis=1).all()
    np.testing.assert_allclose(weights, (1 / (G ** 2 + np.median(G[G != 0] ** 2)))[number[differ]])


def test_the_rest_of_a_scenario_begins_in_the_given_period():
    scenarios = None, np.array([0, 3, 4, 9]), np.arange(9) * 10, np.arange(9) * 100
    rest, arrivals, likelihood_ratios = rest_of_scenarios(scenarios, np.array([1, 8, 3, 4]))
    np.testing.assert_array_equal(rest, [0, 2, 3, 4, 9])
    np.testing.assert_array_equal(arrivals, [10, 20, 80, 30, 40, 50, 60, 70, 80])
    np.testing.assert_array_equal(likelihood_ratios, 10 * arrivals)


@pytest.mark.parametrize('iteration', [1, 2])
def test_line_6_fits_the_differences_between_the_states_of_the_new_and_the_kept_pairs(env, monkeypatch, iteration):
    solver, scenarios = second_iteration(env)
    agent, losses, minimize = solver.agent, [], solver._minimize
    paths = simulated_paths(*scenarios[:3], *solver.policy, agent.problem)
    branches = solver.policy_evaluation(scenarios, *solver.sample_states(paths, 2))
    solver.iteration, (pairs, last_pairs, costs, totals, weights) = iteration, branches
    if iteration == 2:
        kept = solver.kept['pairs'] = np.stack([paths[0][:-1], paths[0][1:]], axis=1)[:len(pairs) // 2]
        (states, period_costs), (others, other_costs) = (
            simulated_periods(kept[:, k], *solver.policy, agent.problem) for k in range(2))
        pairs, last_pairs = (np.concatenate(x) for x in ((pairs, kept), (last_pairs, np.stack([states, others], 1))))
        costs = np.append(costs, period_costs - other_costs)
    agent.sampled_arrivals = agent.sampled_arrivals[:1]
    monkeypatch.setattr(solver, '_minimize', lambda loss, network, size, *settings: (
        losses.append(loss(np.arange(size), agent.compiled(network))[0]), minimize(loss, network, size, *settings)))

    def mean_loss():
        """The mean of the loss of line 6 over all pairs."""
        with torch.no_grad():
            now = [solver.value_network(agent.tensors(pairs[:, k]))[:, 0].numpy() for k in range(2)]
        if iteration == 1:
            return np.mean(weights * (now[0] - now[1] - totals) ** 2)
        later = [mean_after_arrivals(agent, agent.tensors(last_pairs[:, k])) for k in range(2)]
        return np.abs(now[0] - now[1] - costs - later[0] + later[1]).mean()

    before, policy = mean_loss(), network_coefficients(solver.policy_network)
    for _ in range(50):
        solver.fit_value_function(*branches, 1, 32, 1e-2)
    assert losses[0] == pytest.approx(before, rel=1e-3)
    assert mean_loss() < 0.8 * before
    assert same_coefficients(network_coefficients(solver.policy_network), policy)


@pytest.mark.parametrize('name, shape', [('states', (3,)), ('pairs', (2, 3))])
def test_every_state_and_every_pair_is_kept_with_the_same_probability(env, name, shape):
    solver, counts, numbers = CoupledRolloutSolver(new_agent(env)), np.zeros(5), np.array([40, 20, 60, 30, 50])
    for repetition in range(200):
        solver.rng, solver.kept, solver.added[name] = np.random.default_rng(repetition), {}, 0
        for iteration, number in enumerate(numbers):
            solver.keep(name, np.full((number, *shape), iteration, np.int16))
            assert solver.kept[name].shape == (40, *shape)
        counts += np.bincount(solver.kept[name][(slice(None), *(0 for _ in shape))], minlength=5)
    np.testing.assert_allclose(counts / counts.sum(), numbers / 200, atol=4 * (0.21 / counts.sum()) ** 0.5)


@pytest.mark.parametrize('iteration', [1, 2])
def test_line_7_lowers_the_costs_to_go_of_the_selected_atomic_actions(env, monkeypatch, iteration):
    solver, scenarios = second_iteration(env, with_value=True)
    agent, compared, solver.iteration = solver.agent, [], iteration
    states = simulated_paths(*scenarios[:3], *solver.policy, agent.problem)[0]
    monkeypatch.setattr(coupled_rollout_solver, 'compared_actions', lambda *arguments: (
        compared.append(arguments) or compared_actions(*arguments)))
    G = feasible_costs_to_go(agent, states[:20])

    def additional_costs():
        """What the atomic actions of the policy cost more than the best ones."""
        values = [enumerated_action_values(agent, state) for state in agent.tensors(states[:20])]
        return sum(row[min(selected, key=selected.get)] - row.min() for row, selected in zip(G, values))

    before, value = additional_costs(), network_coefficients(solver.value_network)
    mean = agent.tensors(states).mean(dim=0) if iteration == 1 else agent.policy_network.mean.clone()
    solver.policy_update(states, 5, 60, 32, 3e-3)
    assert additional_costs() < 0.35 * before
    assert same_coefficients(network_coefficients(solver.value_network), value)
    (rows, number, seeds, *_), = compared
    assert rows is states and number == 5 and len(set(seeds)) == len(states)
    np.testing.assert_allclose(solver.policy_network.mean, mean, rtol=1e-5)


def record_calls(monkeypatch, name):
    """The arguments of every call of the method and what it returns."""
    method, calls = getattr(CoupledRolloutSolver, name), []

    def recorded(self, *arguments):
        calls.append((arguments, method(self, *arguments)))
        return calls[-1][1]

    monkeypatch.setattr(CoupledRolloutSolver, name, recorded)
    return calls


def test_the_first_new_states_standardize_both_networks(env, monkeypatch):
    calls, agent = record_calls(monkeypatch, 'sample_states'), new_agent(env)
    result = agent.train(**settings(env, max_iterations=2))
    (_, (states, _)), = calls
    states = agent.tensors(states)
    for coefficients in result['new_coefficients']:
        np.testing.assert_allclose(coefficients['mean'], states.mean(dim=0), rtol=1e-5)
        np.testing.assert_allclose(coefficients['scale'], states.std(dim=0).clamp(min=1.0), rtol=1e-5)


def test_lines_5_and_7_use_the_new_states_and_the_ones_kept_so_far(env, monkeypatch):
    names, kept = ('sample_states', 'policy_evaluation', 'policy_update'), []
    samples, evaluations, updates = (record_calls(monkeypatch, name) for name in names)
    new_agent(env).train(**settings(env, checkpoint=lambda state: kept.append(state['kept']['states'].copy())))
    new = [states for _, (states, _) in samples]
    assert len(new) == len(evaluations) == len(updates) == 3
    for iteration in range(3):
        states = np.concatenate([new[0]] if iteration == 0 else [new[iteration], kept[iteration - 1]])
        np.testing.assert_array_equal(updates[iteration][0][0], states)
        (scenarios, starts, begin), _ = evaluations[iteration]
        assert len(starts) == -(-len(new[iteration]) // 2) and {*map(tuple, starts)} <= {*map(tuple, states)}
        assert 0 <= begin.min() and begin.max() < scenarios[1][-1] and len(set(begin)) > len(begin) // 8
        periods = dict(zip(map(tuple, new[iteration]), samples[iteration][1][1]))
        found = [period == periods.get(tuple(state)) for state, period in zip(starts, begin)]
        assert np.mean(found) == 1 if iteration == 0 else np.mean(found) > 0.3
    assert len(kept[2]) == len(new[0]) and 0 < (kept[2] != new[0]).any(axis=1).mean() < 1


def test_line_6_uses_the_pairs_of_the_new_branches_and_as_many_kept_so_far(env, monkeypatch):
    evaluations, kept, periods = record_calls(monkeypatch, 'policy_evaluation'), [], []
    fit = CoupledRolloutSolver.fit_value_function

    def fitted(self, *arguments):
        with monkeypatch.context() as patch:
            patch.setattr(coupled_rollout_solver, 'simulated_periods', lambda states, *rest: (
                periods.append((self.iteration, states)) or simulated_periods(states, *rest)))
            fit(self, *arguments)

    monkeypatch.setattr(CoupledRolloutSolver, 'fit_value_function', fitted)
    new_agent(env).train(**settings(env, checkpoint=lambda state: kept.append(state['kept']['pairs'].copy())))
    assert [iteration for iteration, _ in periods] == [2, 3]
    for iteration, states in periods:
        new, kept_so_far = evaluations[iteration - 1][1][0], kept[iteration - 2]
        used = states.reshape(-1, *new.shape[1:])
        assert len(used) == min(len(new), len(kept_so_far))
        assert {*map(bytes, used)} <= {*map(bytes, kept_so_far)}
    new = evaluations[2][1][0]
    assert len(kept[2]) == len(evaluations[0][1][0]) and {*map(bytes, kept[2])} & {*map(bytes, new)}


def test_the_checkpoints_have_the_policies_of_all_iterations(env):
    saved = []
    result = new_agent(env).train(**settings(env, checkpoint=saved.append))
    assert [state['iteration'] for state in saved] == [1, 2, 3, 4]
    assert [state['finished'] for state in saved] == [False, False, False, True]
    for state, later in zip(saved, saved[1:]):
        assert len(state['iteration_coefficients']) == state['iteration']
        for expected, found in zip(state['new_coefficients'], later['iteration_coefficients'][-1]):
            assert same_coefficients(expected, found)
    assert any(result['policy_coefficients'] is policy for policy, _ in result['iteration_coefficients'])


def test_a_continued_training_equals_an_uninterrupted_one(env):
    saved = []
    uninterrupted = new_agent(env).train(**settings(
        env, checkpoint=lambda state: saved.append(copy.deepcopy(state))))
    assert set(uninterrupted) == STATE_KEYS and len(saved) == 4
    resumed = new_agent(env).train(**settings(env, state=saved[1]))
    assert same_coefficients(resumed['policy_coefficients'], uninterrupted['policy_coefficients'])
    for found, expected in zip(resumed['new_coefficients'], uninterrupted['new_coefficients']):
        assert same_coefficients(found, expected)
    assert without_times(resumed['log']) == without_times(uninterrupted['log'])
    for name in ('states', 'pairs'):
        np.testing.assert_array_equal(resumed['kept'][name], uninterrupted['kept'][name])


@pytest.mark.parametrize('above, iterations', [(1e-3, 2), (-1e-3, 3)])
def test_the_training_stops_only_if_the_interval_of_the_predicted_change_is_high_enough(env, above, iterations):
    mean, half_width = new_agent(env).train(**settings(env, max_iterations=2))['log'][1]['predicted_change']
    result = new_agent(env).train(**settings(env, max_iterations=3, least_decrease=half_width - mean + above))
    assert half_width > 0.1 and result['iteration'] == iterations and result['finished']


def test_training_lowers_the_policy_cost(env):
    result = new_agent(env).train(**settings(
        env, sample_path_number=64, sample_path_proposal=proposal(env.discount_factor), sampling_interval=4,
        branch_interval=1, compared_number=8, value_epochs=4, policy_epochs=10, value_learning_rate=3e-3,
        batch_size=64))
    agent, sampler = new_agent(env), initial_state_sampler(env)
    scenarios, costs = agent.scenarios(proposal(env.discount_factor), 9, sampler(9, 256)), []
    for policy_coefficients, value_coefficients in result['iteration_coefficients']:
        load_network_coefficients(agent.policy_network, policy_coefficients)
        if value_coefficients is not None:
            load_network_coefficients(agent.value_network, value_coefficients)
        costs.append(agent.path_costs(agent.compiled_policy(value_coefficients is not None), scenarios).mean())
    assert costs[1] < 0.95 * costs[0] and min(costs[2:]) < min(costs[1], 0.8 * costs[0])


def test_the_fits_have_their_own_epochs_batch_sizes_and_learning_rates(env, monkeypatch):
    calls = []
    monkeypatch.setattr(
        CoupledRolloutSolver, '_minimize', lambda self, loss, network, size, epochs, batch_size, learning_rate:
        calls.append((network is self.value_network, epochs, batch_size, learning_rate)))
    new_agent(env).train(**settings(env, max_iterations=3, value_epochs=4, value_batch_size=16,
                                    value_learning_rate=0.1, policy_learning_rate=0.2))
    assert calls == [(True, 1, 32, 0.1), (False, 2, 32, 0.2), (True, 4, 16, 0.1), (False, 2, 32, 0.2)]


def test_a_truncated_sample_path_is_an_error(env):
    with pytest.raises(ValueError, match="truncat"):
        new_agent(env).train(**settings(env, sample_path_proposal=build_proposal({"type": "fixed", "max_length": 5})))


@pytest.mark.parametrize('changes, message', [
    ({'sampling_interval': 0}, 'sampling_interval'), ({'branch_interval': 0}, 'branch_interval'),
    ({'compared_number': 0}, 'compared_number'), ({'sampling_interval': 10 ** 9}, 'No atomic state')])
def test_wrong_settings_are_errors(env, changes, message):
    with pytest.raises(ValueError, match=message):
        new_agent(env).train(**settings(env, **changes))
