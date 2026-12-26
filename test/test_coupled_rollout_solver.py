"""CoupledRolloutSolver on the toy64 instance with a small network."""
import copy
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

torch = pytest.importorskip("torch")

from decision_maker.atomic_value_agent import AtomicValueAgent
from decision_maker.greedy_simulation import (gradient_step, new_pairs, simulated_branches, simulated_paths,
                                              simulated_periods)
from experiments import get_config_by_type
from importance_sampling import build_proposal
from metaheuristic_algorithm import coupled_rollout_solver
from metaheuristic_algorithm.coupled_rollout_solver import CoupledRolloutSolver
from metaheuristic_algorithm.ppo_solver import load_network_coefficients, network_coefficients
from test.test_atomic_value_agent import (NETWORK_SPEC, enumerated_booking_values, make_agent, mean_after_arrivals,
                                          values_without_constant)

STATE_KEYS = {'policy_coefficients', 'iteration_coefficients', 'new_coefficients', 'iteration', 'finished', 'log',
              'kept', 'added'}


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
            'initial_state_sampler': initial_state_sampler(env), 'sampling_interval': 4, 'max_iterations': 4,
            'least_decrease': -1e12, 'epochs': 2, 'batch_size': 32, 'update_threads': 1, **changes}


def new_agent(env, seed=0):
    return AtomicValueAgent(env, env.discount_factor, NETWORK_SPEC, seed=seed)


def second_iteration(env):
    """A solver at the beginning of its second iteration, with the first policy that it kept, and scenarios."""
    agent = make_agent(env)
    solver = CoupledRolloutSolver(agent)
    solver.iteration, solver.rng, solver.policy = 2, np.random.default_rng(1), agent.compiled_policy()
    solver.policy_coefficients = network_coefficients(agent.value_network)
    agent.load(make_agent(env, seed=1).coefficients())
    return solver, agent.scenarios(proposal(), 1, initial_state_sampler(env)(1, 6))


def same_coefficients(first, second):
    return first.keys() == second.keys() and all(np.array_equal(first[name], second[name]) for name in first)


def without_times(log):
    return [{key: value for key, value in row.items() if key != 'seconds'} for row in log]


@pytest.mark.parametrize('exchanged', [False, True])
def test_line_3_follows_both_policies_on_the_same_scenarios_and_keeps_the_cheaper_one(env, exchanged):
    solver, scenarios = second_iteration(env)
    agent, policies = solver.agent, [solver.policy, solver.agent.compiled_policy()]
    coefficients = [solver.policy_coefficients, network_coefficients(agent.value_network)]
    if exchanged:
        policies, coefficients = policies[::-1], coefficients[::-1]
        solver.policy, solver.policy_coefficients = policies[0], coefficients[0]
        load_network_coefficients(agent.value_network, coefficients[1])
    paths, other_ends, (predicted, measured) = solver.follow_policies(scenarios)
    followed = [simulated_paths(*scenarios[:3], *policy, agent.problem) for policy in policies]
    for part, expected in zip(paths, followed[1], strict=True):
        np.testing.assert_array_equal(part, expected)

    def later_values(last_states, costs):
        return costs + mean_after_arrivals(agent, agent.tensors(last_states))

    decided = [simulated_periods(paths[0], *policy, agent.problem) for policy in policies]
    np.testing.assert_array_equal(other_ends, decided[0][0])
    errors = [later_values(*part[1:]) - values_without_constant(agent, agent.tensors(part[0])) for part in followed]
    for found, change in ((predicted, later_values(*decided[1]) - later_values(*decided[0])),
                          (measured, errors[1] - errors[0])):
        totals = np.add.reduceat(scenarios[3] * change, scenarios[1][:-1])
        assert np.any(totals)
        assert found[0] == pytest.approx(totals.mean(), rel=0.05, abs=0.02)
        assert found[1] == pytest.approx(1.96 * totals.std(ddof=1) / len(totals) ** 0.5, rel=0.05, abs=0.02)
    kept = int(measured[0] <= 0)
    assert same_coefficients(solver.iteration_coefficients[-1], coefficients[kept])
    for parts, expected in ((solver.paths, followed[kept]), (solver.policy[0], policies[kept][0])):
        for part, again in zip(parts, expected, strict=True):
            np.testing.assert_array_equal(part, again)


def test_line_3_keeps_different_policies_if_they_are_exchanged(env):
    solver, scenarios = second_iteration(env)
    kept, newest = solver.policy_coefficients, network_coefficients(solver.agent.value_network)
    solver.follow_policies(scenarios)
    exchanged, _ = second_iteration(env)
    load_network_coefficients(exchanged.value_network, newest)
    exchanged.policy, exchanged.policy_coefficients = exchanged.agent.compiled_policy(), newest
    load_network_coefficients(exchanged.value_network, kept)
    exchanged.follow_policies(scenarios)
    assert same_coefficients(solver.iteration_coefficients[-1], exchanged.iteration_coefficients[-1])


def test_line_4_takes_other_actions_in_every_sampling_interval_th_period(env, monkeypatch):
    solver, scenarios = second_iteration(env)
    agent, calls = solver.agent, []
    monkeypatch.setattr(coupled_rollout_solver, 'new_pairs', lambda *arguments: (
        calls.append(arguments) or new_pairs(*arguments)))
    paths, other_ends, _ = solver.follow_policies(scenarios)
    found = solver.other_actions(scenarios, paths, other_ends, 3)
    (periods, seeds, *rest), = calls
    states = agent.tensors(paths[0])
    expected = [period for period in range(np.random.default_rng(1).integers(3), len(states), 3)
                if enumerated_booking_values(agent, states[period]) and period + 1 not in scenarios[1]]
    np.testing.assert_array_equal(periods, expected)
    assert len(set(seeds)) == len(periods)
    for part, again in zip(rest[:3], (paths, other_ends, scenarios[2]), strict=True):
        assert part is again
    np.testing.assert_array_equal(rest[3].weights, agent.compiled_policy()[0].weights)
    for part, again in zip(found, new_pairs(*calls[0]), strict=True):
        np.testing.assert_array_equal(part, again)


def test_line_5_follows_the_kept_policy_from_the_new_and_as_many_kept_pairs(env, monkeypatch):
    solver, scenarios = second_iteration(env)
    calls, borders = [], scenarios[1]
    monkeypatch.setattr(coupled_rollout_solver, 'simulated_branches', lambda *arguments: (
        calls.append(arguments) or simulated_branches(*arguments)))
    paths, other_ends, _ = solver.follow_policies(scenarios)
    new, begins = solver.other_actions(scenarios, paths, other_ends, 3)
    solver.kept = solver.other_actions(scenarios, paths, other_ends, 1)[0]
    found = solver.coupled_rollouts(new, begins, scenarios)
    (pairs, periods, ends, *rest), = calls
    assert len(pairs) == 2 * len(new) <= len(solver.kept)
    np.testing.assert_array_equal(pairs[:len(new)], new)
    np.testing.assert_array_equal(periods[:len(new)], begins)
    assert {*map(bytes, pairs[len(new):])} <= {*map(bytes, solver.kept)}
    np.testing.assert_array_equal(ends, [min(border for border in borders if border > t) for t in periods])
    for part, again in zip(rest, (solver.paths, scenarios[2], *solver.policy, solver.agent.problem), strict=True):
        assert part is again
    for part, again in zip(found, simulated_branches(*calls[0]), strict=True):
        np.testing.assert_array_equal(part, again)


def test_line_5_fits_the_differences_between_the_two_states_of_the_pairs(env, monkeypatch):
    solver, scenarios = second_iteration(env)
    agent, losses = solver.agent, []
    paths, other_ends, _ = solver.follow_policies(scenarios)
    branches = solver.coupled_rollouts(*solver.other_actions(scenarios, paths, other_ends, 2), scenarios)
    agent.sampled_arrivals = agent.sampled_arrivals[:1]

    def mean_loss(pairs, last_pairs, costs):
        """The mean of the loss of line 5 over all pairs."""
        now = [values_without_constant(agent, agent.tensors(pairs[:, k])) for k in range(2)]
        later = [mean_after_arrivals(agent, agent.tensors(last_pairs[:, k])) for k in range(2)]
        return np.abs(now[0] - now[1] - costs - later[0] + later[1]).mean()

    def first_loss_and_step(*arguments):
        if not losses:
            losses.append(mean_loss(*arguments[6:9]))
        gradient_step(*arguments)

    monkeypatch.setattr(coupled_rollout_solver, 'gradient_step', first_loss_and_step)
    before = mean_loss(*branches)
    for _ in range(50):
        solver.fit_value_function(*branches, 1, 32, 1e-2)
    assert losses[0] == pytest.approx(before, rel=1e-3)
    assert mean_loss(*branches) < 0.8 * before


def test_every_pair_is_kept_with_the_same_probability(env):
    solver, counts, numbers = CoupledRolloutSolver(new_agent(env)), np.zeros(5), np.array([40, 20, 60, 30, 50])
    for repetition in range(200):
        solver.rng, solver.kept, solver.added = np.random.default_rng(repetition), None, 0
        for iteration, number in enumerate(numbers):
            solver.keep(np.full((number, 2, 3), iteration, np.int16))
            assert solver.kept.shape == (40, 2, 3)
        counts += np.bincount(solver.kept[:, 0, 0], minlength=5)
    np.testing.assert_allclose(counts / counts.sum(), numbers / 200, atol=4 * (0.21 / counts.sum()) ** 0.5)


def test_a_fit_starts_from_the_coefficients_of_the_kept_policy(env):
    solver, scenarios = second_iteration(env)
    kept, newest = solver.policy_coefficients, network_coefficients(solver.value_network)
    newest['scale'] /= 2
    state = {'policy_coefficients': kept, 'new_coefficients': newest, 'iteration_coefficients': [kept],
             'iteration': 1, 'log': [], 'kept': None, 'added': 0}
    result = CoupledRolloutSolver(make_agent(env)).solve(lambda iteration: scenarios, 4, max_iterations=3,
                                                         least_decrease=-1e12, epochs=0, state=state)
    assert same_coefficients(result['iteration_coefficients'][1], kept)
    assert same_coefficients(result['new_coefficients'], {**kept, 'mean': newest['mean'], 'scale': newest['scale']})


def record_calls(monkeypatch, name):
    """The arguments of every call of the method and what it returns."""
    method, calls = getattr(CoupledRolloutSolver, name), []

    def recorded(self, *arguments):
        calls.append((arguments, method(self, *arguments)))
        return calls[-1][1]

    monkeypatch.setattr(CoupledRolloutSolver, name, recorded)
    return calls


def test_the_states_of_the_first_paths_standardize_the_network(env, monkeypatch):
    calls, agent = record_calls(monkeypatch, 'follow_policies'), new_agent(env)
    coefficients = agent.train(**settings(env, max_iterations=2))['new_coefficients']
    states = agent.tensors(calls[0][1][0][0])
    np.testing.assert_allclose(coefficients['mean'], states.mean(dim=0), rtol=1e-5)
    np.testing.assert_allclose(coefficients['scale'], states.std(dim=0).clamp(min=1.0), rtol=1e-5)


def test_the_new_pairs_are_kept_after_line_5_has_followed_the_earlier_ones(env, monkeypatch):
    actions, followed, kept = record_calls(monkeypatch, 'other_actions'), [], []
    monkeypatch.setattr(coupled_rollout_solver, 'simulated_branches', lambda pairs, *rest: (
        followed.append(pairs) or simulated_branches(pairs, *rest)))
    new_agent(env).train(**settings(env, checkpoint=lambda state: kept.append(state['kept'].copy())))
    assert len(followed) == len(actions) == 3
    for pairs, (_, (new, _)), kept_so_far in zip(followed, actions, [[], *kept]):
        np.testing.assert_array_equal(pairs[:len(new)], new)
        assert len(pairs) - len(new) == min(len(new), len(kept_so_far))
        assert {*map(bytes, pairs[len(new):])} <= {*map(bytes, kept_so_far)}
        assert {*map(bytes, kept[2])} & {*map(bytes, new)}
    assert len(kept[2]) == len(actions[0][1][0])


def test_the_checkpoints_have_the_policies_of_all_iterations(env):
    saved = []
    result = new_agent(env).train(**settings(env, checkpoint=saved.append))
    assert [state['iteration'] for state in saved] == [1, 2, 3, 4]
    assert [state['finished'] for state in saved] == [False, False, False, True]
    kept = [row['measured_change'][0] <= 0 for row in result['log']]
    assert kept[0] and any(kept[1:])
    for state, later, newest_is_kept in zip(saved, saved[1:], kept[1:]):
        assert len(state['iteration_coefficients']) == state['iteration']
        assert same_coefficients(state['new_coefficients' if newest_is_kept else 'policy_coefficients'],
                                 later['policy_coefficients'])
    assert result['policy_coefficients'] is result['iteration_coefficients'][-1]


def test_a_continued_training_equals_an_uninterrupted_one(env):
    saved = []
    uninterrupted = new_agent(env).train(**settings(
        env, checkpoint=lambda state: saved.append(copy.deepcopy(state))))
    assert set(uninterrupted) == STATE_KEYS and len(saved) == 4
    resumed = new_agent(env).train(**settings(env, state=saved[1]))
    for name in ('policy_coefficients', 'new_coefficients'):
        assert same_coefficients(resumed[name], uninterrupted[name])
    assert without_times(resumed['log']) == without_times(uninterrupted['log'])
    np.testing.assert_array_equal(resumed['kept'], uninterrupted['kept'])


@pytest.mark.parametrize('predicted, measured, iterations', [
    ((-3.0, 1.5), (-5.0, 2.5), 2), ((-4.0, 1.5), (-5.0, 2.5), 3), ((-3.0, 1.5), (-6.0, 2.5), 3),
    ((3.0, 1.5), (0.0, 2.5), 3), ((-100.0, 1.0), (2.0, 2.5), 2), ((-100.0, 1.0), (3.0, 2.5), 3),
    ((-100.0, 1.0), (-2.0, 2.5), 3)])
def test_the_training_stops_if_the_policies_cost_the_same(env, monkeypatch, predicted, measured, iterations):
    method = CoupledRolloutSolver.follow_policies

    def follow_policies(self, scenarios):
        paths, other_ends, changes = method(self, scenarios)
        return paths, other_ends, changes if self.iteration == 1 else (predicted, measured)

    monkeypatch.setattr(CoupledRolloutSolver, 'follow_policies', follow_policies)
    result = new_agent(env).train(**settings(env, max_iterations=3, least_decrease=5.0))
    assert result['iteration'] == iterations and result['finished']


@pytest.mark.parametrize('measured, iterations', [(-1.0, 3), (0.0, 3), (10.0, 4)])
def test_a_small_prediction_stops_the_training_only_after_a_newest_policy_that_was_kept(
        env, monkeypatch, measured, iterations):
    method = CoupledRolloutSolver.follow_policies
    changes = {2: ((-100.0, 1.0), (measured, 1.0)), 3: ((-3.0, 1.5), (-5.0, 2.5))}

    def follow_policies(self, scenarios):
        paths, other_ends, own = method(self, scenarios)
        return paths, other_ends, changes.get(self.iteration, own)

    monkeypatch.setattr(CoupledRolloutSolver, 'follow_policies', follow_policies)
    result = new_agent(env).train(**settings(env, max_iterations=4, least_decrease=5.0))
    assert result['iteration'] == iterations and result['finished']


def test_training_lowers_the_policy_cost(env):
    result = new_agent(env).train(**settings(
        env, sample_path_number=64, sample_path_proposal=proposal(env.discount_factor), sampling_interval=4,
        epochs=4, batch_size=64, learning_rate=3e-3))
    agent, sampler = new_agent(env), initial_state_sampler(env)
    scenarios, costs = agent.scenarios(proposal(env.discount_factor), 9, sampler(9, 256)), []
    for coefficients in result['iteration_coefficients']:
        load_network_coefficients(agent.value_network, coefficients)
        costs.append(agent.path_costs(agent.compiled_policy(), scenarios).mean())
    assert costs[1] < 0.95 * costs[0] and min(costs[2:]) < min(costs[1], 0.8 * costs[0])


def test_every_fit_goes_through_the_pairs_as_often_as_epochs_says(env, monkeypatch):
    fits = []

    def record(coefficients, means, parts, step, rate, batch, pairs, *rest):
        if step == 1:
            assert rate == 0.1
            fits.append((len(pairs), []))
        fits[-1][1].append(len(batch))

    monkeypatch.setattr(coupled_rollout_solver, 'gradient_step', record)
    new_agent(env).train(**settings(env, max_iterations=3, epochs=4, batch_size=16, learning_rate=0.1))
    assert len(fits) == 2
    for size, batches in fits:
        assert max(batches) == 16 and sum(batches) == 4 * size


def test_a_truncated_sample_path_is_an_error(env):
    with pytest.raises(ValueError, match="truncat"):
        new_agent(env).train(**settings(env, sample_path_proposal=build_proposal({"type": "fixed", "max_length": 5})))


@pytest.mark.parametrize('sampling_interval, message', [(0, 'sampling_interval'), (10 ** 9, 'No period')])
def test_wrong_settings_are_errors(env, sampling_interval, message):
    with pytest.raises(ValueError, match=message):
        new_agent(env).train(**settings(env, sampling_interval=sampling_interval))
