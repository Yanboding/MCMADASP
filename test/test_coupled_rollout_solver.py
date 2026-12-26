"""CoupledRolloutSolver on the toy64 instance with a small network."""
import copy
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

torch = pytest.importorskip("torch")

from decision_maker.atomic_value_agent import AtomicValueAgent
from decision_maker.greedy_simulation import gradient_step, simulated_branches, simulated_paths, simulated_periods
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
    """A solver in its second iteration, whose policy is that of the agent, and scenarios."""
    agent = make_agent(env)
    solver = CoupledRolloutSolver(agent)
    solver.iteration, solver.rng = 2, np.random.default_rng(1)
    solver.policy = agent.compiled_policy()
    return solver, agent.scenarios(proposal(), 1, initial_state_sampler(env)(1, 6))


def same_coefficients(first, second):
    return first.keys() == second.keys() and all(np.array_equal(first[name], second[name]) for name in first)


def without_times(log):
    return [{key: value for key, value in row.items() if key != 'seconds'} for row in log]


def test_line_3_follows_the_new_policy_and_predicts_how_much_less_it_costs(env):
    solver, scenarios = second_iteration(env)
    agent, old_policy = solver.agent, solver.policy
    agent.load(make_agent(env, seed=1).coefficients())
    coefficients, new_policy = network_coefficients(agent.value_network), agent.compiled_policy()
    paths, (mean, half_width) = solver.follow_policy(scenarios)
    for part, expected in zip(paths, simulated_paths(*scenarios[:3], *new_policy, agent.problem), strict=True):
        np.testing.assert_array_equal(part, expected)

    def values(policy):
        """The value of the decision of the policy in every state of the paths."""
        last_states, costs = simulated_periods(paths[0], *policy, agent.problem)
        return costs + mean_after_arrivals(agent, agent.tensors(last_states))

    changes = np.add.reduceat(scenarios[3] * (values(new_policy) - values(old_policy)), scenarios[1][:-1])
    assert np.any(changes)
    assert mean == pytest.approx(changes.mean(), rel=0.05, abs=0.01)
    assert half_width == pytest.approx(1.96 * changes.std(ddof=1) / len(changes) ** 0.5, rel=0.05, abs=0.01)
    assert same_coefficients(solver.iteration_coefficients[-1], coefficients)
    for part, expected in zip(solver.policy[0], new_policy[0], strict=True):
        np.testing.assert_array_equal(part, expected)


def test_line_4_follows_branches_from_every_sampling_interval_th_period(env, monkeypatch):
    solver, scenarios = second_iteration(env)
    agent, calls = solver.agent, []
    monkeypatch.setattr(coupled_rollout_solver, 'simulated_branches', lambda *arguments: (
        calls.append(arguments) or simulated_branches(*arguments)))
    paths = simulated_paths(*scenarios[:3], *solver.policy, agent.problem)
    found = solver.coupled_rollouts(scenarios, paths, 3)
    (periods, ends, seeds, *rest), = calls
    states = agent.tensors(paths[0])
    expected = [period for period in range(np.random.default_rng(1).integers(3), len(states), 3)
                if enumerated_booking_values(agent, states[period])]
    np.testing.assert_array_equal(periods, expected)
    np.testing.assert_array_equal(ends, [min(border for border in scenarios[1] if border > t) for t in expected])
    assert len(set(seeds)) == len(periods)
    for part, again in zip(rest, (paths, scenarios[2], *solver.policy, agent.problem), strict=True):
        assert part is again
    for part, again in zip(found, simulated_branches(*calls[0]), strict=True):
        np.testing.assert_array_equal(part, again)


def test_line_5_fits_the_differences_between_the_states_of_the_new_and_the_kept_pairs(env, monkeypatch):
    solver, scenarios = second_iteration(env)
    agent, losses = solver.agent, []
    paths = simulated_paths(*scenarios[:3], *solver.policy, agent.problem)
    new = pairs, last_pairs, costs = solver.coupled_rollouts(scenarios, paths, 2)
    kept = solver.kept = np.stack([paths[0][:-1], paths[0][1:]], axis=1)[:len(pairs) // 2]
    (states, period_costs), (others, other_costs) = (
        simulated_periods(kept[:, k], *solver.policy, agent.problem) for k in range(2))
    data = (np.concatenate([pairs, kept]), np.concatenate([last_pairs, np.stack([states, others], axis=1)]),
            np.append(costs, period_costs - other_costs))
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
    before = mean_loss(*data)
    for _ in range(50):
        solver.fit_value_function(*new, 1, 32, 1e-2)
    assert losses[0] == pytest.approx(before, rel=1e-3)
    assert mean_loss(*data) < 0.8 * before


def test_every_pair_is_kept_with_the_same_probability(env):
    solver, counts, numbers = CoupledRolloutSolver(new_agent(env)), np.zeros(5), np.array([40, 20, 60, 30, 50])
    for repetition in range(200):
        solver.rng, solver.kept, solver.added = np.random.default_rng(repetition), None, 0
        for iteration, number in enumerate(numbers):
            solver.keep(np.full((number, 2, 3), iteration, np.int16))
            assert solver.kept.shape == (40, 2, 3)
        counts += np.bincount(solver.kept[:, 0, 0], minlength=5)
    np.testing.assert_allclose(counts / counts.sum(), numbers / 200, atol=4 * (0.21 / counts.sum()) ** 0.5)


def record_calls(monkeypatch, name):
    """The arguments of every call of the method and what it returns."""
    method, calls = getattr(CoupledRolloutSolver, name), []

    def recorded(self, *arguments):
        calls.append((arguments, method(self, *arguments)))
        return calls[-1][1]

    monkeypatch.setattr(CoupledRolloutSolver, name, recorded)
    return calls


def test_the_states_of_the_first_paths_standardize_the_network(env, monkeypatch):
    calls, agent = record_calls(monkeypatch, 'follow_policy'), new_agent(env)
    coefficients = agent.train(**settings(env, max_iterations=2))['new_coefficients']
    states = agent.tensors(calls[0][1][0][0])
    np.testing.assert_allclose(coefficients['mean'], states.mean(dim=0), rtol=1e-5)
    np.testing.assert_allclose(coefficients['scale'], states.std(dim=0).clamp(min=1.0), rtol=1e-5)


def test_line_5_uses_all_new_pairs_and_as_many_kept_so_far(env, monkeypatch):
    rollouts, fits, kept = record_calls(monkeypatch, 'coupled_rollouts'), [], []

    def record(coefficients, means, parts, step, rate, batch, pairs, *rest):
        if step == 1:
            fits.append(pairs)

    monkeypatch.setattr(coupled_rollout_solver, 'gradient_step', record)
    new_agent(env).train(**settings(env, checkpoint=lambda state: kept.append(state['kept'].copy())))
    assert len(fits) == len(rollouts) == 3
    for used, (_, (new, _, _)), kept_so_far in zip(fits, rollouts, [[], *kept]):
        np.testing.assert_array_equal(used[:len(new)], new)
        assert len(used) - len(new) == min(len(new), len(kept_so_far))
        assert {*map(bytes, used[len(new):])} <= {*map(bytes, kept_so_far)}
        assert {*map(bytes, kept[2])} & {*map(bytes, new)}
    assert len(kept[2]) == len(rollouts[0][1][0])


def test_the_checkpoints_have_the_policies_of_all_iterations(env):
    saved = []
    result = new_agent(env).train(**settings(env, checkpoint=saved.append))
    assert [state['iteration'] for state in saved] == [1, 2, 3, 4]
    assert [state['finished'] for state in saved] == [False, False, False, True]
    for state, later in zip(saved, saved[1:]):
        assert len(state['iteration_coefficients']) == state['iteration']
        assert same_coefficients(state['new_coefficients'], later['iteration_coefficients'][-1])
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


@pytest.mark.parametrize('above, iterations', [(1e-3, 2), (-1e-3, 3)])
def test_the_training_stops_only_if_the_interval_of_the_predicted_change_is_high_enough(env, above, iterations):
    mean, half_width = new_agent(env).train(**settings(env, max_iterations=2))['log'][1]['predicted_change']
    result = new_agent(env).train(**settings(env, max_iterations=3, least_decrease=half_width - mean + above))
    assert half_width > 0.1 and result['iteration'] == iterations and result['finished']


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
