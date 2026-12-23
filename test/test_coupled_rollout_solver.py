"""CoupledRolloutSolver on the toy64 instance with small networks."""
import copy
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

torch = pytest.importorskip("torch")

from decision_maker.atomic_value_agent import AtomicValueAgent
from decision_maker.greedy_simulation import GREEDY, simulated_branches
from experiments import get_config_by_type
from importance_sampling import build_proposal
from metaheuristic_algorithm import coupled_rollout_solver
from metaheuristic_algorithm.coupled_rollout_solver import CoupledRolloutSolver
from metaheuristic_algorithm.ppo_solver import network_coefficients
from test.test_atomic_value_agent import (NETWORK_SPEC, costs_to_go, enumerated_action_values, make_agent,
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
            'initial_state_sampler': initial_state_sampler(env), 'sampling_interval': 3, 'branch_interval': 2,
            'heldout_path_number': 16, 'max_iterations': 3, 'policy_epochs': 2, 'batch_size': 32, 'update_threads': 1,
            **changes}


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
    first_states, costs, weights = solver.policy_evaluation(scenarios, states, t, 3)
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


def test_every_call_of_equation_2_takes_new_arrival_vectors(env):
    agent = make_agent(env)
    solver, _, states, _ = sampled_states(agent, agent)
    actions, rng = np.full(len(states), GREEDY), copy.deepcopy(solver.rng)
    first, second = (costs_to_go(agent, agent.value_network, states, actions, agent.arrival_vectors(rng))
                     for _ in range(2))
    periods = solver.finished_periods(states, actions)
    np.testing.assert_array_equal(solver.costs_to_go(*periods), first)
    np.testing.assert_array_equal(solver.costs_to_go(*periods), second)
    assert not np.array_equal(first, second)


@pytest.mark.parametrize('iteration', [1, 2])
def test_line_5_fits_the_differences_between_the_branches_to_those_of_equation_2(env, iteration):
    agent = make_agent(env)
    solver, scenarios, states, t = sampled_states(agent, agent)
    solver.iteration = iteration
    first_states, costs, weights = solver.policy_evaluation(scenarios, states, t, 1)
    arrival_vectors = env.arrival_generator.rvs(1000, np.random.default_rng(1)).astype(np.float32)

    def squares():
        with torch.no_grad():
            values = solver.value_network(agent.tensors(first_states))[..., 0].numpy()
        # In the first iteration, the costs until the branches meet replace equation (2).
        targets = costs if iteration == 1 else costs_to_go(
            agent, agent.value_network, np.concatenate(first_states), np.full(costs.size, GREEDY),
            arrival_vectors).reshape(-1, 3)
        return np.mean(weights * np.var(values - targets, axis=1))

    before, policy = squares(), network_coefficients(solver.fitted_network)
    solver.fit_value_function(first_states, costs, weights, 5, 32, 3e-3)
    assert squares() < 0.5 * before
    assert same_coefficients(network_coefficients(solver.fitted_network), policy)


def test_line_6_fits_the_differences_between_the_atomic_actions_to_those_of_equation_2(env):
    agent, fitted = make_agent(env), make_agent(env)
    solver, _, states, _ = sampled_states(agent, fitted)
    arrival_vectors = agent.arrival_vectors(copy.deepcopy(solver.rng))

    def squares():
        total = 0.0
        for row in states[:20]:
            values = enumerated_action_values(fitted, agent.tensors(row[None])[0])
            costs = costs_to_go(agent, agent.value_network, np.repeat(row[None], len(values), axis=0),
                                np.array(list(values)), arrival_vectors)
            total += np.var(np.array(list(values.values())) - costs) / np.var(costs)
        return total

    before, value = squares(), network_coefficients(agent.value_network)
    solver.policy_update(states, 60, 32, 3e-3)
    assert squares() < 0.2 * before
    assert same_coefficients(network_coefficients(agent.value_network), value)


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
    # A rejected iteration keeps its states and its fitted network for the next one.
    assert all(same_coefficients(sampling[b][0], updates[b - 1][1]) for b in (1, 2, 3))
    states = np.array([len(call[2][0]) for call in sampling])
    assert [row['sampled_states'] for row in log] == [states[0], states[1], states[1:3].sum(), states[1:].sum()]
    assert [(state['iteration'], state['finished']) for state in saved] == [(1, False), (4, False), (4, True)]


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
    assert first['accepted'] and first['heldout_change'] < -0.2 * first['heldout_cost']
    assert second['heldout_cost'] <= first['heldout_cost']


def test_each_fit_takes_its_own_epochs_and_learning_rate(env, monkeypatch):
    calls = []
    monkeypatch.setattr(
        CoupledRolloutSolver, '_minimize', lambda self, loss, network, size, epochs, batch_size, learning_rate:
        calls.append((network is self.value_network, epochs, batch_size, learning_rate)))
    new_agent(env).train(**settings(env, max_iterations=1, value_epochs=3, value_learning_rate=0.1,
                                    policy_learning_rate=0.2))
    assert calls == [(True, 3, 32, 0.1), (False, 2, 32, 0.2)]


def test_heldout_paths_start_from_other_initial_states_than_the_training(env):
    sampler, blocks = initial_state_sampler(env), []

    def recording(iteration, size):
        blocks.append((iteration * size, (iteration + 1) * size))
        return sampler(iteration, size)

    new_agent(env).train(**settings(env, initial_state_sampler=recording, heldout_path_number=20))
    heldout = [block for block in blocks if block[1] - block[0] == 20]
    training = [block for block in blocks if block[1] - block[0] == 8]
    assert len(heldout) == 1 and len(set(training)) == 3
    assert heldout[0][0] >= max(end for _, end in training)


def test_a_truncated_sample_path_is_an_error(env):
    with pytest.raises(ValueError, match="truncat"):
        new_agent(env).train(**settings(env, sample_path_proposal=build_proposal({"type": "fixed", "max_length": 5})))


@pytest.mark.parametrize('changes, message', [
    ({'sampling_interval': 0}, 'sampling_interval'), ({'branch_interval': 0}, 'branch_interval'),
    ({'heldout_path_number': 1}, 'heldout_path_number'), ({'sampling_interval': 10 ** 9}, 'No atomic state')])
def test_wrong_settings_are_errors(env, changes, message):
    with pytest.raises(ValueError, match=message):
        new_agent(env).train(**settings(env, **changes))
