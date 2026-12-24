import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

torch = pytest.importorskip("torch")

from decision_maker.atomic_value_agent import AtomicValueAgent
from decision_maker.greedy_simulation import (GREEDY, costs_to_go, finished_periods, next_units, simulated_branches,
                                              simulated_paths, states_after, upper_costs_to_go)
from experiments import get_config_by_type
from metaheuristic_algorithm.ppo_solver import network_coefficients

NETWORK_SPEC = {"hidden_sizes": [16], "activation": "relu"}


@pytest.fixture(params=["toy64", "ejor"])
def env(request):
    return get_config_by_type(request.param).env


def initial_states(env, size):
    env.reset_random_seeds()
    return torch.from_numpy(np.array([np.concatenate(env.generate_initial_state()) for _ in range(size)], dtype=float))


def make_agent(env, seed=0):
    """An agent with random coefficients. Standardized inputs, and values as large as the costs of a few patients, let
    the policy book on many days and end periods with patients left."""
    agent = AtomicValueAgent(env, env.discount_factor, NETWORK_SPEC, seed=seed)
    for network in (agent.policy_network, agent.value_network):
        network.standardize(initial_states(env, 32))
        with torch.no_grad():
            network[2].weight *= 20 * env.booking_window_size
    return agent


def random_value_network(env):
    return make_agent(env, seed=5).value_network


def component_states(agent, state):
    horizon = agent.env.planning_horizon
    return tuple(state[start:end].numpy() for start, end in (
        (0, horizon), (horizon, 2 * horizon), (2 * horizon, len(state))))


def enumerated_action_values(agent, state):
    """Atomic cost plus value after it for every feasible atomic action, from the definitions: the first output of the
    policy network at the next state for a booking, and its second output at the state for the end of the period."""
    env, horizon = agent.env, agent.env.planning_horizon
    regular, overtime, waiting = component_states(agent, state)
    booked, values = regular + overtime, {}

    def value(slots, patients, output):
        above = np.maximum(slots - env.regular_capacity, 0)
        row = torch.from_numpy(np.concatenate([slots - above, above, patients])).float()
        return float(agent.policy_network(row[None])[0, output])

    for action in range(env.booking_window_size * env.num_types):
        day, i = divmod(action, env.num_types)
        after = booked + np.asarray(env.booking_mapping_matrix)[:, action]
        if waiting[i] >= 1 and np.all(after <= env.regular_capacity + env.overtime_capacity):
            added = np.maximum(after - env.regular_capacity, 0) - np.maximum(booked - env.regular_capacity, 0)
            patients = waiting - (np.arange(env.num_types) == i)
            values[action] = (np.asarray(env.waiting_cost_coeffs)[day, i] + np.asarray(env.overtime_cost_coeffs) @ added
                              + value(after, patients, 0))
    values[agent.end_of_period_action] = np.asarray(env.postponing_cost_coeffs) @ waiting + value(booked, waiting, 1)
    return values


def states_of_period(agent, state):
    """The atomic states that the policy visits from the state to the end of the period."""
    states = [state]
    while True:
        values = enumerated_action_values(agent, states[-1])
        action = min(values, key=values.get)
        if action == agent.end_of_period_action:
            return states
        states.append(agent._book(states[-1][None], torch.tensor([action]))[0][0])


def periods_of_solve(agent, state, arrivals):
    """The costs of the periods of the agent's policy and the first states of the next periods."""
    costs, states = [], []
    for new in arrivals:
        cost, (decision, _), _ = agent.solve(component_states(agent, state), 1)
        for action, number in enumerate(decision.reshape(-1)):
            for _ in range(number):
                state = agent._book(state[None], torch.tensor([action]))[0][0]
        state = agent._next_period_states(state[None])[0]
        state[-len(new):] += torch.from_numpy(new)
        costs.append(cost)
        states.append(state)
    return np.array(costs), torch.stack(states)


def test_solve_selects_the_lowest_atomic_cost_plus_value(env):
    agent = make_agent(env)
    ended = 0
    for state in initial_states(env, 12):
        _, (decision, overtime_decision), _ = agent.solve(component_states(agent, state), 1)
        selected = np.zeros_like(decision)
        while True:
            values = enumerated_action_values(agent, state)
            action = min(values, key=values.get)
            if action == agent.end_of_period_action:
                ended += bool(state[-env.num_types:].sum() > 0)
                break
            selected[divmod(action, env.num_types)] += 1
            state = agent._book(state[None], torch.tensor([action]))[0][0]
        np.testing.assert_array_equal(decision, selected)
    assert ended


def test_simulated_paths_are_those_of_solve(env):
    agent = make_agent(env)
    states, borders = initial_states(env, 6), np.array([0, 1, 3, 6, 10, 15, 21])
    arrivals = env.arrival_generator.rvs(21, np.random.default_rng(0)).astype(np.int16)
    network = agent.compiled(agent.policy_network)
    first_states, bookings, costs = simulated_paths(agent.rows(states), borders, arrivals, network, agent.problem)
    for state, begin, last in zip(states, borders, borders[1:]):
        expected_costs, expected_states = periods_of_solve(agent, state, arrivals[begin:last])
        expected_states = torch.cat([state[None], expected_states[:-1]])
        np.testing.assert_allclose(costs[begin:last], expected_costs, rtol=1e-6)
        np.testing.assert_array_equal(agent.tensors(first_states[begin:last]).numpy(), expected_states.numpy())
        assert list(bookings[begin:last]) == [len(states_of_period(agent, first)) - 1 for first in expected_states]
    np.testing.assert_allclose(
        agent.path_costs(agent.policy_network, (agent.rows(states), borders, arrivals, np.arange(1.0, 22.0))),
        [np.sum(np.arange(begin + 1, last + 1) * costs[begin:last]) for begin, last in zip(borders, borders[1:])])


def test_branches_follow_the_policy_after_their_first_atomic_action_until_they_meet(env):
    agent = make_agent(env)
    states, begin, borders = initial_states(env, 4), np.array([0, 2, 5, 38]), np.array([0, 40])
    arrivals = env.arrival_generator.rvs(40, np.random.default_rng(0)).astype(np.int16)
    likelihood_ratios = 1.1 ** np.arange(40)
    actions = np.full((4, 3), GREEDY)
    actions[:, 1] = agent.end_of_period_action
    actions[:, 2] = [np.flatnonzero(feasible)[-2] for feasible in agent._feasible(states).numpy()]
    totals, number, first_states, costs = simulated_branches(
        agent.rows(states), begin, actions, borders, arrivals, likelihood_ratios, agent.compiled(agent.policy_network),
        agent.problem)
    assert np.all(np.diff(number) >= 0) and set(number) <= {0, 1, 2, 3}
    for n, state in enumerate(states):
        found = np.concatenate([np.repeat(agent.rows(state[None])[None], 3, axis=1), first_states[number == n]])
        found_costs, branches = np.concatenate([totals[n][None], costs[number == n]]), []
        periods = slice(begin[n], begin[n] + len(found))
        for action in actions[n]:
            following, cost = state, 0.0
            if action != GREEDY and action != agent.end_of_period_action:
                following, cost = (part[0] for part in agent._book(state[None], torch.tensor([action])))
            if action == agent.end_of_period_action:
                cost = float(agent.postponing_costs @ state[-env.num_types:])
                following = agent._next_period_states(state[None])[0]
                following[-env.num_types:] += torch.from_numpy(arrivals[begin[n]])
                later_costs, later_states = periods_of_solve(agent, following, arrivals[begin[n] + 1:periods.stop])
                later_costs = np.append(cost, later_costs)
                later_states = torch.cat([following[None], later_states])
            else:
                later_costs, later_states = periods_of_solve(agent, following, arrivals[periods])
                later_costs[0] += float(cost)
            branches.append((later_costs, torch.cat([state[None], later_states])))
        meet = [all(torch.equal(branch[1][p], branches[0][1][p]) for branch in branches)
                for p in range(1, len(found) + 1)]
        assert not any(meet[:-1]) and (meet[-1] or periods.stop == 40)
        for branch, (later_costs, later_states) in enumerate(branches):
            np.testing.assert_array_equal(agent.tensors(found[:, branch]).numpy(), later_states[:-1].numpy())
            weighted = likelihood_ratios[periods] * later_costs
            np.testing.assert_allclose(found_costs[:, branch],
                                       np.cumsum(weighted[::-1])[::-1] / likelihood_ratios[periods], rtol=1e-5)
    assert len(number)


def test_states_after_atomic_actions(env):
    agent = make_agent(env)
    state = initial_states(env, 5)[4]
    path = states_of_period(agent, state)
    rows = np.repeat(agent.rows(state[None]), len(path), axis=0)
    after = states_after(rows, np.arange(len(path)), agent.compiled(agent.policy_network), agent.problem)
    np.testing.assert_array_equal(agent.tensors(after).numpy(), torch.stack(path).numpy())


def feasible_costs_to_go(agent, value_network, states, arrival_vectors):
    """Equation (2) for every feasible atomic action of the rows, and zero for the others."""
    return costs_to_go(states, agent._feasible(agent.tensors(states)).numpy(), arrival_vectors,
                       agent.compiled(agent.policy_network), agent.compiled(value_network), agent.problem)


def greedy_costs_to_go(agent, value_network, states, arrival_vectors):
    """Equation (2) for the atomic action of the policy at every row."""
    costs, ends = finished_periods(states, agent.compiled(agent.policy_network), agent.problem)
    network = agent.compiled(value_network)
    return (costs + next_units(ends, arrival_vectors, network, agent.problem) @ network.outputs[0]
            + agent.discount_factor * network.constants[0])


def test_costs_to_go_add_the_expected_value_at_the_next_period_to_the_cost_of_the_period(env):
    agent = make_agent(env)
    value_network = random_value_network(env)
    states = initial_states(env, 4)
    feasible = agent._feasible(states).numpy()
    arrival_vectors = agent.arrival_vectors(np.random.default_rng(0))
    found = feasible_costs_to_go(agent, value_network, agent.rows(states), arrival_vectors)
    assert np.all(found[~feasible] == 0)
    np.testing.assert_allclose(greedy_costs_to_go(agent, value_network, agent.rows(states), arrival_vectors),
                               [row[agent._selected_action(state.numpy())] for row, state in zip(found, states)],
                               rtol=1e-6)
    for n, action in np.argwhere(feasible):
        state = states[n]
        if action == agent.end_of_period_action:
            cost = float(agent.postponing_costs @ state[-env.num_types:])
            state = agent._next_period_states(state[None])[0]
        else:
            state, cost = (part[0] for part in agent._book(state[None], torch.tensor([action])))
            costs, next_states = periods_of_solve(agent, state, np.zeros((1, env.num_types)))
            cost, state = float(cost) + costs[0], next_states[0]
        next_states = state.repeat(len(arrival_vectors), 1)
        next_states[:, -env.num_types:] += torch.from_numpy(arrival_vectors)
        expected = cost + env.discount_factor * float(value_network(next_states).mean())
        np.testing.assert_allclose(found[n, action], expected, rtol=1e-5, atol=1e-2)


def test_upper_costs_to_go_add_standard_errors_of_the_difference_to_the_present_action(env):
    agent, rng = make_agent(env), np.random.default_rng(0)
    states, arrival_vectors = agent.rows(initial_states(env, 4)), agent.arrival_vectors(rng)
    feasible = agent._feasible(agent.tensors(states)).numpy()
    present = np.array([agent._selected_action(state.numpy()) for state in agent.tensors(states)])
    policy, value = agent.compiled(agent.policy_network), agent.compiled(random_value_network(env))
    # The first output is that of all sample paths, and each of the others leaves out one of four groups of them.
    outputs = (value.outputs * rng.normal(1, 0.1, size=(5, 1))).astype(np.float32)
    outputs *= rng.normal(1, 0.1, size=outputs.shape).astype(np.float32)
    constants = rng.normal(size=5).astype(np.float32)
    G, *others = (costs_to_go(states, feasible, arrival_vectors, policy,
                              value._replace(outputs=outputs[k:k + 1], constants=constants[k:k + 1]), agent.problem)
                  for k in range(5))
    differences = np.array([other - other[np.arange(4), present][:, None] for other in others])
    expected = np.where(feasible, G + 2 * np.sqrt(3 * differences.var(axis=0)), 0)
    found = upper_costs_to_go(states, feasible, present, arrival_vectors, policy,
                              value._replace(outputs=outputs, constants=constants), agent.problem, 2.0)
    np.testing.assert_allclose(found, expected, rtol=1e-4, atol=1e-2)
    np.testing.assert_allclose(found[np.arange(4), present], G[np.arange(4), present], rtol=1e-6)
    assert np.any(found > 1.001 * G)


def test_action_values_and_their_gradient_are_those_of_equation_1(env):
    agent = make_agent(env)
    arrivals = env.arrival_generator.rvs(40, np.random.default_rng(0)).astype(np.int16)
    rows = simulated_paths(agent.rows(initial_states(env, 4)), np.arange(0, 41, 10), arrivals,
                           agent.compiled(agent.policy_network), agent.problem)[0]
    states = agent.tensors(rows)
    feasible = agent._feasible(states)
    n, actions = torch.nonzero(feasible[:, :-1], as_tuple=True)
    next_states, costs = agent._book(states[n], actions)
    _, overtime, _ = states.split(agent.state_sizes, dim=1)
    _, next_overtime, _ = next_states.split(agent.state_sizes, dim=1)
    assert (overtime > 0).any() and (next_overtime > overtime[n]).any()
    expected = torch.zeros(feasible.shape)
    expected[n, actions] = costs.float() + agent.policy_network(next_states)[:, 0]
    expected[:, -1] = (states[:, -env.num_types:] @ agent.postponing_costs).float() + agent.policy_network(states)[:, 1]
    found = agent.action_values(agent.policy_network, rows, feasible)
    np.testing.assert_allclose(found.detach(), expected.detach(), rtol=1e-5, atol=1e-2)
    slopes = torch.from_numpy(np.random.default_rng(1).normal(size=feasible.shape).astype(np.float32))
    for part, expected_part in zip(*(torch.autograd.grad((slopes * values).sum(), agent.policy_network.parameters())
                                     for values in (found, expected))):
        np.testing.assert_allclose(part, expected_part, atol=1e-4 * float(expected_part.abs().max()))


def test_solve_with_value_coefficients_selects_the_lowest_cost_to_go(env):
    greedy = make_agent(env)
    agent = AtomicValueAgent(env, env.discount_factor, NETWORK_SPEC, network_coefficients(greedy.policy_network),
                             network_coefficients(random_value_network(env)))
    changed = 0
    for state in initial_states(env, 8):
        cost, (decision, _), _ = agent.solve(component_states(agent, state), 1)
        changed += not np.array_equal(decision, greedy.solve(component_states(agent, state), 1)[1][0])
        selected, total = np.zeros_like(decision), 0.0
        while True:
            feasible = np.flatnonzero(agent._feasible(state[None])[0].numpy())
            costs = feasible_costs_to_go(greedy, random_value_network(env), agent.rows(state[None]),
                                         agent.look_ahead[0])[0]
            action = feasible[costs[feasible].argmin()]
            if action == agent.end_of_period_action:
                break
            selected[divmod(action, env.num_types)] += 1
            after, atomic_cost = agent._book(state[None], torch.tensor([action]))
            state, total = after[0], total + float(atomic_cost)
        np.testing.assert_array_equal(decision, selected)
        np.testing.assert_allclose(cost, total + float(agent.postponing_costs @ state[-env.num_types:]))
    assert changed


def test_policy_coefficients_rebuild_the_same_policy(env):
    agent = make_agent(env)
    rebuilt = AtomicValueAgent(env, env.discount_factor, NETWORK_SPEC, network_coefficients(agent.policy_network))
    for state in initial_states(env, 6):
        found, expected = (a.solve(component_states(agent, state), 1) for a in (rebuilt, agent))
        assert found[0] == expected[0]
        np.testing.assert_array_equal(found[1][0], expected[1][0])


def test_rows_reject_overtime_below_the_regular_capacity(env):
    agent = make_agent(env)
    state = torch.zeros((1, 2 * env.planning_horizon + env.num_types), dtype=torch.float64)
    state[0, env.planning_horizon] = 1.0
    with pytest.raises(ValueError, match="regular capacity"):
        agent.rows(state)


@pytest.mark.parametrize("spec", [{"hidden_sizes": [8, 8], "activation": "relu"}, {"hidden_sizes": [8]},
                                  {"hidden_sizes": [], "activation": "relu"}])
def test_agent_rejects_a_network_that_the_simulation_does_not_support(env, spec):
    with pytest.raises(ValueError, match="one hidden layer"):
        AtomicValueAgent(env, env.discount_factor, spec)
