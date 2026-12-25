import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

torch = pytest.importorskip("torch")

from decision_maker.atomic_value_agent import AtomicValueAgent
from decision_maker.greedy_simulation import (POLICY, adam_step, coefficient_gradients, compared_actions, costs_to_go,
                                              difference_loss, finish_period, mean_after, next_value,
                                              next_value_differences, one_period_errors, selection_loss,
                                              simulated_branches, simulated_paths, simulated_periods, states_after,
                                              units_at)
from experiments import get_config_by_type
from metaheuristic_algorithm.ppo_solver import network_coefficients

NETWORK_SPEC = {"hidden_sizes": [16], "activation": "relu"}


@pytest.fixture(params=["toy64", "ejor"])
def env(request):
    return get_config_by_type(request.param).env


def initial_states(env, size):
    env.reset_random_seeds()
    return torch.from_numpy(np.array([np.concatenate(env.generate_initial_state()) for _ in range(size)], dtype=float))


def make_agent(env, seed=0, with_value=False, linear=False, **changes):
    """An agent with random coefficients. Standardized inputs, and values as large as the costs of a few patients, let
    the policy book on many days and end periods with patients left. linear: every unit of V_theta is above 0."""
    agent = AtomicValueAgent(env, env.discount_factor, NETWORK_SPEC, seed=seed)
    for network in (agent.policy_network, agent.value_network):
        network.standardize(initial_states(env, 32))
        with torch.no_grad():
            network[2].weight *= 20 * env.booking_window_size
    if linear:
        with torch.no_grad():
            agent.value_network[0].bias += 1000
    return AtomicValueAgent(env, env.discount_factor, NETWORK_SPEC, network_coefficients(agent.policy_network),
                            network_coefficients(agent.value_network) if with_value else None, seed=seed, **changes)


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
    return np.array(costs), torch.stack(states) if states else state[None][:0]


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
    first_states, last_states, bookings, costs = simulated_paths(agent.rows(states), borders, arrivals, *agent.policy,
                                                                 agent.problem)
    for state, begin, last in zip(states, borders, borders[1:]):
        expected_costs, expected_states = periods_of_solve(agent, state, arrivals[begin:last])
        expected_states = torch.cat([state[None], expected_states[:-1]])
        np.testing.assert_allclose(costs[begin:last], expected_costs, rtol=1e-6)
        np.testing.assert_array_equal(agent.tensors(first_states[begin:last]).numpy(), expected_states.numpy())
        expected = [states_of_period(agent, first) for first in expected_states]
        assert list(bookings[begin:last]) == [len(states) - 1 for states in expected]
        np.testing.assert_array_equal(agent.tensors(last_states[begin:last]).numpy(),
                                      torch.stack([states[-1] for states in expected]).numpy())
    for found, expected in zip(simulated_periods(first_states, *agent.policy, agent.problem), (last_states, costs)):
        np.testing.assert_array_equal(found, expected)
    np.testing.assert_allclose(
        agent.path_costs(agent.policy, (agent.rows(states), borders, arrivals, np.arange(1.0, 22.0))),
        [np.sum(np.arange(begin + 1, last + 1) * costs[begin:last]) for begin, last in zip(borders, borders[1:])])


def test_the_two_branches_follow_the_policy_until_they_meet(env):
    agent = make_agent(env)
    borders = np.array([0, 40, 78, 79, 80, 104])
    arrivals = env.arrival_generator.rvs(104, np.random.default_rng(0)).astype(np.int16)
    likelihood_ratios = 1.1 ** np.arange(104)
    states = agent.rows(initial_states(env, 5))
    actions = np.array([np.flatnonzero(feasible)[-2] for feasible in agent._feasible(agent.tensors(states)).numpy()])
    actions[::2] = agent.end_of_period_action
    number, first_states, last_states, costs, totals, G = simulated_branches(
        states, actions, borders, arrivals, likelihood_ratios, *agent.policy, agent.problem)
    counts = []
    for n, state in enumerate(agent.tensors(states)):
        periods = slice(borders[n], borders[n + 1])
        own_costs, own_states = periods_of_solve(agent, state, arrivals[periods])
        if actions[n] == agent.end_of_period_action:
            first_cost = float(agent.postponing_costs @ state[-env.num_types:])
            following = agent._next_period_states(state[None])[0]
            following[-env.num_types:] += torch.from_numpy(arrivals[borders[n]])
            later_costs, later_states = periods_of_solve(agent, following, arrivals[periods][1:])
            differences = np.append(first_cost, later_costs) - own_costs
            branch_states = torch.cat([following[None], later_states])
        else:
            following, first_cost = (part[0] for part in agent._book(state[None], torch.tensor([actions[n]])))
            differences, branch_states = periods_of_solve(agent, following, arrivals[periods])
            differences[0] += float(first_cost)
            differences = differences - own_costs
        met = [torch.equal(*pair) for pair in zip(branch_states[:-1], own_states[:-1])]
        counts.append(met.index(True) if any(met) else len(met))
        rows = np.arange(borders[n] + 1, borders[n] + 1 + counts[-1])
        remaining = np.cumsum((likelihood_ratios[periods] * differences)[::-1])[::-1] / likelihood_ratios[periods]
        np.testing.assert_array_equal(np.flatnonzero(number == n), rows)
        for branch, expected in enumerate((branch_states, own_states)):
            np.testing.assert_array_equal(agent.tensors(first_states[rows, branch]).numpy(),
                                          expected[:counts[-1]].numpy())
            for first, last in zip(expected, agent.tensors(last_states[rows, branch])):
                np.testing.assert_array_equal(last.numpy(), states_of_period(agent, first)[-1].numpy())
        np.testing.assert_allclose(costs[rows], differences[1:counts[-1] + 1], atol=1e-3)
        np.testing.assert_allclose(G[n], remaining[0], rtol=1e-5, atol=1e-3)
        np.testing.assert_allclose(totals[rows], remaining[1:counts[-1] + 1], atol=1e-2)
    assert np.sum(number >= 0) == sum(counts) and any(0 < count < 37 for count in counts)


def test_states_after_atomic_actions(env):
    agent = make_agent(env)
    state = initial_states(env, 5)[4]
    path = states_of_period(agent, state)
    rows = np.repeat(agent.rows(state[None]), len(path), axis=0)
    after = states_after(rows, np.arange(len(path)), agent.policy[0], agent.problem)
    np.testing.assert_array_equal(agent.tensors(after).numpy(), torch.stack(path).numpy())


def feasible_actions(agent, states):
    """The feasible atomic actions of every row in the first columns, and -1 after them."""
    feasible = agent._feasible(agent.tensors(states)).numpy()
    actions = np.argsort(~feasible, axis=1, kind='stable')
    return np.where(np.take_along_axis(feasible, actions, axis=1), actions, -1).astype(np.int16)


def mean_after_arrivals(agent, states):
    """The discounted mean of V_theta, without its constant, over the arrivals after every state at the end of a
    period, from the definition."""
    sampled = torch.from_numpy(agent.sampled_arrivals).double()
    next_states = agent._next_period_states(states)[:, None].repeat(1, len(sampled), 1)
    next_states[:, :, -agent.env.num_types:] += sampled
    with torch.no_grad():
        values = agent.value_network(next_states)[:, :, 0].double().mean(dim=1) - state_constant(agent)
    return agent.discount_factor * values.numpy()


def state_constant(agent):
    return float(agent.value_network.unit_cost * agent.value_network[2].bias.detach())


def fine_next_value(agent):
    """The NextValue of V_theta in so many cells that only rounding errors are left."""
    return next_value(agent.compiled(agent.value_network), agent.sampled_arrivals, agent.problem, 5000)


def test_the_next_value_is_the_mean_of_the_value_network_over_the_arrivals(env):
    agent = make_agent(env, with_value=True)
    states, value = initial_states(env, 8), fine_next_value(agent)
    found = [mean_after(units_at(row, value, agent.problem), value) for row in agent.rows(states)]
    expected = mean_after_arrivals(agent, states)
    np.testing.assert_allclose(found, expected, atol=1e-4 * np.abs(expected).max())


def total_cost(agent, before, decision):
    """The cost of a decision of a period plus the mean of V_theta after it, from the definitions. Infinite if it is not
    feasible."""
    env, horizon = agent.env, agent.env.planning_horizon
    booked = (before[:horizon] + before[horizon:2 * horizon]).numpy()
    after = booked + np.asarray(env.booking_mapping_matrix) @ decision[:-1].reshape(-1)
    if (after > env.regular_capacity + env.overtime_capacity).any() or (decision < 0).any():
        return np.inf
    above, above_before = (np.maximum(slots - env.regular_capacity, 0) for slots in (after, booked))
    state = torch.from_numpy(np.concatenate([after - above, above, decision[-1]]))[None]
    return (np.sum(decision[:-1] * np.asarray(env.waiting_cost_coeffs)) + decision[-1] @ env.postponing_cost_coeffs
            + np.asarray(env.overtime_cost_coeffs) @ (above - above_before) + mean_after_arrivals(agent, state)[0])


def single_changes(decision):
    """The decisions in which one patient has another day."""
    for old, i in np.argwhere(decision > 0):
        for new in range(len(decision) - 1):
            if new != old:
                changed = decision.copy()
                changed[old, i] -= 1
                changed[new, i] += 1
                yield changed


def test_the_policy_changes_the_greedy_decision_as_long_as_one_or_two_patients_lower_the_cost(env):
    """With a V_theta that is linear in the state, the reduced costs are exact, so nothing is overlooked, and a few
    arrival vectors are enough."""
    agent, changed = make_agent(env, with_value=True, linear=True, arrival_sample_number=8), 0
    greedy = agent.compiled_policy(False)
    for before in initial_states(env, 6):
        row = agent.rows(before[None])[0]
        first = finish_period(row.astype(np.float32), POLICY, *greedy, agent.problem)[2]
        after = row.astype(np.float32)
        cost, _, decision = finish_period(after, POLICY, *agent.policy, agent.problem)
        lowest = total_cost(agent, before, decision)
        np.testing.assert_array_equal(decision.sum(axis=0), before[-env.num_types:].numpy())
        np.testing.assert_array_equal(after[-env.num_types:], decision[-1])
        np.testing.assert_allclose(cost + mean_after(units_at(after, agent.policy[1], agent.problem), agent.policy[1]),
                                   lowest, rtol=1e-4)
        assert lowest <= total_cost(agent, before, first) + 0.1 and (decision[-1] <= first[-1]).all()
        changed += not np.array_equal(decision, first)
        for single in single_changes(decision):
            assert total_cost(agent, before, single) > lowest - 0.1
            pairs = [total_cost(agent, before, pair) for pair in single_changes(single)]
            assert min(pairs, default=np.inf) > lowest - 0.1
    assert changed


def test_a_given_atomic_action_and_the_bookings_of_the_state_stay(env):
    agent = make_agent(env, with_value=True)
    for row in agent.rows(initial_states(env, 6)):
        waiting = row[-env.num_types:]
        state = row.astype(np.float32)
        cost, _, decision = finish_period(state, agent.end_of_period_action, *agent.policy, agent.problem)
        assert decision[:-1].sum() == 0 and cost == pytest.approx(waiting @ np.asarray(env.postponing_cost_coeffs))
        for action in np.flatnonzero(agent.feasible_bookings(row[None])[0]):
            state = row.astype(np.float32)
            decision = finish_period(state, action, *agent.policy, agent.problem)[2]
            assert decision.reshape(-1)[action] >= 1
            np.testing.assert_array_equal(decision.sum(axis=0), waiting)


def feasible_costs_to_go(agent, states):
    """Equation (2) for every feasible atomic action of the rows, and infinity for the others."""
    actions = feasible_actions(agent, states)
    values = costs_to_go(states, actions, *agent.policy, agent.problem)
    assert np.isinf(values[actions < 0]).all()
    found, (rows, places) = np.full(actions.shape, np.inf), np.nonzero(actions >= 0)
    found[rows, actions[rows, places]] = values[rows, places]
    return found


def test_costs_to_go_add_the_expected_value_at_the_next_period_to_the_cost_of_the_period(env):
    agent, greedy = make_agent(env, with_value=True), make_agent(env)
    agent.policy = agent.policy[0], fine_next_value(agent)
    states = initial_states(env, 4)
    feasible = agent._feasible(states).numpy()
    costs = np.full(feasible.shape, np.inf)
    for n, action in np.argwhere(feasible):
        state, cost = states[n], 0.0
        if action != agent.end_of_period_action:
            state, cost = (part[0] for part in agent._book(state[None], torch.tensor([action])))
            path = states_of_period(greedy, state)
            cost, state = float(cost) + periods_of_solve(greedy, state, np.zeros((1, env.num_types)))[0][0], path[-1]
        else:
            cost = float(agent.postponing_costs @ state[-env.num_types:])
        costs[n, action] = cost + mean_after_arrivals(agent, state[None])[0]
    found = feasible_costs_to_go(agent, agent.rows(states))
    np.testing.assert_allclose(found, costs, rtol=1e-3, atol=1e-1)


def assert_same_loss_and_gradient(agent, network, found, expected_loss):
    """found: a compiled loss and its gradient. expected_loss: the same loss from the network itself."""
    loss, *gradients = found
    assert loss == pytest.approx(float(expected_loss), rel=1e-4)
    weights, bias, outputs, constants = torch.autograd.grad(expected_loss, network.parameters())
    rows, found_constants = coefficient_gradients(*gradients, *agent.standardization(network),
                                                  agent.env.planning_horizon)
    for part, expected in ((rows[0], bias), (rows[1:-len(outputs)], weights.T), (rows[-len(outputs):], outputs),
                           (found_constants, constants)):
        np.testing.assert_allclose(part, expected, atol=1e-4 * float(expected.abs().max()))


def test_the_selection_loss_and_its_gradient_are_those_of_equation_4(env):
    agent = make_agent(env)
    arrivals = env.arrival_generator.rvs(40, np.random.default_rng(0)).astype(np.int16)
    rows = simulated_paths(agent.rows(initial_states(env, 4)), np.arange(0, 41, 10), arrivals, *agent.policy,
                           agent.problem)[0]
    states = agent.tensors(rows)
    feasible = agent._feasible(states)
    n, actions = torch.nonzero(feasible[:, :-1], as_tuple=True)
    next_states, costs = agent._book(states[n], actions)
    _, overtime, _ = states.split(agent.state_sizes, dim=1)
    _, next_overtime, _ = next_states.split(agent.state_sizes, dim=1)
    assert (overtime > 0).any() and (next_overtime > overtime[n]).any()
    Q = torch.full(feasible.shape, torch.inf)
    Q[n, actions] = costs.float() + agent.policy_network(next_states)[:, 0]
    Q[:, -1] = (states[:, -env.num_types:] @ agent.postponing_costs).float() + agent.policy_network(states)[:, 1]
    actions = torch.from_numpy(feasible_actions(agent, rows))
    Q = Q.gather(1, actions.long().clamp(min=0))
    G = Q.detach() + 1000 * torch.from_numpy(np.random.default_rng(1).normal(size=Q.shape).astype(np.float32))
    G[actions < 0] = torch.inf

    margins = (2 * Q - G).masked_fill(actions < 0, torch.inf)
    losses = margins.gather(1, G.argmin(dim=1, keepdim=True))[:, 0] - margins.min(dim=1).values
    selected = Q.masked_fill(actions < 0, torch.inf).argmin(dim=1, keepdim=True)
    assert (losses >= G.gather(1, selected)[:, 0] - G.min(dim=1).values - 1e-2).all() and (losses > 0).sum() > 10
    found = selection_loss(rows, actions.numpy(), G.numpy(), agent.compiled(agent.policy_network), agent.problem, 2)
    assert_same_loss_and_gradient(agent, agent.policy_network, found, losses.mean())


def test_compared_actions_are_the_one_of_the_policy_and_others_drawn_by_their_place(env):
    agent = make_agent(env)
    states, network = agent.rows(initial_states(env, 6)), agent.compiled(agent.policy_network)
    for number in (3, 1000):
        for state, row in zip(states, compared_actions(states, number, np.arange(6), network, agent.problem)):
            values = enumerated_action_values(agent, agent.tensors(state))
            compared = row[:min(number + 1, len(values))]
            assert compared[0] == min(values, key=values.get)
            assert len(set(compared)) == len(compared) and set(compared) <= set(values)
            assert (row[len(compared):] == -1).all()
    places, draws = 1 / np.arange(1, len(values)), 20000
    drawn = compared_actions(np.repeat(states[-1:], draws, axis=0), 1, np.arange(draws), network, agent.problem)[:, 1]
    frequencies = [np.mean(drawn == action) for action in sorted(values, key=values.get)[1:]]
    np.testing.assert_allclose(frequencies, places / places.sum(), atol=4 * (0.25 / draws) ** 0.5)


def test_solve_with_value_coefficients_selects_the_best_first_atomic_action_and_what_the_policy_does_after_it(env):
    agent, changed = make_agent(env, with_value=True), 0
    agent.policy = agent.policy[0], fine_next_value(agent)
    for state in initial_states(env, 6):
        row, costs = agent.rows(state[None])[0], {}
        for action in [POLICY, *(a for a in feasible_actions(agent, row[None])[0] if a >= 0)]:
            _, _, decision = finish_period(row.astype(np.float32), action, *agent.policy, agent.problem)
            costs[action] = total_cost(agent, state, decision)
        cost, (bookings, _), _ = agent.solve(component_states(agent, state), 1)
        waiting = state[-env.num_types:].numpy() - bookings.sum(axis=0)
        selected = total_cost(agent, state, np.vstack([bookings, waiting]))
        assert selected == pytest.approx(min(costs.values()), rel=1e-3, abs=0.1)
        changed += selected < costs[POLICY] - 1
        ends = agent.rows(state[None])[0].astype(np.float32)
        ends[:env.planning_horizon] += np.asarray(env.booking_mapping_matrix) @ bookings.reshape(-1)
        ends[-env.num_types:] = waiting
        assert cost + mean_after(units_at(ends, agent.policy[1], agent.problem), agent.policy[1]) == pytest.approx(
            selected, rel=1e-3, abs=0.1)
    assert changed or len(costs) < 10


def pairs_of_paths(agent):
    """The first and the last states and the costs of 40 periods of the policy with and without V_theta."""
    env = agent.env
    arrivals = env.arrival_generator.rvs(40, np.random.default_rng(0)).astype(np.int16)
    scenarios = agent.rows(initial_states(env, 4)), np.arange(0, 41, 10), arrivals
    return [simulated_paths(*scenarios, *agent.compiled_policy(with_value), agent.problem) for with_value in (1, 0)]


@pytest.mark.parametrize('weighted', [False, True])
def test_the_difference_loss_and_its_gradient_are_those_of_the_value_network(env, weighted):
    agent, rng = make_agent(env, with_value=True), np.random.default_rng(1)
    (states, *_), (others, *_) = pairs_of_paths(agent)
    values = [agent.value_network(agent.tensors(rows))[:, 0].double() for rows in (states, others)]
    differences = values[0] - values[1]
    targets = differences.detach().numpy() + float(differences.abs().mean()) * rng.normal(size=len(states))
    weights = rng.random(len(states)) if weighted else None
    errors = differences - torch.from_numpy(targets)
    expected = (torch.from_numpy(weights) * errors ** 2).mean() if weighted else errors.abs().mean()
    found = difference_loss(states, others, targets, weights, agent.compiled(agent.value_network), agent.problem, 2)
    assert (states != others).any()
    assert_same_loss_and_gradient(agent, agent.value_network, found, expected)


def test_coefficients_are_a_copy_that_is_put_back_by_load(env):
    agent = make_agent(env, with_value=True)
    for network in (agent.policy_network, agent.value_network):
        before, coefficients = agent.compiled(network), agent.coefficients(network)
        for part in coefficients:
            part *= 2
        changed = agent.compiled(network, coefficients)
        for part, expected in zip(agent.compiled(network), before):
            np.testing.assert_array_equal(part, expected)
        agent.load(network, *coefficients)
        for part, expected in zip(agent.compiled(network), changed):
            np.testing.assert_array_equal(part, expected)
        np.testing.assert_allclose(changed.weights, 2 * before.weights, rtol=1e-6)


def test_the_steps_of_adam_are_those_of_torch():
    rng = np.random.default_rng(0)
    values = rng.normal(size=(3, 5)).astype(np.float32)
    first, second = np.zeros((2, 3, 5), np.float32)
    expected = torch.from_numpy(values.copy())
    optimizer = torch.optim.Adam([expected], lr=0.01)
    for step in range(1, 21):
        gradient = rng.normal(size=(3, 5)).astype(np.float32)
        expected.grad = torch.from_numpy(gradient.copy())
        optimizer.step()
        adam_step(values, gradient, first, second, step, 0.01)
    np.testing.assert_allclose(values, expected, rtol=1e-4)


def test_the_next_value_differences_are_those_of_the_mean_over_the_arrival_vectors(env):
    agent = make_agent(env, with_value=True)
    (_, last_states, *_), (_, others, *_) = pairs_of_paths(agent)
    vectors = agent.sampled_arrivals[:16]
    found = next_value_differences(last_states, others, vectors, agent.compiled(agent.value_network), agent.problem)
    agent.sampled_arrivals = vectors
    expected = [mean_after_arrivals(agent, agent.tensors(rows).double()) for rows in (last_states, others)]
    np.testing.assert_allclose(found, expected[0] - expected[1], atol=1e-4 * np.abs(expected[0]).max())


def test_the_one_period_errors_are_those_of_the_value_network(env):
    agent = make_agent(env, with_value=True)
    first_states, last_states, _, costs = pairs_of_paths(agent)[0]
    found = one_period_errors(first_states, last_states, costs, agent.compiled(agent.value_network),
                              fine_next_value(agent), agent.problem)
    with torch.no_grad():
        values = agent.value_network(agent.tensors(first_states))[:, 0].numpy() - state_constant(agent)
    later = mean_after_arrivals(agent, agent.tensors(last_states).double())
    np.testing.assert_allclose(found, costs + later - values, atol=1e-3 * np.abs(values).max())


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
