import os
import sys

import numba
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

torch = pytest.importorskip("torch")

from decision_maker.atomic_value_agent import AtomicValueAgent
from decision_maker.greedy_simulation import (booking_values, difference_gradient, finish_period, gradient_step,
                                              greedy_decision, mean_after, new_pairs, next_value, one_period_errors,
                                              other_action, simulated_branches, simulated_paths, simulated_periods,
                                              take, units_at)
from experiments import get_config_by_type
from metaheuristic_algorithm.ppo_solver import network_coefficients

NETWORK_SPEC = {"hidden_sizes": [16], "activation": "relu"}


@pytest.fixture(params=["toy64", "ejor"])
def env(request):
    return get_config_by_type(request.param).env


def initial_states(env, size):
    env.reset_random_seeds()
    return torch.from_numpy(np.array([np.concatenate(env.generate_initial_state()) for _ in range(size)], dtype=float))


def make_agent(env, seed=0, scale=20, linear=False, **changes):
    """An agent with random coefficients. Standardized inputs, and values as large as the costs of a few patients, let
    the policy book on many days and, with a larger scale, end periods with patients left. linear: every unit of
    V_theta is above 0."""
    agent = AtomicValueAgent(env, env.discount_factor, NETWORK_SPEC, seed=seed)
    agent.value_network.standardize(initial_states(env, 32))
    with torch.no_grad():
        agent.value_network[2].weight *= scale * env.booking_window_size
        if linear:
            agent.value_network[0].bias += 1000
    return AtomicValueAgent(env, env.discount_factor, NETWORK_SPEC, network_coefficients(agent.value_network),
                            seed=seed, **changes)


def component_states(agent, state):
    return tuple(part.numpy() for part in state.split(agent.state_sizes))


def state_constant(agent):
    return float(agent.value_network.unit_cost * agent.value_network[2].bias.detach())


def values_without_constant(agent, states):
    with torch.no_grad():
        return agent.value_network(states)[..., 0].double().numpy() - state_constant(agent)


def mean_after_arrivals(agent, states):
    """The discounted mean of V_theta, without its constant, over the arrivals after every state at the end of a
    period, from the definition."""
    next_states = agent._next_period_states(states)[:, None].repeat(1, len(agent.sampled_arrivals), 1)
    next_states[:, :, -agent.env.num_types:] += torch.from_numpy(agent.sampled_arrivals).double()
    return agent.discount_factor * values_without_constant(agent, next_states).mean(axis=1)


def fine_policy(agent):
    """The policy with a NextValue in so many cells that only rounding errors are left."""
    return agent.policy[0], next_value(agent.compiled(), agent.sampled_arrivals, agent.problem, 5000)


def enumerated_booking_values(agent, state):
    """The atomic cost plus V_theta after it for every feasible booking, from the definitions."""
    env, values = agent.env, {}
    regular, overtime, waiting = component_states(agent, state)
    booked = regular + overtime
    for action in range(agent.end_of_period_action):
        day, i = divmod(action, env.num_types)
        after = booked + np.asarray(env.booking_mapping_matrix)[:, action]
        if waiting[i] >= 1 and np.all(after <= env.regular_capacity + env.overtime_capacity):
            above, above_before = (np.maximum(slots - env.regular_capacity, 0) for slots in (after, booked))
            patients = waiting - (np.arange(env.num_types) == i)
            row = torch.from_numpy(np.concatenate([after - above, above, patients]))
            values[action] = (np.asarray(env.waiting_cost_coeffs)[day, i] + np.asarray(env.overtime_cost_coeffs)
                              @ (above - above_before) + values_without_constant(agent, row))
    return values


def book(agent, state, action):
    """The state after a booking and its cost."""
    after, cost = agent._book(state[None], torch.tensor([action]))
    return after[0], float(cost[0])


def greedy_way(agent, state):
    """The atomic actions of the greedy bookings from a state until nobody can be booked and the states on the way."""
    actions, states = [], [state]
    while values := enumerated_booking_values(agent, states[-1]):
        actions.append(min(values, key=values.get))
        states.append(book(agent, states[-1], actions[-1])[0])
    return actions, states


def decision_of(agent, actions, waiting):
    bookings = np.bincount(np.array(actions, int), minlength=agent.end_of_period_action)
    return np.vstack([bookings.reshape(-1, agent.env.num_types), waiting])


def cost_and_end(agent, before, decision):
    """The cost of a decision of a period and the state after it, from the definitions. An infinite cost if it is not
    feasible."""
    env = agent.env
    regular, overtime, _ = component_states(agent, before)
    booked = regular + overtime
    after = booked + np.asarray(env.booking_mapping_matrix) @ decision[:-1].reshape(-1)
    above, above_before = (np.maximum(slots - env.regular_capacity, 0) for slots in (after, booked))
    cost = (np.sum(decision[:-1] * np.asarray(env.waiting_cost_coeffs)) + decision[-1] @ env.postponing_cost_coeffs
            + np.asarray(env.overtime_cost_coeffs) @ (above - above_before))
    feasible = (after <= env.regular_capacity + env.overtime_capacity).all() and (decision >= 0).all()
    return cost if feasible else np.inf, torch.from_numpy(np.concatenate([after - above, above, decision[-1]]))


def total_cost(agent, before, decision):
    """The cost of a decision plus the mean of V_theta after it."""
    cost, after = cost_and_end(agent, before, decision)
    return cost + mean_after_arrivals(agent, after[None])[0]


def next_period(agent, last, new):
    """The first state of the period that follows a state at the end of a period, with its new patients."""
    state = agent._next_period_states(last[None])[0]
    state[-len(new):] += torch.from_numpy(new)
    return state


def policy_periods(agent, state, arrivals):
    """The first and the last states and the costs of the periods of the policy, one period after the other."""
    periods = []
    for new in arrivals:
        decision = finish_period(agent.rows(state[None])[0].astype(np.float32), *agent.policy, agent.problem)[1]
        cost, last = cost_and_end(agent, state, decision)
        periods.append((state, last, cost))
        state = next_period(agent, last, new)
    return periods


def test_booking_values_are_those_of_the_definitions(env):
    agent = make_agent(env)
    for state in initial_states(env, 6):
        row, expected = agent.rows(state[None])[0].astype(np.float32), np.full(agent.end_of_period_action, np.inf)
        for action, value in enumerated_booking_values(agent, state).items():
            expected[action] = value
        found = booking_values(row, units_at(row, agent.policy[0], agent.problem), agent.policy[0], agent.problem)
        np.testing.assert_allclose(found, expected, rtol=1e-4, atol=1e-2)


def test_an_atomic_action_changes_the_state_and_costs_what_the_definitions_say(env):
    agent = make_agent(env)
    for state in initial_states(env, 4):
        row = agent.rows(state[None])[0].astype(np.float32)
        assert take(row, agent.end_of_period_action, agent.problem) == pytest.approx(
            float(agent.postponing_costs @ state[-env.num_types:]))
        np.testing.assert_array_equal(row, agent.rows(state[None])[0])
        for action in enumerated_booking_values(agent, state):
            changed, (after, cost) = row.copy(), book(agent, state, action)
            assert take(changed, action, agent.problem) == pytest.approx(cost, rel=1e-5)
            np.testing.assert_array_equal(changed, agent.rows(after[None])[0])


def test_the_greedy_decision_ends_the_period_after_the_cheapest_booking(env):
    agent, numbers = make_agent(env, scale=400), []
    for state in initial_states(env, 6):
        actions, way = greedy_way(agent, state)
        decisions = [decision_of(agent, actions[:k], after[-env.num_types:]) for k, after in enumerate(way)]
        totals = [total_cost(agent, state, decision) for decision in decisions]
        row = agent.rows(state[None])[0].astype(np.float32)
        found = greedy_decision(row, *fine_policy(agent), agent.problem)
        assert total_cost(agent, state, found) == pytest.approx(min(totals), rel=1e-5)
        assert any(np.array_equal(found, decision) for decision in decisions)
        np.testing.assert_array_equal(row, agent.rows(cost_and_end(agent, state, found)[1][None])[0])
        numbers.append((int(found[:-1].sum()), len(actions)))
    assert any(0 < number < most for number, most in numbers)


def test_the_next_value_is_the_mean_of_the_value_network_over_the_arrivals(env):
    agent = make_agent(env)
    states, value = initial_states(env, 8), fine_policy(agent)[1]
    found = [mean_after(units_at(row, value, agent.problem), value) for row in agent.rows(states)]
    expected = mean_after_arrivals(agent, states)
    np.testing.assert_allclose(found, expected, atol=1e-4 * np.abs(expected).max())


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
    agent, changed = make_agent(env, linear=True, arrival_sample_number=8), 0
    for before in initial_states(env, 6):
        row = agent.rows(before[None])[0]
        first = greedy_decision(row.astype(np.float32), *agent.policy, agent.problem)
        after = row.astype(np.float32)
        cost, decision = finish_period(after, *agent.policy, agent.problem)
        lowest = total_cost(agent, before, decision)
        assert cost == pytest.approx(cost_and_end(agent, before, decision)[0])
        np.testing.assert_array_equal(decision.sum(axis=0), before[-env.num_types:].numpy())
        np.testing.assert_array_equal(after, agent.rows(cost_and_end(agent, before, decision)[1][None])[0])
        assert lowest <= total_cost(agent, before, first) + 0.1 and (decision[-1] <= first[-1]).all()
        changed += not np.array_equal(decision, first)
        for single in single_changes(decision):
            assert total_cost(agent, before, single) > lowest - 0.1
            pairs = [total_cost(agent, before, pair) for pair in single_changes(single)]
            assert min(pairs, default=np.inf) > lowest - 0.1
    assert changed


def test_simulated_paths_are_those_of_the_policy_one_period_after_the_other(env):
    agent = make_agent(env)
    states, borders = initial_states(env, 6), np.array([0, 1, 3, 6, 10, 15, 21])
    arrivals = env.arrival_generator.rvs(21, np.random.default_rng(0)).astype(np.int16)
    first_states, last_states, costs = simulated_paths(agent.rows(states), borders, arrivals, *agent.policy,
                                                       agent.problem)
    for state, begin, last in zip(states, borders, borders[1:]):
        starts, ends, expected_costs = zip(*policy_periods(agent, state, arrivals[begin:last]))
        np.testing.assert_array_equal(agent.tensors(first_states[begin:last]).numpy(), torch.stack(starts).numpy())
        np.testing.assert_array_equal(agent.tensors(last_states[begin:last]).numpy(), torch.stack(ends).numpy())
        np.testing.assert_allclose(costs[begin:last], expected_costs, rtol=1e-6)
    for found, expected in zip(simulated_periods(first_states, *agent.policy, agent.problem), (last_states, costs)):
        np.testing.assert_array_equal(found, expected)
    np.testing.assert_allclose(
        agent.path_costs(agent.policy, (agent.rows(states), borders, arrivals, np.arange(1.0, 22.0))),
        [np.sum(np.arange(begin + 1, last + 1) * costs[begin:last]) for begin, last in zip(borders, borders[1:])])


def seeded_other_action(seed, *arguments):
    np.random.seed(seed)
    return other_action(*arguments)


seeded_other_action = numba.njit(seeded_other_action)


def test_another_atomic_action_is_drawn_by_its_rank_and_the_end_of_the_period_is_the_first(env):
    agent, ended = make_agent(env), []
    for state in initial_states(env, 6):
        row, values = agent.rows(state[None])[0].astype(np.float32), enumerated_booking_values(agent, state)
        booked = finish_period(row.copy(), *agent.policy, agent.problem)[1][:-1].ravel()
        ended.append(not booked.any())
        others = [agent.end_of_period_action][ended[-1]:] + [a for a in sorted(values, key=values.get) if not booked[a]]
        drawn = np.array([seeded_other_action(seed, row, *agent.policy, agent.problem) for seed in range(2000)])
        places = 1 / np.arange(1, 1 + len(others))
        frequencies = [np.mean(drawn == action) for action in others]
        assert set(drawn) <= set(others)
        np.testing.assert_allclose(frequencies, places / places.sum(), atol=4 * (0.25 / len(drawn)) ** 0.5)
    assert not all(ended)


def drawn_for_a_pair(seed, arrival_number, *arguments):
    np.random.seed(seed)
    return (np.random.randint(arrival_number), np.random.randint(arrival_number), np.random.random(),
            other_action(*arguments))


drawn_for_a_pair = numba.njit(drawn_for_a_pair)


def policy_paths(agent, borders):
    """New patients after every period, and the paths of the policy on them."""
    arrivals = agent.env.arrival_generator.rvs(borders[-1], np.random.default_rng(0)).astype(np.int16)
    states = agent.rows(initial_states(agent.env, len(borders) - 1))
    return arrivals, simulated_paths(states, borders, arrivals, *agent.policy, agent.problem)


def test_new_pairs_are_those_after_another_action_and_the_policy_and_after_two_arrivals(env):
    agent, borders = make_agent(env), np.array([0, 60, 120, 180, 240])
    arrivals, paths = policy_paths(agent, borders)
    previous_ends = paths[1].copy()
    previous_ends[::2] = simulated_periods(paths[0][::2], *make_agent(env, seed=1).policy, agent.problem)[0]
    bookable = np.flatnonzero(agent.feasible_bookings(paths[0]).any(axis=1))
    periods, kinds = np.setdiff1d(bookable[::3], borders[1:] - 1), []
    pairs, begins = new_pairs(periods, np.arange(len(periods)), paths, previous_ends, arrivals, *agent.policy,
                              agent.problem)
    for seed, (period, begin, pair) in enumerate(zip(periods, begins, pairs, strict=True)):
        state, last, previous_last = (agent.tensors(part[period][None])[0] for part in (*paths[:2], previous_ends))
        *after, coin, action = drawn_for_a_pair(seed, len(arrivals), paths[0][period].astype(np.float32),
                                                *agent.policy, agent.problem)
        if coin < 0.5 and not torch.equal(last, previous_last):
            kinds.append('previous')
            other = next_period(agent, previous_last, arrivals[period])
        elif action == agent.end_of_period_action:
            kinds.append('end')
            other = next_period(agent, state, arrivals[period])
        else:
            kinds.append('booking')
            other = book(agent, state, action)[0]
        assert begin == period + (kinds[-1] != 'booking')
        expected = [[other, agent.tensors(paths[0][begin][None])[0]],
                    [next_period(agent, last, arrivals[k]) for k in after]]
        for rows, states in zip(pair, expected):
            np.testing.assert_array_equal(agent.tensors(rows).numpy(), torch.stack(states).numpy())
    assert set(kinds) == {'previous', 'end', 'booking'}


def test_the_policy_is_followed_from_both_states_of_a_pair_until_they_meet(env):
    agent, borders = make_agent(env), np.array([0, 40, 78, 102, 103, 133, 163])
    arrivals, paths = policy_paths(agent, borders)
    periods = np.append(np.arange(0, borders[-1], 5), borders[1:] - 1)
    ends, pairs = borders[np.searchsorted(borders, periods, side='right')], np.stack([paths[0][periods]] * 2, axis=1)
    pairs[::2, 0] = agent.rows(torch.stack([
        book(agent, state, min(values))[0] if (values := enumerated_booking_values(agent, state)) else state
        for state in agent.tensors(pairs[::2, 0])]))
    pairs[1::2, 0] = paths[1][periods[1::2]]
    pairs[1::4, 1] = paths[0][periods[3]]
    expected, met = [], []
    for pair, period, end in zip(agent.tensors(pairs), periods, ends):
        branches = [policy_periods(agent, state, arrivals[period:end]) for state in pair]
        same = [torch.equal(one[0], other[0]) for one, other in zip(*branches)]
        met.append(any(same))
        expected += list(zip(*branches))[:same.index(True) if met[-1] else None]
    found = simulated_branches(pairs, periods, ends, paths, arrivals, *agent.policy, agent.problem)
    for (*rows, cost), two_periods in zip(zip(*found, strict=True), expected, strict=True):
        for row, states in zip(rows, zip(*two_periods)):
            np.testing.assert_array_equal(agent.tensors(row).numpy(), torch.stack(states).numpy())
        assert cost == pytest.approx(two_periods[0][2] - two_periods[1][2], abs=1e-2)
    assert any(met) and not all(met)


def test_solve_selects_the_best_first_booking_and_what_the_policy_does_after_it(env):
    agent, better = make_agent(env), 0
    agent.policy = fine_policy(agent)
    for state in initial_states(env, 6):
        row = agent.rows(state[None])[0].astype(np.float32)
        own = total_cost(agent, state, finish_period(row.copy(), *agent.policy, agent.problem)[1])
        totals = [own]
        for action in enumerated_booking_values(agent, state):
            after, cost = book(agent, state, action)
            decision = finish_period(agent.rows(after[None])[0].astype(np.float32), *agent.policy, agent.problem)[1]
            totals.append(cost + total_cost(agent, after, decision))
        cost, (bookings, _), _ = agent.solve(component_states(agent, state), 1)
        decision = np.vstack([bookings, state[-env.num_types:].numpy() - bookings.sum(axis=0)])
        assert total_cost(agent, state, decision) == pytest.approx(min(totals), rel=1e-3, abs=0.1)
        assert cost == pytest.approx(cost_and_end(agent, state, decision)[0])
        better += min(totals) < own - 1
    assert better or env.num_types < 3


def pairs_of_paths(agent, other):
    """The first and the last states and the costs of 40 periods of the policies of two agents."""
    arrivals = agent.env.arrival_generator.rvs(40, np.random.default_rng(0)).astype(np.int16)
    scenarios = agent.rows(initial_states(agent.env, 4)), np.arange(0, 41, 10), arrivals
    return [simulated_paths(*scenarios, *each.policy, agent.problem) for each in (agent, other)]


def pairs_and_costs(agent, rng):
    """The first and the last states of 40 periods of two policies in pairs, and random differences of their costs that
    are as large as those of V_theta."""
    periods = pairs_of_paths(agent, make_agent(agent.env, seed=1))
    pairs, last_pairs = (np.stack([one[k], other[k]], axis=1) for one, other in [periods] for k in (0, 1))
    values = values_without_constant(agent, agent.tensors(pairs.reshape(-1, pairs.shape[2]))).reshape(-1, 2)
    differences = values[:, 0] - values[:, 1]
    assert np.any(differences)
    return pairs, last_pairs, differences + np.abs(differences).mean() * rng.normal(size=len(pairs))


def test_the_gradient_is_that_of_the_differences_between_the_errors_of_the_value_network(env):
    agent, rng = make_agent(env), np.random.default_rng(1)
    pairs, last_pairs, costs = pairs_and_costs(agent, rng)
    batch, vectors = rng.permutation(len(pairs))[:30], agent.sampled_arrivals[:16]
    coefficients = agent.coefficients()
    found = np.ones_like(coefficients)
    difference_gradient(found, pairs, last_pairs, costs, batch, vectors, coefficients, *agent.standardization(),
                        agent.problem)
    agent.sampled_arrivals = vectors
    one, other = (agent.value_network(agent.tensors(pairs[batch, k]))[:, 0].double() for k in (0, 1))
    later = [mean_after_arrivals(agent, agent.tensors(last_pairs[batch, k])) for k in (0, 1)]
    loss = (one - other - torch.from_numpy(costs[batch] + later[0] - later[1])).abs().sum()
    inputs, bias, outputs, _ = torch.autograd.grad(loss, agent.value_network.parameters())
    for part, expected in ((found[0], bias), (found[1:-1], inputs.T), (found[-1:], outputs)):
        np.testing.assert_allclose(part, expected, atol=1e-4 * float(expected.abs().max()))


@pytest.mark.parametrize("threads", [1, 3])
def test_the_gradient_steps_are_those_of_adam_for_the_mean_over_the_batch(env, threads):
    """Where the gradient is zero up to rounding, Adam makes steps of any size, so the coefficients agree only if one
    thread adds up everything in the same order."""
    agent, rng = make_agent(env), np.random.default_rng(1)
    data = pairs_and_costs(agent, rng)
    vectors, network = agent.sampled_arrivals[:16], (*agent.standardization(), agent.problem)
    values, gradient = agent.coefficients(), np.zeros_like(agent.coefficients())
    means, parts = np.zeros((2, *values.shape), np.float32), np.empty((threads, *values.shape), np.float32)
    expected = torch.from_numpy(values.copy())
    optimizer = torch.optim.Adam([expected], lr=0.01)
    for step in range(1, 21):
        batch = rng.permutation(40)[:20 if step % 4 else 2]
        difference_gradient(gradient, *data, batch, vectors, values, *network)
        expected.grad = torch.from_numpy(gradient / len(batch))
        optimizer.step()
        gradient_step(values, means, parts, step, 0.01, batch, *data, vectors, *network)
        for found, name in zip(means, ('exp_avg', 'exp_avg_sq')):
            mean = optimizer.state[expected][name].numpy()
            np.testing.assert_allclose(found, mean, atol=1e-5 * np.abs(mean).max())
        if threads == 1:
            np.testing.assert_allclose(values, expected, atol=1e-4)
        values[:] = expected


def test_coefficients_are_a_copy_that_is_put_back_by_load(env):
    agent = make_agent(env)
    before, coefficients = agent.compiled(), agent.coefficients()
    coefficients *= 2
    changed = agent.compiled(coefficients)
    for part, expected in zip(agent.compiled(), before):
        np.testing.assert_array_equal(part, expected)
    agent.load(coefficients)
    for part, expected in zip(agent.compiled(), changed):
        np.testing.assert_array_equal(part, expected)
    np.testing.assert_allclose(changed.weights, 2 * before.weights, rtol=1e-6)


def test_the_one_period_errors_are_those_of_the_value_network(env):
    agent = make_agent(env)
    first_states, last_states, costs = pairs_of_paths(agent, agent)[0]
    found = one_period_errors(first_states, last_states, costs, *fine_policy(agent), agent.problem)
    values = values_without_constant(agent, agent.tensors(first_states))
    later = mean_after_arrivals(agent, agent.tensors(last_states))
    np.testing.assert_allclose(found, costs + later - values, atol=1e-3 * np.abs(values).max())


def test_value_coefficients_rebuild_the_same_policy(env):
    agent = make_agent(env)
    rebuilt = AtomicValueAgent(env, env.discount_factor, NETWORK_SPEC, network_coefficients(agent.value_network))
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
