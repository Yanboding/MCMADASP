import itertools
import math
import os
import sys
from unittest import mock

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

torch = pytest.importorskip("torch")

from experiments import get_config_by_type
from importance_sampling import build_proposal
from decision_maker.atomic_action_agent import AtomicActionAgent
from decision_maker.network import build_policy_network, build_value_network
from decision_maker.network.affine import AffineNetwork
from decision_maker.network.atomic_cost import AtomicCostNetwork
from decision_maker.network.mlp import MLP, every_arrival_vector
from decision_maker.network.quadratic_in_w import QuadraticInWaitlistNetwork
from metaheuristic_algorithm.ppo_solver import PPOSolver, _TRAINING_STREAM, _single_linear_layer, network_coefficients

POLICY_NETWORK_SPEC = {"hidden_sizes": [8, 8], "activation": "tanh"}
ATOMIC_COST_POLICY_NETWORK_SPEC = {"hidden_sizes": [8, 8], "activation": "tanh", "structure": "atomic_cost"}
VALUE_NETWORK_SPEC = {"hidden_sizes": [8, 8], "activation": "tanh"}
AFFINE_VALUE_NETWORK_SPEC = {"hidden_sizes": []}


@pytest.fixture
def env():
    return get_config_by_type("toy64").env


TRAINING_ARGUMENTS = ("value_network_spec", "sample_path_number", "sample_path_proposal", "initial_state_sampler",
                      "scenarios", "is_cv_included", "arrival_expectation", "arrival_sample_number")


def make_agent(env, **kwargs):
    kwargs.setdefault("policy_network_spec", POLICY_NETWORK_SPEC)
    return AtomicActionAgent(env, discount_factor=env.discount_factor, **kwargs)


def training_settings(env, sample_path_number=8, discount_factor_proposal=0.9, **kwargs):
    def initial_state_sampler(iteration, size):
        env.reset_random_seeds()
        if iteration:
            env.init_state_qmc_sampler.fast_forward(iteration * size)
        return [env.generate_initial_state() for _ in range(size)]

    settings = {
        "value_network_spec": VALUE_NETWORK_SPEC,
        "sample_path_number": sample_path_number,
        "sample_path_proposal": build_proposal(
            {"type": "geometric", "discount_factor_proposal": discount_factor_proposal}),
        "initial_state_sampler": initial_state_sampler,
        "arrival_sample_number": 4,
    }
    settings.update(kwargs)
    return settings


def make_training_solver(env, sample_path_number=8, discount_factor_proposal=0.9, **kwargs):
    """The agent, the PPOSolver that its train() builds, not run, and simulate(iteration), Step 1 of the solver with
    the settings of the training, at that iteration, with the generator default_rng([seed, iteration,
    _TRAINING_STREAM]), which for iteration 0 is the one that solve defines. The solver's value_network is that of
    the training.
    simulate(iteration, seven_tensors=True) returns the seven tensors of the solver's simulate. Otherwise it returns
    them in a dict: states, feasible, actions, log_probabilities, costs, scenarios (the scenario_index), weights, and
    the derived features, end_of_period, probabilities of the selected actions, and with the martingale control
    variate action_probabilities, the probabilities of all atomic actions."""
    training = {key: kwargs.pop(key) for key in TRAINING_ARGUMENTS if key in kwargs}
    agent = make_agent(env, **kwargs)

    def stopped_solve(solver, agent, sample_path_number, sample_path_proposal, initial_state_sampler, **settings):
        def simulate(iteration, seven_tensors=False):
            solver.rng = np.random.default_rng([agent.seed, iteration, _TRAINING_STREAM])
            solver.iteration = iteration
            tensors = solver.simulate(agent, settings["scenarios"], sample_path_number, sample_path_proposal,
                                      initial_state_sampler)
            if seven_tensors:
                return tensors
            states, feasible, actions, log_probabilities, costs, scenario_index, weights = tensors
            probabilities = torch.exp(log_probabilities)
            batch = {"states": states, "features": states / agent.feature_scale, "feasible": feasible,
                     "actions": actions, "log_probabilities": log_probabilities, "probabilities": probabilities,
                     "costs": costs, "scenarios": scenario_index, "weights": weights,
                     "end_of_period": actions == agent.end_of_period_action}
            if solver.is_cv_included:
                batch["action_probabilities"] = probabilities
                batch["probabilities"] = probabilities.gather(1, actions[:, None])[:, 0]
            return batch

        return solver, simulate

    with mock.patch.object(PPOSolver, "solve", stopped_solve):
        return (agent, *agent.train(**training_settings(env, sample_path_number, discount_factor_proposal,
                                                         **training)))


def next_period(agent, solver, batch, arrival_sample_number):
    """The next-period features and weights of the rows of batch that end a period, from the value network as
    estimate_advantages takes them, with the arrival generator of the simulation."""
    return solver.value_network.expectation_over_arrivals(
        agent._next_period_states(batch["states"][batch["end_of_period"]]), agent.feature_scale,
        agent.env.arrival_generator, arrival_sample_number, np.random.default_rng(0))


def periods_of(batch):
    """The period of every row: 1 plus the number of earlier rows of its scenario that end a period."""
    scenarios, ends = np.asarray(batch["scenarios"]), np.asarray(batch["end_of_period"])
    periods = np.ones(len(scenarios), dtype=np.int64)
    for scenario in np.unique(scenarios):
        index = np.flatnonzero(scenarios == scenario)
        periods[index] = 1 + np.concatenate(([0], np.cumsum(ends[index])[:-1]))
    return periods


def state_row(state):
    """The state (u, v, w) as one row of a float64 tensor, the form of the atomic problem."""
    return torch.tensor(np.concatenate([np.asarray(component, dtype=float) for component in state]))[None, :]


def split_state(env, row):
    horizon = env.planning_horizon
    return tuple(np.split(row.numpy(), [horizon, 2 * horizon]))


def feasible_mask(agent, state):
    return agent._feasible(state_row(state))[0]


def atomic_step(agent, state, action):
    """The next state and the atomic cost of a booking action, or (None, atomic cost) for the end-of-period
    action."""
    if action == agent.end_of_period_action:
        return None, float(agent.env.postponing_cost_coeffs @ np.asarray(state[2], dtype=float))
    next_states, costs = agent._book(state_row(state), torch.tensor([int(action)], dtype=torch.int64))
    return split_state(agent.env, next_states[0]), float(costs[0])


def state_features(agent, state):
    return state_row(state)[0] / agent.feature_scale


def action_probabilities(agent, state):
    return agent._probabilities(state_row(state), agent._feasible(state_row(state)))[0]


def test_atomic_problem_takes_and_gives_float64_tensors(env):
    agent = make_agent(env)
    states = state_row(tight_state())
    feasible = agent._feasible(states)
    probabilities = agent._probabilities(states, feasible)
    booked = agent._book(states, torch.tensor([2 * env.num_types], dtype=torch.int64))
    assert isinstance(feasible, torch.Tensor) and feasible.dtype == torch.bool
    for tensor in (probabilities, agent._next_period_states(states)) + booked:
        assert isinstance(tensor, torch.Tensor) and tensor.dtype == torch.float64
    assert not probabilities.requires_grad
    np.testing.assert_array_equal(states.numpy(), state_row(tight_state()).numpy())


def test_next_period_states_move_the_bookings_one_day_forward(env):
    agent = make_agent(env)
    regular_bookings, overtime_bookings, waitlist = tight_state()
    found = agent._next_period_states(state_row(tight_state()))
    expected = state_row((np.append(regular_bookings[1:], 0), np.append(overtime_bookings[1:], 0), waitlist))
    np.testing.assert_array_equal(found.numpy(), expected.numpy())


def test_book_adds_the_slots_regular_first_and_takes_the_patient_from_the_waitlist(env):
    agent = make_agent(env)
    rng = np.random.default_rng(5)
    states = [random_state(env, rng) for _ in range(30)]
    actions = rng.integers(0, agent.end_of_period_action, size=len(states))
    next_states, costs = agent._book(torch.cat([state_row(state) for state in states]), torch.from_numpy(actions))
    for row, (state, action) in enumerate(zip(states, actions)):
        regular_bookings, overtime_bookings, waitlist = (np.asarray(part, dtype=float) for part in state)
        booking_type = int(action) % env.num_types
        added = np.asarray(env.booking_mapping_matrix, dtype=float)[:, action]
        overtime = np.maximum(regular_bookings + added - env.regular_capacity, 0.0)
        expected_waitlist = waitlist.copy()
        expected_waitlist[booking_type] -= 1
        expected = np.concatenate(
            [regular_bookings + added - overtime, overtime_bookings + overtime, expected_waitlist])
        np.testing.assert_array_equal(next_states[row].numpy(), expected)
        assert float(costs[row]) == (np.asarray(env.waiting_cost_coeffs, dtype=float).reshape(-1)[action]
                                     + overtime @ np.asarray(env.overtime_cost_coeffs, dtype=float))


def random_state(env, rng, maximum_waitlist=3):
    total = rng.integers(0, env.regular_capacity + env.overtime_capacity + 1, size=env.planning_horizon)
    total[-1] = 0
    regular_bookings = np.minimum(total, env.regular_capacity)
    overtime_bookings = total - regular_bookings
    waitlist = rng.integers(0, maximum_waitlist + 1, size=env.num_types)
    return (regular_bookings, overtime_bookings, waitlist)


def tight_state():
    # toy64 has C_r = 6 and C_o = 4. Days 2 and 5 are full, day 1 has one overtime slot left.
    return (np.array([6, 6, 5, 6, 6, 4, 0]), np.array([3, 4, 0, 2, 4, 0, 0]), np.array([2, 2]))


def end_of_period(env):
    return env.booking_window_size * env.num_types


def test_feasible_mask_follows_the_atomic_action_space(env):
    agent = make_agent(env)
    N, I = env.booking_window_size, env.num_types
    mask = feasible_mask(agent, tight_state())
    assert mask.shape == (N * I + 1,)
    assert mask.dtype == torch.bool
    assert mask[end_of_period(env)]
    # Booking (n, i) has index n * I + i. Type 1 needs 3 slots and type 2 needs 2 slots on day n.
    expected = {
        (0, 0): False, (0, 1): False,   # day 1: u = 6, v = 3, so one more slot only
        (1, 0): False, (1, 1): False,   # day 2: full
        (2, 0): True, (2, 1): True,     # day 3: u = 5, v = 0
        (3, 0): False, (3, 1): True,    # day 4: u = 6, v = 2, so two more slots
        (4, 0): False, (4, 1): False,   # day 5: full
        (5, 0): True, (5, 1): True,
        (6, 0): True, (6, 1): True,
    }
    for (n, i), feasible in expected.items():
        assert mask[n * I + i] == feasible, (n, i)

    empty_waitlist = (tight_state()[0], tight_state()[1], np.array([0, 2]))
    mask = feasible_mask(agent, empty_waitlist)
    assert not mask[np.arange(N) * I].any()
    assert mask[end_of_period(env)]


def test_atomic_step_of_a_booking_and_of_the_end_of_period_action(env):
    agent = make_agent(env)
    I = env.num_types
    state = tight_state()
    # Booking (4, 2) of the paper: day 4 (index 3), type 2 (index 1), 2 slots, both in overtime.
    next_state, cost = atomic_step(agent, state, 3 * I + 1)
    np.testing.assert_array_equal(next_state[0], [6, 6, 5, 6, 6, 4, 0])
    np.testing.assert_array_equal(next_state[1], [3, 4, 0, 4, 4, 0, 0])
    np.testing.assert_array_equal(next_state[2], [2, 1])
    assert cost == pytest.approx(env.waiting_cost_coeffs[3, 1] + 2 * env.overtime_cost_coeffs[3])
    # Booking (3, 1): day 3 (index 2), type 1 (index 0), 3 slots, one regular and two in overtime.
    next_state, cost = atomic_step(agent, state, 2 * I + 0)
    np.testing.assert_array_equal(next_state[0], [6, 6, 6, 6, 6, 4, 0])
    np.testing.assert_array_equal(next_state[1], [3, 4, 2, 2, 4, 0, 0])
    np.testing.assert_array_equal(next_state[2], [1, 2])
    assert cost == pytest.approx(env.waiting_cost_coeffs[2, 0] + 2 * env.overtime_cost_coeffs[2])

    next_state, cost = atomic_step(agent, state, end_of_period(env))
    assert next_state is None
    assert cost == pytest.approx(env.postponing_cost_coeffs @ state[2])
    # The state passed in is not changed.
    np.testing.assert_array_equal(state[2], [2, 2])


def test_atomic_costs_and_transitions_add_up_to_the_period(env):
    agent = make_agent(env)
    rng = np.random.default_rng(1)
    N, I, H = env.booking_window_size, env.num_types, env.planning_horizon
    booked = 0
    for _ in range(200):
        state = random_state(env, rng)
        current = state
        x = np.zeros((N, I), dtype=int)
        total_cost = 0.0
        while True:
            mask = feasible_mask(agent, current)
            assert mask[end_of_period(env)]
            bookings = np.flatnonzero(mask[:-1])
            if len(bookings) and rng.random() < 0.8:
                action = rng.choice(bookings)
            else:
                action = end_of_period(env)
            next_state, cost = atomic_step(agent, current, action)
            total_cost += cost
            if action == end_of_period(env):
                break
            x[divmod(action, I)] += 1
            current = next_state
        booked += x.sum()
        y = agent.regular_first_overtime(state, x)
        np.testing.assert_array_equal(current[1] - state[1], y)
        assert total_cost == pytest.approx(env.cost_fn(state, (x, y)))
        arrival = env.arrival_generator.rvs(1, rng=rng)[0]
        expected = env.get_next_state(state, (x, y), arrival)
        actual = env.get_next_state(current, (np.zeros((N, I), dtype=int), np.zeros(H, dtype=int)), arrival)
        for actual_component, expected_component in zip(actual, expected):
            np.testing.assert_array_equal(actual_component, expected_component)
    assert booked > 100


def atomic_period_actions(agent, env, state):
    N, I = env.booking_window_size, env.num_types
    found = {}
    stack = [(state, np.zeros((N, I), dtype=int))]
    while stack:
        current, x = stack.pop()
        if x.tobytes() in found:
            continue
        mask = feasible_mask(agent, current)
        assert mask[end_of_period(env)]
        found[x.tobytes()] = x
        for action in np.flatnonzero(mask[:-1]):
            next_state, _ = atomic_step(agent, current, action)
            next_x = x.copy()
            next_x[divmod(action, I)] += 1
            stack.append((next_state, next_x))
    return set(found)


def test_atomic_sequences_form_exactly_the_valid_actions(env):
    agent = make_agent(env)
    rng = np.random.default_rng(2)
    states = [tight_state()] + [random_state(env, rng, maximum_waitlist=2) for _ in range(5)]
    for state in states:
        expected = {np.asarray(x).astype(int).tobytes() for x, _ in env.valid_actions(state)}
        assert atomic_period_actions(agent, env, state) == expected


def test_state_features_are_scaled(env):
    agent = make_agent(env)
    H, I = env.planning_horizon, env.num_types
    state = (
        np.full(H, env.regular_capacity),
        np.full(H, env.overtime_capacity),
        3 * env.arrival_generator.mean_by_type,
    )
    np.testing.assert_allclose(state_features(agent, state), np.ones(2 * H + I))
    features = state_features(agent, tight_state())
    assert features.shape == (2 * H + I,)
    np.testing.assert_allclose(features[:H], tight_state()[0] / env.regular_capacity)
    np.testing.assert_allclose(features[H:2 * H], tight_state()[1] / env.overtime_capacity)


def test_policy_network_gives_probabilities_of_the_feasible_atomic_actions(env):
    N, I, H = env.booking_window_size, env.num_types, env.planning_horizon
    network = build_policy_network(env, POLICY_NETWORK_SPEC)
    scores = network(torch.zeros(2 * H + I, dtype=torch.float64))
    assert scores.shape == (N * I + 1,)

    agent = make_agent(env)
    state = tight_state()
    probabilities = action_probabilities(agent, state)
    mask = feasible_mask(agent, state)
    assert probabilities.shape == (N * I + 1,)
    assert probabilities.sum() == pytest.approx(1.0)
    assert (probabilities[~mask] == 0).all()
    assert (probabilities[mask] > 0).all()


def test_value_network_without_hidden_layers_is_affine(env):
    H, I = env.planning_horizon, env.num_types
    network = build_value_network(env, AFFINE_VALUE_NETWORK_SPEC)
    assert sum(parameter.numel() for parameter in network.parameters()) == 1 + 2 * H + I
    hidden = build_value_network(env, VALUE_NETWORK_SPEC)
    assert sum(parameter.numel() for parameter in hidden.parameters()) > 1 + 2 * H + I

    agent = make_agent(env)

    def value(state):
        with torch.no_grad():
            return network(torch.as_tensor(state_features(agent, state))).item()

    rng = np.random.default_rng(3)
    first, second = random_state(env, rng), random_state(env, rng)
    middle = tuple((a + b) / 2 for a, b in zip(first, second))
    assert value(middle) == pytest.approx((value(first) + value(second)) / 2)


def test_the_period_ends_only_without_a_feasible_booking_when_the_policy_network_spec_says_so(env):
    agent = make_agent(env)
    restricted = make_agent(env, policy_network_spec={**POLICY_NETWORK_SPEC,
                                                      "ends_only_without_feasible_booking": True})
    end, rng = agent.end_of_period_action, np.random.default_rng(5)
    states = [tight_state(), (*tight_state()[:2], np.array([0, 0]))] + [random_state(env, rng) for _ in range(40)]
    rows = torch.cat([state_row(state) for state in states])
    feasible, restricted_feasible = agent._feasible(rows), restricted._feasible(rows)
    assert torch.equal(restricted_feasible[:, :end], feasible[:, :end])
    bookings = feasible[:, :end].any(dim=1)
    assert bool(bookings.any()) and not bool(bookings.all())
    assert torch.equal(restricted_feasible[:, end], ~bookings)
    for state in states:
        action = restricted.solve(state, 1)[1][0]
        after = np.concatenate([(state[0] + state[1] + np.asarray(env.booking_mapping_matrix) @ action.reshape(-1)),
                                state[2] - action.sum(axis=0)])
        totals = after[:env.planning_horizon]
        regular = np.minimum(totals, env.regular_capacity)
        assert not feasible_mask(agent, (regular, totals - regular, after[env.planning_horizon:]))[:end].any()


@pytest.mark.parametrize("rule", [{}, {"ends_only_without_feasible_booking": True}])
def test_one_state_feasibility_and_booking_equal_the_tensor_forms(env, rule):
    agent = make_agent(env, policy_network_spec={**POLICY_NETWORK_SPEC, **rule})
    regular_bookings, overtime_bookings, waitlist = tight_state()
    # tight_state has (day, slots) pairs that exceed the overtime capacity. The second state also has a type
    # with an empty waitlist, and the third a day (day 6) above its capacity before the booking.
    states = [tight_state(), (regular_bookings, overtime_bookings, np.array([0, 2])),
              (regular_bookings, np.array([3, 4, 0, 2, 4, 5, 0]), waitlist)]
    env.reset_random_seeds()
    state, _ = env.reset()
    for t in range(1, 21):
        states.append(state)
        _, action, _ = agent.solve(state, t)
        state, _, _, _ = env.step(action)
    for state in states:
        row = state_row(state)
        feasible = agent._feasible_state(row[0].numpy())
        np.testing.assert_array_equal(feasible, agent._feasible(row)[0].numpy())
        for action in np.flatnonzero(feasible[:agent.end_of_period_action]):
            next_state, cost = agent._book_state(row[0].numpy(), action)
            next_states, costs = agent._book(row, torch.tensor([action]))
            np.testing.assert_array_equal(next_state, next_states[0].numpy())
            assert cost == float(costs[0])
    assert not any(agent._feasible_state(state_row(state)[0].numpy())[:-1].all() for state in states[:3])


def test_solve_returns_a_valid_action_and_greedy_is_deterministic(env):
    agent = make_agent(env)
    rng = np.random.default_rng(4)
    states = [tight_state()] + [random_state(env, rng, maximum_waitlist=2) for _ in range(5)]
    for state in states:
        obj, (x, y), info = agent.solve(state, 1)
        assert any(np.array_equal(x, valid_x) and np.array_equal(y, valid_y)
                   for valid_x, valid_y in env.valid_actions(state))
        assert obj == pytest.approx(env.cost_fn(state, (x, y)))
        _, (x_again, y_again), _ = agent.solve(state, 1)
        np.testing.assert_array_equal(x, x_again)
        np.testing.assert_array_equal(y, y_again)
        # greedy takes the most probable feasible atomic action at the first step
        first_action = int(np.argmax(action_probabilities(agent, state)))
        if first_action == end_of_period(env):
            assert x.sum() == 0
        else:
            assert x[divmod(first_action, env.num_types)] >= 1


def test_policy_coefficients_rebuild_the_same_policy(env):
    agent = make_agent(env, seed=5)
    coefficients = network_coefficients(agent.policy_network)
    assert all(isinstance(value, np.ndarray) for value in coefficients.values())
    rebuilt = make_agent(env, seed=6, policy_coefficients=coefficients)
    different = make_agent(env, seed=6)
    state = tight_state()
    np.testing.assert_allclose(action_probabilities(rebuilt, state), action_probabilities(agent, state))
    assert not np.allclose(action_probabilities(different, state), action_probabilities(agent, state))


def test_agent_acquires_no_gurobi_token(env, monkeypatch):
    import decision_maker.infinite_rt_agent as infinite_rt_agent

    def fail(*args, **kwargs):
        raise AssertionError("a Gurobi token was acquired")

    monkeypatch.setattr(infinite_rt_agent, "acquire_grb_env", fail)
    agent, _, simulate = make_training_solver(env)
    agent.solve(tight_state(), 1)
    simulate(0)


def test_simulate_records_every_visited_pair_in_path_order(env):
    gamma = env.discount_factor
    agent, solver, simulate = make_training_solver(env, sample_path_number=8, discount_factor_proposal=0.9)
    batch = simulate(0)
    H, I, N = env.planning_horizon, env.num_types, env.booking_window_size
    rows = len(batch["actions"])
    assert batch["features"].shape == (rows, 2 * H + I)
    assert batch["feasible"].shape == (rows, N * I + 1)
    for key in ("probabilities", "costs", "scenarios", "weights", "end_of_period"):
        assert batch[key].shape == (rows,)

    scenarios, periods = batch["scenarios"].numpy(), periods_of(batch)
    assert sorted(set(scenarios)) == list(range(8))
    assert (np.diff(scenarios) >= 0).all()
    np.testing.assert_array_equal(batch["end_of_period"], batch["actions"] == end_of_period(env))
    assert batch["feasible"][np.arange(rows), batch["actions"]].all()
    assert ((batch["probabilities"] > 0) & (batch["probabilities"] <= 1)).all()
    # Phi^(t-1) = gamma^(t-1) / P(tau >= t) for the geometric proposal with discount factor 0.9
    np.testing.assert_allclose(batch["weights"], (gamma / 0.9) ** (periods - 1))

    scale = agent.feature_scale
    for scenario in range(8):
        index = np.flatnonzero(scenarios == scenario)
        assert batch["end_of_period"][index[-1]]
        for row in index:
            features = batch["features"][row]
            state = tuple(np.rint(component).astype(int)
                          for component in np.split((features * scale).numpy(), [H, 2 * H]))
            np.testing.assert_allclose(state_features(agent, state), features)
            np.testing.assert_array_equal(feasible_mask(agent, state), batch["feasible"][row])
            assert batch["probabilities"][row] == pytest.approx(
                action_probabilities(agent, state)[batch["actions"][row]])
            next_state, cost = atomic_step(agent, state, batch["actions"][row])
            assert batch["costs"][row] == pytest.approx(cost)
            if not batch["end_of_period"][row]:
                np.testing.assert_allclose(batch["features"][row + 1], state_features(agent, next_state))

    # states that start the next period, for the expectation over the arrivals in the action value function
    end_rows = np.flatnonzero(batch["end_of_period"])
    next_period_features, _ = next_period(agent, solver, batch, 4)
    assert next_period_features.shape == (len(end_rows), 4, 2 * H + I)
    for position, row in enumerate(end_rows):
        u, v, w = np.split(batch["features"][row] * scale, [H, 2 * H])
        for sample in next_period_features[position] * scale:
            next_u, next_v, next_w = np.split(sample, [H, 2 * H])
            np.testing.assert_allclose(next_u, np.append(u[1:], 0))
            np.testing.assert_allclose(next_v, np.append(v[1:], 0))
            arrival = next_w - w
            np.testing.assert_allclose(arrival, np.rint(arrival), atol=1e-9)
            assert (arrival > -1e-9).all()
        if row + 1 == rows or scenarios[row + 1] != scenarios[row]:
            continue
        # the next visited state of the scenario starts the next period with the same bookings
        next_features = batch["features"][row + 1] * scale
        np.testing.assert_allclose(next_features[:H], np.append(u[1:], 0))
        np.testing.assert_allclose(next_features[H:2 * H], np.append(v[1:], 0))


@pytest.mark.parametrize("is_cv_included", [False, True])
def test_simulate_gives_tensors_of_the_batch(env, is_cv_included):
    agent, _, simulate = make_training_solver(env, is_cv_included=is_cv_included)
    tensors = simulate(0, seven_tensors=True)
    # the period of a row follows from the rows of its scenario that end a period, so the simulation gives no periods
    assert len(tensors) == 7
    states, feasible, actions, log_probabilities, costs, scenario_index, weights = tensors
    rows, atomic_actions = len(actions), agent.end_of_period_action + 1
    dtypes = {"states": torch.float64, "feasible": torch.bool, "actions": torch.int64,
              "log_probabilities": torch.float64, "costs": torch.float64, "scenario_index": torch.int64,
              "weights": torch.float64}
    shapes = {"states": (rows, sum(agent.state_sizes)), "feasible": (rows, atomic_actions), "actions": (rows,),
              # one column per atomic action with the martingale control variate, the selected action without it
              "log_probabilities": (rows, atomic_actions) if is_cv_included else (rows,),
              "costs": (rows,), "scenario_index": (rows,), "weights": (rows,)}
    for name, tensor in zip(dtypes, tensors):
        assert isinstance(tensor, torch.Tensor) and tensor.dtype == dtypes[name], name
        assert tensor.shape == shapes[name], name
        assert not tensor.requires_grad, name
    if is_cv_included:
        assert torch.equal(torch.isneginf(log_probabilities), ~feasible)
        assert torch.isfinite(log_probabilities[feasible]).all()
        np.testing.assert_allclose(torch.exp(log_probabilities).sum(dim=1), 1.0)
    else:
        assert torch.isfinite(log_probabilities).all()
        assert (log_probabilities <= 0).all()


def test_simulate_depends_on_the_generator_and_the_iteration_only(env):
    first = make_training_solver(env, seed=7)[2](3)
    again = make_training_solver(get_config_by_type("toy64").env, seed=7)[2](3)
    other_iteration = make_training_solver(env, seed=7)[2](4)
    other_seed = make_training_solver(env, seed=8)[2](3)
    for key in first:
        np.testing.assert_array_equal(first[key], again[key])
    assert len(first["actions"]) != len(other_iteration["actions"]) or not np.array_equal(
        first["actions"], other_iteration["actions"])
    assert len(first["actions"]) != len(other_seed["actions"]) or not np.array_equal(
        first["actions"], other_seed["actions"])


def test_simulate_uses_the_mean_arrival_for_an_affine_value_network(env):
    agent, solver, simulate = make_training_solver(env, value_network_spec=AFFINE_VALUE_NETWORK_SPEC)
    batch = simulate(0)
    H = env.planning_horizon
    end_rows = np.flatnonzero(batch["end_of_period"])
    next_period_features, _ = next_period(agent, solver, batch, 4)
    assert next_period_features.shape[:2] == (len(end_rows), 1)
    waitlist = batch["features"][end_rows][:, 2 * H:] * agent.feature_scale[2 * H:]
    next_waitlist = next_period_features[:, 0, 2 * H:] * agent.feature_scale[2 * H:]
    np.testing.assert_allclose(next_waitlist - waitlist,
                               np.tile(env.arrival_generator.mean_by_type, (len(end_rows), 1)))


def test_simulate_rejects_a_truncated_sample_path(env):
    _, _, simulate = make_training_solver(env, sample_path_proposal=build_proposal({"type": "fixed", "max_length": 3}))
    with pytest.raises(ValueError, match="truncated"):
        simulate(0)


# ----- fields of the PPO algorithm with the penalty -----

SIMULATED_KEYS = ("features", "feasible", "actions", "probabilities", "costs", "scenarios", "weights", "end_of_period")


def scenario_data(agent, batch):
    """Per scenario: its initial state, its number of periods, and the arrivals after every period but the last."""
    first_waitlist_entry = 2 * agent.env.planning_horizon
    states = np.rint(batch["features"] * agent.feature_scale)
    data = []
    for scenario in np.unique(batch["scenarios"]):
        index = np.flatnonzero(batch["scenarios"] == scenario)
        ends = index[np.asarray(batch["end_of_period"])[index]][:-1]
        arrivals = states[ends + 1, first_waitlist_entry:] - states[ends, first_waitlist_entry:]
        data.append((states[index[0]], periods_of(batch)[index[-1]], arrivals))
    return data


def arrival_distribution(env):
    """Every arrival vector of one period with its probability, by direct enumeration."""
    generator = env.arrival_generator
    distribution = {}
    for vector in itertools.product(range(generator.maximum_arrival + 1), repeat=env.num_types):
        total = sum(vector)
        if total > generator.maximum_arrival:
            continue
        orders = math.factorial(total) / np.prod([math.factorial(count) for count in vector])
        distribution[vector] = (generator.truncate_poisson_pmf[total] * orders
                                * np.prod(np.asarray(generator.type_probs, dtype=float) ** vector))
    return distribution


def smooth_value(features):
    """A value function approximation that is not affine in the features."""
    features = torch.as_tensor(features)
    weights = torch.linspace(-2.0, 3.0, features.shape[1], dtype=torch.float64)
    return 100.0 + 50.0 * torch.tanh(features @ weights) + (features ** 2) @ weights.flip(0)


def state_of(agent, batch, row):
    horizon = agent.env.planning_horizon
    return tuple(np.rint(part).astype(int) for part in np.split(batch["states"][row].numpy(), [horizon, 2 * horizon]))


def next_period_features(agent, state, arrival):
    regular_bookings, overtime_bookings, waitlist = state
    return state_features(agent, 
        (np.append(regular_bookings[1:], 0), np.append(overtime_bookings[1:], 0), waitlist + np.asarray(arrival)))


def test_fixed_scenarios_are_those_of_the_first_iteration_in_every_iteration(env):
    agent, _, simulate = make_training_solver(env, seed=7, scenarios="fixed")
    first, later = simulate(0), simulate(3)
    _, _, new_scenarios = make_training_solver(get_config_by_type("toy64").env, seed=7)
    first_new, later_new = new_scenarios(0), new_scenarios(3)
    # the first iteration is the same with fixed and with new scenarios
    for key in first_new:
        np.testing.assert_array_equal(first[key], first_new[key])

    def same(one, other):
        return all(np.array_equal(a, b) for scenario, other_scenario in zip(one, other)
                   for a, b in zip(scenario, other_scenario))

    # a later iteration has the initial states, the horizons and the arrivals of the first
    assert same(scenario_data(agent, later), scenario_data(agent, first))
    assert not same(scenario_data(agent, later_new), scenario_data(agent, first))
    # and other atomic actions
    assert len(first["actions"]) != len(later["actions"]) or not np.array_equal(first["actions"], later["actions"])
    # a training that continues at the later iteration has the same sample paths
    continued = make_training_solver(get_config_by_type("toy64").env, seed=7, scenarios="fixed")[2](3)
    for key in later:
        np.testing.assert_array_equal(continued[key], later[key])


def test_fixed_scenarios_are_drawn_once_in_a_training(env):
    settings = training_settings(env, sample_path_number=4, scenarios="fixed")
    proposal = settings["sample_path_proposal"]
    calls = []
    sample_paths = proposal.sample_paths

    def counting_sample_paths(**arguments):
        calls.append(arguments)
        return sample_paths(**arguments)

    proposal.sample_paths = counting_sample_paths
    state = make_agent(env).train(**settings, max_iterations=3, value_epochs=1, policy_epochs=1, batch_size=64,
                                  verbose=False)
    assert state["finished"] and [row["iteration"] for row in state["log"]] == [1, 2, 3]
    assert len(calls) == 1



def test_training_rejects_unknown_scenarios_before_drawing_a_sample_path(env):
    settings = training_settings(env, sample_path_number=4, scenarios="old")
    proposal = settings["sample_path_proposal"]
    calls = []
    proposal.sample_paths = lambda **arguments: calls.append(arguments)
    with pytest.raises(ValueError, match="scenarios must be 'new' or 'fixed'"):
        make_agent(env).train(**settings, max_iterations=1, verbose=False)
    assert calls == []

def test_exact_arrival_expectation_takes_every_arrival_vector_with_its_probability(env):
    agent, solver, simulate = make_training_solver(env, arrival_expectation="exact")
    batch = simulate(0)
    sampled_agent, sampled_solver, sampled_simulate = make_training_solver(get_config_by_type("toy64").env)
    sampled = sampled_simulate(0)
    assert next_period(sampled_agent, sampled_solver, sampled, 4)[1] is None
    for key in SIMULATED_KEYS:
        np.testing.assert_array_equal(batch[key], sampled[key])

    expected = arrival_distribution(env)
    assert sum(expected.values()) == pytest.approx(1.0)
    H, I = env.planning_horizon, env.num_types
    end_rows = np.flatnonzero(batch["end_of_period"])
    next_period_features, next_period_weights = next_period(agent, solver, batch, None)
    assert next_period_features.shape == (len(end_rows), len(expected), 2 * H + I)
    assert next_period_weights.shape == (len(expected),)
    scale = agent.feature_scale[2 * H:]
    waitlist = batch["features"][end_rows][:, None, 2 * H:] * scale
    arrivals = np.rint((next_period_features[:, :, 2 * H:] * scale - waitlist).numpy()).astype(int)
    # every row that ends a period has the same arrival vectors
    assert (arrivals == arrivals[0]).all()
    found = {tuple(vector): weight for vector, weight in zip(arrivals[0], next_period_weights)}
    assert set(found) == set(expected)
    for vector, probability in expected.items():
        assert found[vector] == pytest.approx(probability)


def test_simulate_with_the_penalty_records_the_state_and_the_probability_of_every_atomic_action(env):
    agent, _, simulate = make_training_solver(env, is_cv_included=True)
    batch = simulate(0)
    rows = len(batch["actions"])
    assert batch["states"].shape == batch["features"].shape
    np.testing.assert_array_equal(batch["states"] / agent.feature_scale, batch["features"])
    assert batch["action_probabilities"].shape == batch["feasible"].shape
    np.testing.assert_allclose(batch["action_probabilities"].sum(axis=1), 1.0)
    assert (batch["action_probabilities"][~batch["feasible"]] == 0).all()
    np.testing.assert_array_equal(
        batch["action_probabilities"][np.arange(rows), batch["actions"]], batch["probabilities"])
    # action_values computes the action values of all atomic actions, so the simulation prepares no arrival vectors
    # for Step 3
    assert "next_period_features" not in batch
    # the visited pairs are those of the simulation without the penalty
    plain = make_training_solver(get_config_by_type("toy64").env)[2](0)
    for key in SIMULATED_KEYS:
        np.testing.assert_array_equal(batch[key], plain[key])


def test_action_values_of_every_atomic_action_with_the_exact_expectation(env):
    gamma = env.discount_factor
    agent, solver, simulate = make_training_solver(env, is_cv_included=True, arrival_expectation="exact")
    batch = simulate(0)
    action_values = agent._action_values(
        batch["states"], batch["feasible"], smooth_value, np.random.default_rng(0), solver.value_network, None)
    assert action_values.shape == batch["feasible"].shape
    assert (action_values[~batch["feasible"]] == 0).all()
    distribution = arrival_distribution(env)
    booking_actions = 0
    for row in np.random.default_rng(1).choice(len(batch["actions"]), size=25, replace=False):
        state = state_of(agent, batch, row)
        for action in np.flatnonzero(batch["feasible"][row]):
            next_state, cost = atomic_step(agent, state, action)
            if action == end_of_period(env):
                # the atomic cost plus gamma times the expectation over the arrivals at the first state of the
                # next period
                expected = cost + gamma * sum(
                    probability * smooth_value(next_period_features(agent, state, arrival)[None, :])[0]
                    for arrival, probability in distribution.items())
            else:
                # the atomic cost plus the value function approximation at the next state of the period
                expected = cost + smooth_value(state_features(agent, next_state)[None, :])[0]
                booking_actions += 1
            assert float(action_values[row, action]) == pytest.approx(float(expected))
    assert booking_actions > 0


def test_action_value_of_the_end_of_period_action_with_sampled_arrival_vectors(env, monkeypatch):
    gamma = env.discount_factor
    agent, solver, simulate = make_training_solver(env, is_cv_included=True)
    batch = simulate(0)
    rows = len(batch["actions"])
    drawn = []
    rvs = env.arrival_generator.rvs

    def recording_rvs(size=1, rng=None, as_tensor=False):
        drawn.append(rvs(size=size, rng=rng, as_tensor=as_tensor))
        return drawn[-1]

    monkeypatch.setattr(env.arrival_generator, "rvs", recording_rvs)
    action_values = agent._action_values(
        batch["states"], batch["feasible"], smooth_value, np.random.default_rng(5), solver.value_network, 4)
    # arrival_sample_number = 4 arrival vectors for every visited state, in row order
    arrivals = np.concatenate(drawn).reshape(rows, 4, env.num_types)
    assert len(np.unique(arrivals.reshape(rows, -1), axis=0)) > 1
    for row in np.random.default_rng(1).choice(rows, size=25, replace=False):
        state = state_of(agent, batch, row)
        _, cost = atomic_step(agent, state, end_of_period(env))
        expected = cost + gamma * np.mean([
            float(smooth_value(next_period_features(agent, state, arrival)[None, :])[0]) for arrival in arrivals[row]])
        assert float(action_values[row, end_of_period(env)]) == pytest.approx(expected)
    # the arrival vectors come from the given generator
    np.testing.assert_array_equal(
        agent._action_values(
            batch["states"], batch["feasible"], smooth_value, np.random.default_rng(5), solver.value_network, 4),
        action_values)
    assert not np.array_equal(
        agent._action_values(
            batch["states"], batch["feasible"], smooth_value, np.random.default_rng(6), solver.value_network, 4),
        action_values)


def test_action_values_use_the_mean_arrival_for_an_affine_value_network(env):
    agent, solver, simulate = make_training_solver(env, is_cv_included=True,
                                                   value_network_spec=AFFINE_VALUE_NETWORK_SPEC)
    batch = simulate(0)
    affine_value = lambda features: 10.0 + torch.as_tensor(features) @ torch.linspace(
        1.0, 2.0, features.shape[1], dtype=torch.float64)
    action_values = agent._action_values(
        batch["states"], batch["feasible"], affine_value, np.random.default_rng(0), solver.value_network, 4)
    mean_arrival = np.asarray(env.arrival_generator.mean_by_type, dtype=float)
    for row in (0, len(batch["actions"]) - 1):
        state = state_of(agent, batch, row)
        _, cost = atomic_step(agent, state, end_of_period(env))
        expected = cost + env.discount_factor * affine_value(
            next_period_features(agent, state, mean_arrival)[None, :])[0]
        assert float(action_values[row, end_of_period(env)]) == pytest.approx(float(expected))


def test_training_with_the_penalty_computes_the_action_values_once_per_iteration(env):
    settings = training_settings(env, sample_path_number=4, is_cv_included=True, scenarios="fixed",
                                 arrival_expectation="exact")
    agent = make_agent(env)
    before = network_coefficients(agent.policy_network)
    calls = []
    action_values = agent._action_values

    def counting_action_values(states, feasible, value, rng, value_network, arrival_sample_number):
        calls.append(len(states))
        return action_values(states, feasible, value, rng, value_network, arrival_sample_number)

    agent._action_values = counting_action_values
    state = agent.train(**settings, max_iterations=3, value_epochs=2, policy_epochs=2, batch_size=64, verbose=False)
    assert len(calls) == 3
    assert state["finished"] and [row["iteration"] for row in state["log"]] == [1, 2, 3]
    for row in state["log"]:
        assert np.isfinite([row["policy_cost"], row["penalized_policy_cost"], row["value_fit"],
                            row["clipped_objective"]]).all()
    after = state["policy_coefficients"]
    assert all(np.isfinite(after[name]).all() for name in after)
    assert any(not np.array_equal(before[name], after[name]) for name in before)


def test_agent_rejects_an_unknown_arrival_expectation(env):
    with pytest.raises(ValueError, match="arrival_expectation"):
        make_training_solver(env, arrival_expectation="mean")


QUADRATIC_VALUE_NETWORK_SPEC = {"hidden_sizes": [8], "activation": "tanh", "structure": "quadratic_in_w"}


def test_moments_of_the_arrival_vector_are_the_sums_over_every_arrival_vector(env):
    generator = env.arrival_generator
    vectors, probabilities = every_arrival_vector(generator)
    vectors = vectors[0].numpy()
    probabilities = probabilities.numpy()
    np.testing.assert_allclose(generator.mean_by_type, probabilities @ vectors, rtol=1e-12)
    np.testing.assert_allclose(generator.second_moment_by_type, (vectors * probabilities[:, None]).T @ vectors,
                               rtol=1e-12)


def test_every_arrival_vector_is_in_the_order_of_increasing_entries(env):
    vectors, probabilities = every_arrival_vector(env.arrival_generator)
    expected = [vector for vector in itertools.product(range(env.arrival_generator.maximum_arrival + 1),
                                                         repeat=env.num_types)
                if sum(vector) <= env.arrival_generator.maximum_arrival]
    assert vectors.shape == (1, len(expected), env.num_types)
    assert vectors.dtype == torch.float64 and probabilities.dtype == torch.float64
    np.testing.assert_array_equal(vectors[0], expected)
    distribution = arrival_distribution(env)
    np.testing.assert_allclose(probabilities, [distribution[vector] for vector in expected], rtol=1e-12)


def test_sampled_arrival_vectors_are_drawn_by_the_arrival_generator(env):
    generator = env.arrival_generator
    network = build_value_network(env, VALUE_NETWORK_SPEC)
    features = 2 * env.planning_horizon + env.num_types
    states = torch.zeros((4, features), dtype=torch.float64)
    rows, probabilities = network.expectation_over_arrivals(
        states, torch.ones(features, dtype=torch.float64), generator, 5, np.random.default_rng(3))
    assert probabilities is None
    np.testing.assert_array_equal(
        rows[:, :, 2 * env.planning_horizon:],
        generator.rvs(size=20, rng=np.random.default_rng(3)).reshape(4, 5, env.num_types))
    assert network.rows_per_state(generator, 5) == 5


def test_quadratic_value_network_is_a_polynomial_of_degree_two_in_the_waitlist(env):
    H, I = env.planning_horizon, env.num_types
    network = build_value_network(env, QUADRATIC_VALUE_NETWORK_SPEC, np.random.default_rng(0))
    rng = np.random.default_rng(1)
    features = rng.uniform(0.0, 1.0, size=(5, 2 * H + I))
    with torch.no_grad():
        coefficients = network.coefficient_network(torch.as_tensor(features[:, :2 * H])).numpy()
        values = network(torch.as_tensor(features)).squeeze(-1).numpy()
    assert coefficients.shape == (5, 1 + I + I * (I + 1) // 2)
    waitlist = features[:, 2 * H:]
    pairs = [(i, j) for i in range(I) for j in range(i, I)]
    monomials = np.hstack([np.ones((5, 1)), waitlist,
                           np.column_stack([waitlist[:, i] * waitlist[:, j] for i, j in pairs])])
    np.testing.assert_allclose(values, np.sum(coefficients * monomials, axis=1), rtol=1e-12)

    def value(w):
        point = np.concatenate([features[0, :2 * H], w])
        with torch.no_grad():
            return network(torch.as_tensor(point[None, :])).item()

    step = rng.normal(size=I)
    for start in rng.normal(size=(3, I)):
        third_difference = (value(start + 3 * step) - 3 * value(start + 2 * step)
                            + 3 * value(start + step) - value(start))
        assert third_difference == pytest.approx(0.0, abs=1e-9)


def test_action_values_with_the_quadratic_structure_take_the_exact_expectation(env):
    gamma = env.discount_factor
    agent, solver, simulate = make_training_solver(env, is_cv_included=True,
                                                   value_network_spec=QUADRATIC_VALUE_NETWORK_SPEC)
    exact_agent, exact, _ = make_training_solver(get_config_by_type("toy64").env, is_cv_included=True,
                                                 arrival_expectation="exact",
                                                 value_network_spec=QUADRATIC_VALUE_NETWORK_SPEC)
    batch = simulate(0)

    def value(features):
        return 3.0 + 2.0 * tensor_values(solver.value_network, features)

    action_values = agent._action_values(
        batch["states"], batch["feasible"], value, np.random.default_rng(0), solver.value_network, 4)
    distribution = arrival_distribution(env)
    expected = np.empty(len(batch["actions"]))
    for row in range(len(batch["actions"])):
        state = state_of(agent, batch, row)
        _, cost = atomic_step(agent, state, end_of_period(env))
        features = np.array([next_period_features(agent, state, arrival) for arrival in distribution])
        expected[row] = cost + gamma * np.asarray(list(distribution.values())) @ value(features).numpy()
    np.testing.assert_allclose(action_values[:, end_of_period(env)], expected, rtol=0, atol=1e-9)
    booking = action_values[:, :end_of_period(env)]
    np.testing.assert_allclose(
        booking,
        exact_agent._action_values(
            batch["states"], batch["feasible"], value, np.random.default_rng(0), exact.value_network, None)[
            :, :end_of_period(env)],
        rtol=0, atol=1e-9)


@pytest.mark.parametrize("spec_field, spec, match", [
    ("value_network_spec", {"hidden_sizes": [8], "width": 3}, "width"),
    ("value_network_spec", {"hidden_sizes": [8], "structure": "cubic_in_w"}, "structure"),
    ("policy_network_spec", {"hidden_sizes": [8], "structure": "quadratic_in_w"}, "structure"),
    ("policy_network_spec", {"hidden_sizes": [8], "structure": "atomic_costs"}, "structure"),
    ("value_network_spec", {"hidden_sizes": [8], "structure": "atomic_cost"}, "structure"),
])
def test_agent_rejects_an_unknown_field_or_structure_of_a_network_spec(env, spec_field, spec, match):
    with pytest.raises(ValueError, match=match):
        make_training_solver(env, **{spec_field: spec})


@pytest.mark.parametrize("spec, kind", [
    ({"hidden_sizes": []}, AffineNetwork),
    ({"structure": "affine"}, AffineNetwork),
    ({"hidden_sizes": [8, 8], "activation": "tanh"}, MLP),
    (QUADRATIC_VALUE_NETWORK_SPEC, QuadraticInWaitlistNetwork),
])
def test_value_network_is_of_the_kind_that_the_spec_gives(env, spec, kind):
    assert type(build_value_network(env, spec)) is kind


def test_affine_value_network_is_one_linear_layer(env):
    network = build_value_network(env, {"structure": "affine"})
    assert set(network.state_dict()) == {"0.weight", "0.bias"}
    assert _single_linear_layer(network) is network[0]


def test_affine_structure_with_hidden_layers_is_rejected(env):
    with pytest.raises(ValueError, match="hidden_sizes"):
        build_value_network(env, {"structure": "affine", "hidden_sizes": [8]})


def test_policy_network_is_an_mlp(env):
    assert type(build_policy_network(env, POLICY_NETWORK_SPEC)) is MLP


def test_policy_network_with_the_structure_atomic_cost_is_an_atomic_cost_network(env):
    assert type(build_policy_network(env, ATOMIC_COST_POLICY_NETWORK_SPEC)) is AtomicCostNetwork


def test_the_atomic_cost_network_subtracts_the_coefficient_times_the_atomic_costs_from_the_mlp_scores(env):
    agent = make_agent(env, policy_network_spec=ATOMIC_COST_POLICY_NETWORK_SPEC)
    network = agent.policy_network
    with torch.no_grad():
        network.cost_coefficient.fill_(0.7)
    unit = float(np.asarray(env.overtime_cost_coeffs, dtype=float)[0])
    rng = np.random.default_rng(5)
    checked = with_overtime = 0
    for state in [tight_state()] + [random_state(env, rng) for _ in range(40)]:
        features = state_features(agent, state)
        with torch.no_grad():
            scores, mlp_scores = network(features), network.mlp(features)
        for action in np.flatnonzero(feasible_mask(agent, state).numpy()):
            _, cost = atomic_step(agent, state, action)
            assert float(scores[action]) == pytest.approx(float(mlp_scores[action]) - 0.7 * cost / unit, abs=1e-9)
            checked += 1
            with_overtime += (action != agent.end_of_period_action
                              and cost > np.asarray(env.waiting_cost_coeffs, dtype=float).reshape(-1)[action])
    assert checked > 100 and with_overtime > 20


def test_the_atomic_cost_network_starts_as_the_mlp(env):
    network = build_policy_network(env, ATOMIC_COST_POLICY_NETWORK_SPEC, np.random.default_rng(3))
    mlp = build_policy_network(env, POLICY_NETWORK_SPEC, np.random.default_rng(3))
    assert float(network.cost_coefficient) == 0.0
    rng = np.random.default_rng(5)
    features = torch.cat([state_features(make_agent(env), random_state(env, rng))[None, :] for _ in range(20)])
    with torch.no_grad():
        np.testing.assert_array_equal(network(features).numpy(), mlp(features).numpy())


def test_the_cost_coefficient_is_saved_and_loaded_with_the_policy_coefficients(env):
    agent = make_agent(env, policy_network_spec=ATOMIC_COST_POLICY_NETWORK_SPEC)
    with torch.no_grad():
        agent.policy_network.cost_coefficient.fill_(0.7)
    coefficients = network_coefficients(agent.policy_network)
    assert float(coefficients["cost_coefficient"]) == 0.7
    loaded = make_agent(env, policy_network_spec=ATOMIC_COST_POLICY_NETWORK_SPEC, policy_coefficients=coefficients,
                        seed=1)
    features = state_features(agent, tight_state())
    with torch.no_grad():
        np.testing.assert_array_equal(loaded.policy_network(features).numpy(), agent.policy_network(features).numpy())
    del coefficients["cost_coefficient"]
    with pytest.raises(ValueError, match="cost_coefficient"):
        make_agent(env, policy_network_spec=ATOMIC_COST_POLICY_NETWORK_SPEC, policy_coefficients=coefficients)


def next_period_states(env, number):
    rng = np.random.default_rng(11)
    return np.array([np.concatenate(random_state(env, rng)) for _ in range(number)], dtype=float)


def tensor_values(network, features):
    with torch.no_grad():
        return network(torch.as_tensor(features)).squeeze(-1)


def network_values(network, features):
    return tensor_values(network, features).numpy()


def expectation_from_rows(agent, network, arrival_sample_number, states, rng):
    rows, weights = network.expectation_over_arrivals(
        torch.from_numpy(states), agent.feature_scale, agent.env.arrival_generator, arrival_sample_number, rng)
    assert rows.dtype == torch.float64 and (weights is None or weights.dtype == torch.float64)
    values = network_values(network, rows.reshape(-1, rows.shape[2])).reshape(rows.shape[:2])
    return values.mean(axis=1) if weights is None else values @ weights.numpy()


@pytest.mark.parametrize("spec", [
    {"structure": "affine"}, QUADRATIC_VALUE_NETWORK_SPEC, {"hidden_sizes": [8, 8], "activation": "tanh"}])
def test_expectation_over_the_arrival_vector_is_the_sum_over_every_arrival_vector(env, spec):
    agent, solver, _ = make_training_solver(env, value_network_spec=spec, arrival_expectation="exact")
    states = next_period_states(env, 6)
    distribution = arrival_distribution(env)
    vectors, probabilities = np.array(list(distribution)), np.array(list(distribution.values()))
    H = env.planning_horizon
    expected = []
    for state in states:
        arrived = np.repeat(state[None, :], len(vectors), axis=0)
        arrived[:, 2 * H:] += vectors
        expected.append(probabilities @ network_values(solver.value_network, arrived / agent.feature_scale))
    found = expectation_from_rows(agent, solver.value_network, None, states, np.random.default_rng(0))
    np.testing.assert_allclose(found, expected, rtol=0, atol=1e-9)


def test_expectation_with_sampled_arrival_vectors_is_the_average_over_the_drawn_vectors(env):
    agent, solver, _ = make_training_solver(env, value_network_spec={"hidden_sizes": [8, 8], "activation": "tanh"},
                                            arrival_sample_number=5)
    states = next_period_states(env, 6)
    drawn = env.arrival_generator.rvs(size=6 * 5, rng=np.random.default_rng(4)).reshape(6, 5, env.num_types)
    H = env.planning_horizon
    expected = []
    for state, vectors in zip(states, drawn):
        arrived = np.repeat(state[None, :], 5, axis=0)
        arrived[:, 2 * H:] += vectors
        expected.append(network_values(solver.value_network, arrived / agent.feature_scale).mean())
    found = expectation_from_rows(agent, solver.value_network, 5, states, np.random.default_rng(4))
    np.testing.assert_allclose(found, expected, rtol=0, atol=1e-9)


def test_simulate_without_the_penalty_takes_the_exact_expectation_for_the_quadratic_structure(env):
    agent, solver, simulate = make_training_solver(env, value_network_spec=QUADRATIC_VALUE_NETWORK_SPEC)
    batch = simulate(0)
    H, I = env.planning_horizon, env.num_types
    end_rows = np.flatnonzero(batch["end_of_period"])
    end_row_features, end_row_weights = next_period(agent, solver, batch, 4)
    assert end_row_features.shape == (len(end_rows), 1, 2 * H + I + I * (I + 1) // 2)
    assert end_row_weights is None
    distribution = arrival_distribution(env)
    found = network_values(solver.value_network, end_row_features[:, 0, :])
    for position, row in enumerate(end_rows[:5]):
        state = tuple(np.split(np.rint(batch["features"][row] * agent.feature_scale), [H, 2 * H]))
        features = np.array([next_period_features(agent, state, arrival) for arrival in distribution])
        expected = np.asarray(list(distribution.values())) @ network_values(solver.value_network, features)
        assert found[position] == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("keyword, value", [
    ("value_network_spec", VALUE_NETWORK_SPEC), ("sample_path_number", 4), ("is_cv_included", True),
    ("arrival_expectation", "exact"), ("V", {}), ("Q", {}), ("grb_env", None)])
def test_agent_takes_no_setting_that_only_training_needs(env, keyword, value):
    with pytest.raises(TypeError, match=keyword):
        AtomicActionAgent(env, env.discount_factor, POLICY_NETWORK_SPEC, **{keyword: value})


def test_agent_for_evaluation_has_no_value_network(env):
    agent = AtomicActionAgent(env, env.discount_factor, POLICY_NETWORK_SPEC)
    assert not hasattr(agent, "value_network")


@pytest.mark.parametrize("spec", [{"hidden_sizes": [], "activation": "bogus"}, {"activation": "bogus"}])
def test_value_network_with_an_unknown_activation_is_rejected(env, spec):
    with pytest.raises(ValueError, match="activation"):
        build_value_network(env, spec)


@pytest.mark.parametrize("spec", [{"structure": "affine"}, QUADRATIC_VALUE_NETWORK_SPEC])
def test_exact_expectation_needs_no_list_of_arrival_vectors_for_affine_and_quadratic(env, monkeypatch, spec):
    import decision_maker.atomic_action_agent as atomic_action_agent
    monkeypatch.setattr(atomic_action_agent, "_MAXIMUM_ARRIVAL_VECTORS", 1)
    batch = make_training_solver(env, is_cv_included=True, value_network_spec=spec)[2](0)
    exact_agent, exact, _ = make_training_solver(get_config_by_type("toy64").env, is_cv_included=True,
                                                 value_network_spec=spec, arrival_expectation="exact")
    sampled_agent, sampled, _ = make_training_solver(get_config_by_type("toy64").env, is_cv_included=True,
                                                     value_network_spec=spec)

    def value(features):
        return tensor_values(exact.value_network, features)

    np.testing.assert_allclose(
        exact_agent._action_values(
            batch["states"], batch["feasible"], value, np.random.default_rng(0), exact.value_network, None),
        sampled_agent._action_values(
            batch["states"], batch["feasible"], value, np.random.default_rng(0), sampled.value_network, 4),
        rtol=0, atol=1e-12)


def test_exact_expectation_of_an_mlp_needs_the_list_of_arrival_vectors(env, monkeypatch):
    import decision_maker.atomic_action_agent as atomic_action_agent
    monkeypatch.setattr(atomic_action_agent, "_MAXIMUM_ARRIVAL_VECTORS", 1)
    with pytest.raises(ValueError, match="arrival_expectation"):
        make_training_solver(env, is_cv_included=True, arrival_expectation="exact")


def dense_feasible(agent, regular_bookings, overtime_bookings, waitlist):
    overtime = np.maximum(
        regular_bookings[:, :, None] + np.asarray(agent.env.booking_mapping_matrix, dtype=float)[None, :, :]
        - agent.env.regular_capacity, 0.0)
    within_capacity = np.all(
        overtime_bookings[:, :, None] + overtime <= agent.env.overtime_capacity + 1e-9, axis=1)
    outstanding = waitlist[:, np.tile(np.arange(agent.env.num_types), agent.env.booking_window_size)] >= 1 - 1e-9
    end_of_period = np.ones((len(waitlist), 1), dtype=bool)
    return np.concatenate([within_capacity & outstanding, end_of_period], axis=1)


def capacity_states(env, rng, size):
    horizon, regular, overtime = env.planning_horizon, env.regular_capacity, env.overtime_capacity
    regular_bookings = rng.integers(0, regular + 1, size=(size, horizon)).astype(float)
    overtime_bookings = rng.integers(0, overtime + 1, size=(size, horizon)).astype(float)
    full_days = rng.random((size, horizon)) < 0.3
    regular_bookings[full_days] = regular
    overtime_bookings[full_days & (rng.random((size, horizon)) < 0.5)] = overtime
    nearly_full = rng.random((size, horizon)) < 0.2
    regular_bookings[nearly_full] = regular
    overtime_bookings[nearly_full] = np.maximum(overtime - rng.integers(1, 4, size=int(nearly_full.sum())), 0)
    last_days = np.arange(size) % 4 == 0
    regular_bookings[last_days, :horizon // 2] = 0.0
    overtime_bookings[last_days, :horizon // 2] = 0.0
    regular_bookings[last_days, -3:] = regular
    waitlist = rng.integers(0, 3, size=(size, env.num_types)).astype(float)
    waitlist[np.arange(size) % 5 == 0] = 0.0
    regular_bookings[0], overtime_bookings[0] = regular, overtime
    regular_bookings[1], overtime_bookings[1] = 0.0, 0.0
    return regular_bookings, overtime_bookings, waitlist


@pytest.mark.parametrize("config_type", ["toy64", "ejor"])
def test_feasible_mask_equals_the_mask_over_every_day_and_atomic_action(config_type):
    env = get_config_by_type(config_type).env
    agent = make_agent(env)
    states = capacity_states(env, np.random.default_rng(0), 400)
    expected = dense_feasible(agent, *states)
    assert 0 < expected[:, :-1].mean() < 1
    found = agent._feasible(torch.from_numpy(np.concatenate(states, axis=1)))
    assert found.dtype == torch.bool
    np.testing.assert_array_equal(found.numpy(), expected)


def dense_booking_action_values(agent, value, states, feasible):
    action_values = np.zeros((len(states), agent.end_of_period_action))
    rows, actions = np.nonzero(feasible.numpy()[:, :agent.end_of_period_action])
    next_states, costs = agent._book(states[rows], torch.from_numpy(actions))
    action_values[rows, actions] = (costs + value(next_states / agent.feature_scale)).numpy()
    return action_values


def agent_with_value_network(config_type, network_of):
    env = get_config_by_type(config_type).env
    agent = make_agent(env)
    network = network_of(env, agent)
    rng = np.random.default_rng(0)
    regular_bookings, overtime_bookings, waitlist = capacity_states(env, rng, 400)
    regular_bookings[2::7, :3] += 2.0
    states = torch.from_numpy(np.concatenate([regular_bookings, overtime_bookings, waitlist], axis=1))
    batch = {"states": states, "feasible": agent._feasible(states)}
    return agent, network, batch


def standardized_value(network, evaluated_rows):
    def value(features):
        evaluated_rows.append(len(features))
        return 5.8e5 + 3.0e4 * tensor_values(network, features)
    return value


@pytest.mark.parametrize("config_type", ["toy64", "ejor"])
def test_affine_booking_action_values_are_the_values_at_the_next_states_from_one_row_per_state(config_type):
    agent, network, batch = agent_with_value_network(
        config_type, lambda env, agent: AffineNetwork(len(agent.feature_scale), np.random.default_rng(3)))
    evaluated_rows = []
    value = standardized_value(network, evaluated_rows)
    end = agent.end_of_period_action
    expected = dense_booking_action_values(agent, value, batch["states"], batch["feasible"])
    evaluated_rows.clear()
    found = agent._action_values(batch["states"], batch["feasible"], value, np.random.default_rng(0), network, 4)
    assert found.dtype == torch.float64
    found = found[:, :end].numpy()
    booking = batch["feasible"][:, :end].numpy()
    assert booking.sum() > len(booking)
    np.testing.assert_array_less(
        np.abs(found - expected)[booking], 1e-12 * np.abs(expected)[booking])
    assert (found[~booking] == 0).all()
    states, features = len(booking), len(agent.feature_scale)
    assert sum(evaluated_rows) <= 2 * states + end + features + 1


@pytest.mark.parametrize("config_type", ["toy64", "ejor"])
def test_booking_action_values_without_a_closed_form_are_those_at_the_built_next_states(config_type):
    agent, network, batch = agent_with_value_network(
        config_type, lambda env, agent: build_value_network(env, VALUE_NETWORK_SPEC, np.random.default_rng(3)))
    value = standardized_value(network, [])
    end = agent.end_of_period_action
    found = agent._action_values(batch["states"], batch["feasible"], value, np.random.default_rng(0), network, 4)
    assert found.dtype == torch.float64
    np.testing.assert_array_equal(
        found[:, :end].numpy(), dense_booking_action_values(agent, value, batch["states"], batch["feasible"]))
