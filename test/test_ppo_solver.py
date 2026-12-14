import os
import sys
import types

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

torch = pytest.importorskip("torch")

from metaheuristic_algorithm.ppo_solver import (
    PPOSolver,
    _TRAINING_STREAM,
    advantage_estimates,
    clipped_objective,
    cost_to_go,
    last_rows_of_scenarios,
    martingale_cv,
    mean_and_standard_error,
)


def linear(inputs, outputs, weight, bias):
    layer = torch.nn.Linear(inputs, outputs).double()
    with torch.no_grad():
        layer.weight.copy_(torch.as_tensor(weight, dtype=torch.float64).reshape(outputs, inputs))
        layer.bias.copy_(torch.as_tensor(bias, dtype=torch.float64).reshape(outputs))
    return torch.nn.Sequential(layer)


def tensors(batch):
    """The batch as the simulation gives it to the solver: float64, int64 and bool tensors."""
    return {key: torch.as_tensor(np.asarray(value)) for key, value in batch.items()}


def make_solver(policy_network, value_network, **kwargs):
    options = dict(discount_factor=0.5, value_learning_rate=0.01, policy_learning_rate=0.05)
    options.update(kwargs)
    return PPOSolver(policy_network, value_network, **options)


def stand_in_agent(action_values=None, seed=0, end_of_period_action=1):
    """A small problem in place of an AtomicActionAgent: the seed, the feature scale of ones, the end-of-period
    action, the next-period states, of which the problem's value network gives the next-period features, and with
    the martingale control variate the action values."""
    return types.SimpleNamespace(
        seed=seed,
        feature_scale=torch.ones(1, dtype=torch.float64),
        end_of_period_action=end_of_period_action,
        _next_period_states=lambda states: states,
        env=types.SimpleNamespace(arrival_generator=None),
        _action_values=lambda states, feasible, value, rng, value_network, arrival_sample_number: action_values(
            states, feasible, value, rng))


def solve(solver, simulate, action_values=None, seed=0, end_of_period_action=1, **kwargs):
    """solver.solve with the sample paths of simulate(iteration) in place of those of the solver."""
    solver.simulate = lambda agent, *arguments: simulate(solver.iteration)
    settings = dict(max_iterations=1, clip_parameter=0.2, value_epochs=5, policy_epochs=5, batch_size=64,
                    verbose=False)
    settings.update(kwargs)
    return solver.solve(stand_in_agent(action_values, seed, end_of_period_action), None, None, None, **settings)


def test_cost_to_go_on_a_path_of_two_periods():
    # scenario 0: period 1 with atomic costs 3, 5, 7 and period 2 with atomic costs 11, 13
    # scenario 1: one period with atomic cost 2
    # scenario 2: three periods with one atomic cost each
    costs = np.array([3.0, 5.0, 7.0, 11.0, 13.0, 2.0, 1.0, 10.0, 100.0])
    weights = np.array([1.0, 1.0, 1.0, 1.1, 1.1, 1.0, 1.0, 0.5, 2.0])
    scenarios = np.array([0, 0, 0, 0, 0, 1, 2, 2, 2])
    expected = np.array([
        3 + 5 + 7 + 1.1 * (11 + 13),
        5 + 7 + 1.1 * (11 + 13),
        7 + 1.1 * (11 + 13),
        11 + 13,
        13,
        2,
        1 + 0.5 * 10 + 2.0 * 100,
        10 + (2.0 / 0.5) * 100,
        100,
    ])
    found = cost_to_go(*(torch.as_tensor(array) for array in (costs, weights, scenarios)))
    assert found.dtype == torch.float64
    np.testing.assert_allclose(found.numpy(), expected)


def test_last_rows_of_scenarios_marks_the_row_before_every_change_of_scenario_and_the_last_row():
    scenarios = torch.tensor([0, 0, 0, 1, 2, 2], dtype=torch.int64)
    assert last_rows_of_scenarios(scenarios).tolist() == [False, False, True, True, False, True]


def test_mean_and_standard_error_of_the_costs():
    assert mean_and_standard_error(torch.tensor([1.0, 3.0], dtype=torch.float64)) == pytest.approx((2.0, 1.0))
    assert mean_and_standard_error(torch.tensor([5.0], dtype=torch.float64)) == (5.0, 0.0)


def test_advantage_estimates_in_the_two_cases():
    # rows: booking, booking, end of period, booking, end of period
    values = np.array([10.0, 8.0, 5.0, 20.0, 4.0])
    costs = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    end_of_period = np.array([False, False, True, False, True])
    next_period_values = np.array([30.0, 40.0])
    advantages = advantage_estimates(*(torch.as_tensor(array) for array in (
        values, costs, end_of_period, next_period_values)), discount_factor=0.9)
    assert advantages.dtype == torch.float64
    advantages = advantages.numpy()
    expected = np.array([
        1 + 8 - 10,
        2 + 5 - 8,
        3 + 0.9 * 30 - 5,
        4 + 4 - 20,
        5 + 0.9 * 40 - 4,
    ])
    np.testing.assert_allclose(advantages, expected)


def test_solver_estimates_advantages_with_an_affine_value_function_approximation():
    value_network = linear(2, 1, [2.0, -1.0], [0.5])
    solver = make_solver(linear(2, 3, np.zeros((3, 2)), np.zeros(3)), value_network, discount_factor=0.9)
    features = torch.tensor([[1.0, 0.0], [0.0, 1.0], [2.0, 2.0]], dtype=torch.float64)
    costs = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    # the third row ends its period
    actions = torch.tensor([0, 0, 1])
    # one end-of-period row with two sampled arrivals
    next_period_features = torch.tensor([[[1.0, 1.0], [3.0, 1.0]]], dtype=torch.float64)
    next_period_weights = None

    def expectation_over_arrivals(next_period_states, feature_scale, generator, sample_number, rng):
        return next_period_features, next_period_weights

    value_network.expectation_over_arrivals = expectation_over_arrivals
    value = lambda x: 0.5 + 2 * x[0] - x[1]
    np.testing.assert_allclose(solver.value(features), [2.5, -0.5, 2.5])
    expected = np.array([
        1 + value([0, 1]) - value([1, 0]),
        2 + value([2, 2]) - value([0, 1]),
        3 + 0.9 * (value([1, 1]) + value([3, 1])) / 2 - value([2, 2]),
    ])
    np.testing.assert_allclose(solver.estimate_advantages(stand_in_agent(), features, features, actions, costs, None),
                               expected)
    # the exact expectation: the arrival vectors of a row have the weights that the value network gives
    next_period_weights = torch.tensor([0.25, 0.75], dtype=torch.float64)
    expected[2] = 3 + 0.9 * (0.25 * value([1, 1]) + 0.75 * value([3, 1])) - value([2, 2])
    np.testing.assert_allclose(solver.estimate_advantages(stand_in_agent(), features, features, actions, costs, None),
                               expected)


def test_clipped_objective_in_its_four_cases():
    ratios = torch.tensor([0.5, 1.5, 0.5, 1.5, 3.0], dtype=torch.float64, requires_grad=True)
    advantages = torch.tensor([2.0, 2.0, -2.0, -2.0, 0.0], dtype=torch.float64)
    weights = torch.tensor([1.0, 1.0, 2.0, 0.5, 1.0], dtype=torch.float64)
    objective = clipped_objective(ratios, advantages, weights, clip_parameter=0.2)
    # nonnegative advantage: max(ratio, 1 - 0.2). negative advantage: min(ratio, 1 + 0.2).
    expected = 1.0 * 0.8 * 2.0 + 1.0 * 1.5 * 2.0 + 2.0 * 0.5 * (-2.0) + 0.5 * 1.2 * (-2.0) + 0.0
    assert objective.item() == pytest.approx(expected)
    objective.backward()
    # a ratio that was replaced no longer changes the objective
    np.testing.assert_allclose(ratios.grad.numpy(), [0.0, 2.0, -4.0, 0.0, 0.0])


class TwoActionProblem:
    """One state and two actions of cost 0 and 1. Every scenario has one period with two atomic steps: the choice
    of action 0 or 1, and then the end-of-period action 2 of cost 0, the only feasible action there. Both rows have
    the feature 1."""

    def __init__(self, policy_network, scenario_number=256, seed=0):
        self.policy_network = policy_network
        self.scenario_number = scenario_number
        self.seed = seed

    def probabilities(self):
        """The probabilities of actions 0 and 1 at the choice."""
        with torch.no_grad():
            scores = self.policy_network(torch.ones(1, dtype=torch.float64))
            return torch.softmax(scores[:2], dim=-1).numpy()

    def simulate(self, iteration):
        rng = np.random.default_rng([self.seed, iteration])
        probabilities = self.probabilities()
        size = self.scenario_number
        choices = (rng.random(size) < probabilities[1]).astype(int)
        # row 2 s is the choice of scenario s and row 2 s + 1 its end-of-period action
        actions = np.stack([choices, np.full(size, 2)], axis=1).reshape(-1)
        end_of_period = actions == 2
        # states, feasible, actions, log_probabilities, costs, scenario_index, weights
        return tuple(torch.as_tensor(array) for array in (
            np.ones((2 * size, 1)),
            np.where(end_of_period[:, None], [False, False, True], [True, True, False]),
            actions,
            np.log(np.where(end_of_period, 1.0, probabilities[np.minimum(actions, 1)])),
            np.where(end_of_period, 0.0, actions),
            np.repeat(np.arange(size), 2),
            np.ones(2 * size),
        ))

    def expectation_over_arrivals(self, next_period_states, feature_scale, generator, sample_number, rng):
        """The next-period features of the value network: one arrival vector with the feature 1 per row that ends
        its period."""
        return torch.ones((len(next_period_states), 1, 1), dtype=torch.float64), None


def two_action_solver(seed=0, **kwargs):
    torch.manual_seed(seed)
    policy_network = torch.nn.Sequential(torch.nn.Linear(1, 3)).double()
    value_network = torch.nn.Sequential(torch.nn.Linear(1, 1)).double()
    problem = TwoActionProblem(policy_network, seed=seed)
    value_network.expectation_over_arrivals = problem.expectation_over_arrivals
    solver = make_solver(policy_network, value_network, **kwargs)
    return problem, solver


def test_probability_of_the_cheaper_action_increases():
    problem, solver = two_action_solver()
    before = problem.probabilities()[0]
    result = solve(solver, problem.simulate, end_of_period_action=2, max_iterations=5)
    after = problem.probabilities()[0]
    assert after > before + 0.05
    assert result["finished"]
    assert result["iteration"] == 5

    log = result["log"]
    assert [row["iteration"] for row in log] == [1, 2, 3, 4, 5]
    for row in log:
        assert set(row) >= {"iteration", "seconds", "policy_cost", "policy_cost_standard_error",
                            "value_fit", "clipped_objective", "visited_pairs"}
        assert row["visited_pairs"] == 2 * 256
        assert 0 <= row["policy_cost"] <= 1
        assert row["policy_cost_standard_error"] > 0
    # the policy cost of this problem is the probability of the action of cost 1
    assert log[-1]["policy_cost"] < log[0]["policy_cost"]


def test_first_log_row_reports_the_simulated_policy_cost():
    problem, solver = two_action_solver()
    _, _, actions, _, costs, _, _ = problem.simulate(0)
    # the cost of a scenario is the cost of its choice
    costs = costs.numpy()[actions.numpy() != 2]
    result = solve(solver, problem.simulate, end_of_period_action=2)
    row = result["log"][0]
    assert row["policy_cost"] == pytest.approx(costs.mean())
    assert row["policy_cost_standard_error"] == pytest.approx(costs.std(ddof=1) / np.sqrt(len(costs)))


def test_affine_value_function_approximation_is_fitted_exactly():
    rng = np.random.default_rng(0)
    features = rng.normal(size=(40, 3))
    targets = 1000.0 + features @ np.array([300.0, -200.0, 50.0])

    def simulate(iteration):
        size = len(features)
        # states, feasible, actions, log_probabilities, costs, scenario_index, weights. One period with one atomic
        # step, the end-of-period action 0, per scenario, so the policy-path cost is the atomic cost.
        return tuple(torch.as_tensor(array) for array in (
            features, np.ones((size, 2), dtype=bool), np.zeros(size, dtype=int), np.full(size, np.log(0.5)), targets,
            np.arange(size), np.ones(size)))

    torch.manual_seed(0)
    policy_network = torch.nn.Sequential(torch.nn.Linear(3, 2)).double()
    value_network = torch.nn.Sequential(torch.nn.Linear(3, 1)).double()
    # the next-period features of a row are its features
    value_network.expectation_over_arrivals = lambda states, scale, generator, number, rng: (states[:, None, :], None)
    solver = make_solver(policy_network, value_network)
    result = solve(solver, simulate, end_of_period_action=0, value_epochs=0)
    np.testing.assert_allclose(solver.value(torch.as_tensor(features)).numpy(), targets, rtol=1e-9)
    assert result["log"][0]["value_fit"] == pytest.approx(0.0, abs=1e-6)


def test_value_network_with_a_hidden_layer_is_fitted_by_gradient_steps():
    rng = np.random.default_rng(0)
    features = rng.normal(size=(256, 2))
    targets = 5000.0 + 800.0 * np.tanh(features[:, 0]) - 300.0 * features[:, 1]

    def simulate(iteration):
        size = len(features)
        # states, feasible, actions, log_probabilities, costs, scenario_index, weights
        return tuple(torch.as_tensor(array) for array in (
            features, np.ones((size, 2), dtype=bool), np.zeros(size, dtype=int), np.full(size, np.log(0.5)), targets,
            np.arange(size), np.ones(size)))

    torch.manual_seed(0)
    policy_network = torch.nn.Sequential(torch.nn.Linear(2, 2)).double()
    value_network = torch.nn.Sequential(
        torch.nn.Linear(2, 16), torch.nn.Tanh(), torch.nn.Linear(16, 1)).double()
    # the next-period features of a row are its features
    value_network.expectation_over_arrivals = lambda states, scale, generator, number, rng: (states[:, None, :], None)
    solver = make_solver(policy_network, value_network, value_learning_rate=0.01)
    result = solve(solver, simulate, end_of_period_action=0, max_iterations=3, value_epochs=200, batch_size=256)
    total = np.sum((targets - targets.mean()) ** 2)
    # the fit explains most of the variation although the targets are in the thousands
    assert result["log"][-1]["value_fit"] < 0.05 * total
    assert result["log"][-1]["value_fit"] == pytest.approx(
        np.sum((solver.value(torch.as_tensor(features)).numpy() - targets) ** 2))


def test_resumed_training_equals_uninterrupted_training():
    problem, solver = two_action_solver()
    full = solve(solver, problem.simulate, end_of_period_action=2, max_iterations=4, checkpoint_every=1)

    class Interrupted(Exception):
        pass

    saved = []

    def checkpoint(state):
        saved.append(state)
        if state["iteration"] == 2:
            raise Interrupted

    problem, solver = two_action_solver()
    with pytest.raises(Interrupted):
        solve(solver, problem.simulate, end_of_period_action=2, max_iterations=4, checkpoint_every=1,
              checkpoint=checkpoint)
    state = saved[-1]
    assert state["iteration"] == 2
    assert not state["finished"]

    saved.clear()
    problem, solver = two_action_solver(seed=0)
    resumed = solve(solver, problem.simulate, end_of_period_action=2, max_iterations=4, checkpoint_every=1,
                    checkpoint=saved.append, state=state)
    assert [entry["iteration"] for entry in saved] == [3, 4]
    assert resumed["finished"]
    assert [row["iteration"] for row in resumed["log"]] == [1, 2, 3, 4]
    for key in ("policy_coefficients", "value_coefficients"):
        assert set(resumed[key]) == set(full[key])
        for name in full[key]:
            np.testing.assert_allclose(resumed[key][name], full[key][name], rtol=1e-12, atol=1e-12)


def test_checkpoint_is_called_every_checkpoint_every_iterations_and_at_the_end():
    saved = []
    problem, solver = two_action_solver()
    solve(solver, problem.simulate, end_of_period_action=2, max_iterations=5, checkpoint_every=2,
          checkpoint=saved.append)
    assert [state["iteration"] for state in saved] == [2, 4, 5]
    assert [state["finished"] for state in saved] == [False, False, True]
    for state in saved:
        assert set(state) >= {"policy_coefficients", "value_coefficients", "optimizer_state",
                              "iteration", "finished", "log"}
        assert all(isinstance(value, np.ndarray) for value in state["policy_coefficients"].values())
        assert all(isinstance(value, np.ndarray) for value in state["value_coefficients"].values())
    # a saved state is a copy, so later iterations do not change it
    assert len(saved[0]["log"]) == 2


def test_finished_state_is_not_trained_again():
    problem, solver = two_action_solver()
    finished = solve(solver, problem.simulate, end_of_period_action=2, max_iterations=2)
    calls = []

    def simulate(iteration):
        calls.append(iteration)
        raise AssertionError("a finished training was simulated again")

    torch.manual_seed(1)
    policy_network = torch.nn.Sequential(torch.nn.Linear(1, 3)).double()
    value_network = torch.nn.Sequential(torch.nn.Linear(1, 1)).double()
    solver = make_solver(policy_network, value_network)
    result = solve(solver, simulate, max_iterations=2, state=finished)
    assert calls == []
    assert result["iteration"] == 2
    for name, value in finished["policy_coefficients"].items():
        np.testing.assert_array_equal(result["policy_coefficients"][name], value)


def test_solve_defines_one_generator_from_the_seed():
    problem, solver = two_action_solver(seed=3)
    generators, generator_states = [], []

    def simulate(iteration):
        generators.append(solver.rng)
        generator_states.append(solver.rng.bit_generator.state)
        return problem.simulate(iteration)

    solve(solver, simulate, seed=3, end_of_period_action=2, max_iterations=3)
    # the same generator in every iteration, and at the first simulation, before any draw, the one of the seed
    assert len(generators) == 3 and all(generator is generators[0] for generator in generators)
    assert generator_states[0] == np.random.default_rng([3, 0, _TRAINING_STREAM]).bit_generator.state


def test_saved_state_holds_the_state_of_the_generator():
    problem, solver = two_action_solver()
    # policy_epochs=5, so the gradient steps draw their batches
    state = solve(solver, problem.simulate, end_of_period_action=2, max_iterations=2)
    assert state["rng_state"] == solver.rng.bit_generator.state
    _, other = two_action_solver(seed=1)
    other.load_state(state)
    assert np.array_equal(other.rng.random(4), solver.rng.random(4))


# ----- PPO algorithm with the penalty -----

def test_martingale_cv_on_a_path_of_two_periods():
    # scenario 0: period 1 with the rows 0, 1, 2 and period 2 with the rows 3, 4. scenario 1: one row.
    mean_action_values = np.array([50.0, 40.0, 30.0, 20.0, 10.0, 7.0])
    selected_action_values = np.array([44.0, 33.0, 30.0, 17.0, 10.0, 7.0])
    costs = np.array([3.0, 5.0, 7.0, 11.0, 13.0, 2.0])
    values = np.array([45.0, 38.0, 25.0, 22.0, 9.0, 6.0])
    end_of_period = np.array([False, False, True, False, True, True])
    weights = np.array([1.0, 1.0, 1.0, 1.1, 1.1, 1.0])
    scenarios = np.array([0, 0, 0, 0, 0, 1])
    expected = np.array([
        50 - 3 - (44 - 3),  # booking action: the action value of the selected action minus its atomic cost
        40 - 5 - (33 - 5),
        30 - 7 - 1.1 * 22,  # end-of-period action, and the sample path continues: the value function approximation
        20 - 11 - (17 - 11),  # at the first state of the next period
        10 - 13,  # end-of-period action, and the sample path terminates
        7 - 2,
    ])
    found = martingale_cv(*(torch.as_tensor(array) for array in (
        mean_action_values, selected_action_values, costs, values, end_of_period, weights, scenarios)))
    assert found.dtype == torch.float64
    np.testing.assert_allclose(found.numpy(), expected)


def test_penalized_policy_path_cost_is_the_value_plus_the_mean_advantage_estimates_from_the_row_on():
    rng = np.random.default_rng(0)
    rows_per_period = [[2, 1, 3], [1], [4, 2], [1, 1, 1, 2]]
    scenarios = np.concatenate([np.full(sum(periods), scenario) for scenario, periods in enumerate(rows_per_period)])
    periods = np.concatenate([np.repeat(np.arange(1, len(periods) + 1), periods) for periods in rows_per_period])
    # the last row of every period ends it
    end_of_period = np.concatenate([np.arange(1, rows + 1) == rows for periods in rows_per_period for rows in periods])
    weights = 1.1 ** (periods - 1.0)
    rows = len(scenarios)
    costs, values = rng.uniform(0, 10, size=rows), rng.uniform(20, 60, size=rows)
    mean_action_values = values + rng.normal(0, 5, size=rows)
    # the action value of a selected booking action is its atomic cost plus the value at the next state
    selected_action_values = costs + np.append(values[1:], 0.0)
    scenarios, end_of_period, weights, costs, values, mean_action_values, selected_action_values = (
        torch.as_tensor(array) for array in (
            scenarios, end_of_period, weights, costs, values, mean_action_values, selected_action_values))
    penalized = cost_to_go(
        costs + martingale_cv(mean_action_values, selected_action_values, costs, values, end_of_period, weights,
                              scenarios), weights, scenarios)
    np.testing.assert_allclose(penalized, values + cost_to_go(mean_action_values - values, weights, scenarios))
    # without the martingale control variate it is the policy-path cost
    assert not np.allclose(penalized, cost_to_go(costs, weights, scenarios))


class TwoStepProblem:
    """State 0 has a booking action of cost 1, which leads to state 1, and the end-of-period action of cost 4.
    State 1 has the end-of-period action of cost 2 only. Every scenario has one period, after which its sample
    path terminates. The feature of a state is its number. The policy network gives the scores of the two
    atomic actions, booking first, and action 1 ends the period. With the martingale control variate the simulation
    gives the log probabilities of both atomic actions."""

    def __init__(self, policy_network, scenario_number=64, seed=0, is_cv_included=False):
        self.policy_network = policy_network
        self.scenario_number = scenario_number
        self.seed = seed
        self.is_cv_included = is_cv_included
        self.events = []
        self.batches = []
        self.step_1 = []

    def booking_probability(self):
        with torch.no_grad():
            scores = self.policy_network(torch.zeros(1, dtype=torch.float64))
            return torch.softmax(scores, dim=-1).numpy()[0]

    def simulate(self, iteration):
        self.events.append("simulate")
        rng = np.random.default_rng([self.seed, iteration])
        booking = self.booking_probability()
        columns = {key: [] for key in ("features", "feasible", "actions", "action_probabilities", "costs", "scenarios")}

        def row(scenario, state, action, probabilities, cost):
            columns["features"].append([float(state)])
            columns["feasible"].append([state == 0, True])
            columns["actions"].append(action)
            columns["action_probabilities"].append(probabilities)
            columns["costs"].append(cost)
            columns["scenarios"].append(scenario)

        for scenario in range(self.scenario_number):
            if rng.random() < booking:
                row(scenario, 0, 0, [booking, 1 - booking], 1.0)
                row(scenario, 1, 1, [0.0, 1.0], 2.0)
            else:
                row(scenario, 0, 1, [booking, 1 - booking], 4.0)
        batch = {key: np.array(values) for key, values in columns.items()}
        size = len(batch["actions"])
        batch["probabilities"] = batch["action_probabilities"][np.arange(size), batch["actions"]]
        batch["weights"] = np.ones(size)
        batch["end_of_period"] = batch["actions"] == 1
        batch = tensors(batch)
        self.batches.append(batch)
        log_probabilities = torch.log(batch["action_probabilities"] if self.is_cv_included else batch["probabilities"])
        return (batch["features"], batch["feasible"], batch["actions"], log_probabilities, batch["costs"],
                batch["scenarios"], batch["weights"])

    def expectation_over_arrivals(self, next_period_states, feature_scale, generator, sample_number, rng):
        """The sample path terminates after the period, so Step 3 of the algorithm without the penalty adds
        nothing: one arrival vector with the feature 0 per row that ends its period."""
        return torch.zeros((len(next_period_states), 1, 1), dtype=torch.float64), None

    def action_values(self, states, feasible, value, rng):
        """Booking in state 0: 1 plus the value function approximation at state 1. End of period: the cost."""
        self.events.append("action_values")
        action_values = torch.zeros((len(states), 2), dtype=torch.float64)
        action_values[states[:, 0] == 0, 0] = 1.0 + value(torch.ones((1, 1), dtype=torch.float64))[0]
        action_values[:, 1] = torch.where(states[:, 0] == 0, 4.0, 2.0)
        self.step_1.append({"action_values": action_values, "values": value(states)})
        return action_values


def two_step_solver(seed=0, value_network=None, **kwargs):
    torch.manual_seed(seed)
    policy_network = torch.nn.Sequential(torch.nn.Linear(1, 2)).double()
    if value_network is None:
        value_network = torch.nn.Sequential(torch.nn.Linear(1, 8), torch.nn.Tanh(), torch.nn.Linear(8, 1)).double()
    problem = TwoStepProblem(policy_network, seed=seed, is_cv_included=kwargs.get("is_cv_included", False))
    value_network.expectation_over_arrivals = problem.expectation_over_arrivals
    solver = make_solver(policy_network, value_network, **kwargs)
    fit, update = solver.fit_value_function, solver.update_policy
    problem.fitted, problem.advantages = [], []

    def recording_fit(features, targets, value_epochs, batch_size, update_threads):
        problem.events.append("fit")
        problem.fitted.append(np.array(targets, dtype=float))
        return fit(features, targets, value_epochs, batch_size, update_threads)

    def recording_update(features, feasible, actions, log_probabilities, advantages, weights, *arguments):
        problem.advantages.append(advantages)
        return update(features, feasible, actions, log_probabilities, advantages, weights, *arguments)

    solver.fit_value_function = recording_fit
    solver.update_policy = recording_update
    return problem, solver


def test_penalty_generated_by_the_value_function_of_the_policy_removes_the_noise():
    # With the booking probability p, the value function is 2 at state 1 and 3p + 4(1 - p) at state 0.
    problem, solver = two_step_solver(is_cv_included=True, value_network=linear(1, 1, [0.0], [0.0]))
    booking = problem.booking_probability()
    value_at_0 = 3 * booking + 4 * (1 - booking)
    with torch.no_grad():
        solver.value_network[0].weight.fill_(2 - value_at_0)
        solver.value_network[0].bias.fill_(value_at_0)
    solve(solver, problem.simulate, problem.action_values)
    batch = problem.batches[0]
    states, actions = batch["features"][:, 0].numpy(), batch["actions"].numpy()
    assert {0.0, 1.0} == set(states) and {0, 1} == set(actions[states == 0])
    # Step 2 fits the penalized policy-path costs at the first states of the periods, here the rows at state 0
    penalized_costs = problem.fitted[0]
    first_parts, second_parts = (part.numpy() for part in problem.advantages[0])
    value_function = np.where(states == 0, value_at_0, 2.0)
    assert len(penalized_costs) == (states == 0).sum()
    # the policy-path cost depends on the selected actions, and the penalized policy-path cost does not
    assert cost_to_go(batch["costs"], batch["weights"], batch["scenarios"]).numpy()[states == 0].std() > 0.1
    np.testing.assert_allclose(penalized_costs, value_at_0)
    # the second part of the advantage estimate, the penalized policy-path cost minus the mean action value, vanishes
    np.testing.assert_allclose(second_parts, 0.0, atol=1e-9)
    # the advantage estimate of Step 3 is then the action value function minus the value function
    rows = np.arange(len(states))
    estimates = first_parts[rows, actions] + second_parts
    action_value_function = np.where(states == 1, 2.0, np.where(actions == 0, 3.0, 4.0))
    np.testing.assert_allclose(estimates, action_value_function - value_function, atol=1e-9)


def test_objective_of_step_3_with_the_penalty():
    # The policy network gives the probabilities (1/8, 2/8, 5/8), and (1/3, 2/3) where the third action is not feasible.
    policy_network = linear(1, 3, np.zeros((3, 1)), np.log([1.0, 2.0, 5.0]))
    solver = make_solver(policy_network, linear(1, 1, [0.0], [0.0]), is_cv_included=True)
    feasible = np.array([[True, True, True], [True, True, False], [True, True, True], [True, True, True]])
    old = np.array([[0.25, 0.25, 0.5], [0.5, 0.5, 0.0], [0.125, 0.5, 0.375], [0.25, 0.25, 0.5]])
    new = np.array([[1, 2, 5], [8 / 3, 16 / 3, 0], [1, 2, 5], [1, 2, 5]]) / 8
    action_values = np.array([[10.0, 4.0, 7.0], [2.0, 6.0, 0.0], [8.0, 1.0, 5.0], [10.0, 4.0, 7.0]])
    batch = {
        "features": np.ones((4, 1)),
        "feasible": feasible,
        "actions": np.array([0, 1, 1, 2]),
        "action_probabilities": old,
        "weights": np.array([1.0, 1.0, 2.0, 0.5]),
    }
    values = np.array([20.0, 20.0, 20.0, 20.0])
    step_1 = {
        "values": values,
        "action_values": action_values,
        "mean_action_values": (old * action_values).sum(axis=1),
        # the penalized policy-path cost minus the value function approximation: 2, -3, -1, 1.5
        "penalized_costs": values + np.array([2.0, -3.0, -1.0, 1.5]),
    }
    batch, step_1 = tensors(batch), tensors(step_1)
    advantages = (step_1["action_values"] - step_1["mean_action_values"][:, None],
                  step_1["penalized_costs"] - step_1["values"])
    objective = solver.update_policy(
        batch["features"], batch["feasible"], batch["actions"], torch.log(batch["action_probabilities"]), advantages,
        batch["weights"], clip_parameter=0.2, policy_epochs=0, batch_size=64,
        update_threads=1)
    batch, step_1 = ({key: value.numpy() for key, value in table.items()} for table in (batch, step_1))

    positive = lambda number: max(number, 0.0)
    expected = 0.0
    for row in range(4):
        total = 0.0
        for action in np.flatnonzero(feasible[row]):
            ratio = new[row, action] / old[row, action]
            first_part = action_values[row, action] - step_1["mean_action_values"][row]
            total += old[row, action] * (
                positive(first_part) * max(ratio, 0.8) - positive(-first_part) * min(ratio, 1.2))
        selected = batch["actions"][row]
        ratio = new[row, selected] / old[row, selected]
        second_part = step_1["penalized_costs"][row] - values[row]
        total += positive(second_part) * max(ratio, 0.8) - positive(-second_part) * min(ratio, 1.2)
        expected += batch["weights"][row] * total
    assert objective == pytest.approx(expected)
    # the ratios of the selected actions are below 1 - 0.2, above 1 + 0.2, below 1 - 0.2, and above 1 + 0.2
    np.testing.assert_allclose(new[np.arange(4), batch["actions"]] / old[np.arange(4), batch["actions"]],
                               [0.5, 4 / 3, 0.5, 1.25])


def test_first_iteration_with_the_penalty_computes_the_action_values_once_before_the_fit():
    # the initial value network: 2.5 at state 0 and 4 at state 1
    problem, solver = two_step_solver(is_cv_included=True, value_network=linear(1, 1, [1.5], [2.5]))
    booking = problem.booking_probability()
    solve(solver, problem.simulate, problem.action_values)
    assert problem.events == ["simulate", "action_values", "fit"]
    batch = problem.batches[0]
    states, actions = batch["features"][:, 0].numpy(), batch["actions"].numpy()
    # Step 1 takes the value function approximation of the initial value network
    np.testing.assert_allclose(problem.step_1[0]["values"], 2.5 + 1.5 * states)
    assert problem.step_1[0]["values"].dtype == torch.float64
    # the mean action value at state 0 is p (1 + 4) + (1 - p) 4, and at state 1 it is 2. The penalized policy-path
    # cost of a row is the sum of the mean action value minus the value at the next state of the scenario.
    mean_action_value_at_0 = booking * (1 + 4.0) + (1 - booking) * 4.0
    expected = np.where(states == 1, 2.0, np.where(actions == 0, mean_action_value_at_0 - 4.0 + 2.0,
                                                   mean_action_value_at_0))
    # Step 2 fits the penalized policy-path costs of this Step 1 at the first states of the periods
    np.testing.assert_allclose(problem.fitted[0], expected[states == 0])
    assert not np.allclose(expected, cost_to_go(batch["costs"], batch["weights"], batch["scenarios"]))
    # and the fitted value function approximation is not the initial one
    assert not np.allclose(solver.value(batch["features"]), problem.step_1[0]["values"])


def test_later_iteration_with_the_penalty_computes_the_action_values_once_before_the_fit():
    problem, solver = two_step_solver(is_cv_included=True)
    result = solve(solver, problem.simulate, problem.action_values, max_iterations=2)
    assert problem.events == ["simulate", "action_values", "fit", "simulate", "action_values", "fit"]
    step_1 = problem.step_1[1]
    batch, action_values, values = problem.batches[1], step_1["action_values"], step_1["values"]
    # the penalized policy-path cost term by term: the atomic costs plus the martingale control variate from the row to
    # the end of the scenario
    mean_action_values = (batch["action_probabilities"] * action_values).sum(axis=1)
    expected = np.zeros(len(values))
    for row in range(len(values)):
        later = row
        while True:
            last = later + 1 == len(values) or batch["scenarios"][later + 1] != batch["scenarios"][later]
            value_at_next_state = 0.0 if last else values[later + 1]
            martingale_cv = mean_action_values[later] - batch["costs"][later] - value_at_next_state
            expected[row] += batch["costs"][later] + martingale_cv
            if last:
                break
            later += 1
    states = batch["features"][:, 0].numpy()
    np.testing.assert_allclose(problem.fitted[1], expected[states == 0])
    assert not np.allclose(expected, cost_to_go(batch["costs"], batch["weights"], batch["scenarios"]))

    first_rows = np.flatnonzero(np.append(True, batch["scenarios"][1:] != batch["scenarios"][:-1]))
    row = result["log"][1]
    policy_path_costs = cost_to_go(batch["costs"], batch["weights"], batch["scenarios"])[first_rows]
    assert row["policy_cost"] == pytest.approx(policy_path_costs.mean())
    assert row["penalized_policy_cost"] == pytest.approx(expected[first_rows].mean())
    assert row["penalized_policy_cost_standard_error"] == pytest.approx(
        expected[first_rows].std(ddof=1) / np.sqrt(len(first_rows)))
    assert np.isfinite(row["clipped_objective"])
    # the explained variance of the value function approximation of Step 1 at the first states of the periods
    penalized = expected[states == 0]
    assert row["explained_variance"] == pytest.approx(
        1 - (penalized - values.numpy()[states == 0]).var() / penalized.var())


def test_booking_probability_increases_with_the_penalty():
    # booking costs 1 + 2 and the end-of-period action costs 4
    problem, solver = two_step_solver(is_cv_included=True)
    before = problem.booking_probability()
    solve(solver, problem.simulate, problem.action_values, max_iterations=5)
    assert problem.booking_probability() > before + 0.05


def test_solver_without_the_penalty_computes_no_action_values_of_all_atomic_actions():
    problem, solver = two_step_solver()
    result = solve(solver, problem.simulate, max_iterations=2)
    assert problem.events == ["simulate", "fit", "simulate", "fit"]
    assert all("penalized_policy_cost" not in row for row in result["log"])


def test_step_1_gives_the_policy_path_costs_and_with_the_penalty_the_penalized_ones():
    def policy_costs(batch):
        """The policy-path costs of a batch at the first state of every scenario."""
        scenarios = batch["scenarios"].numpy()
        first_rows = np.flatnonzero(np.append(True, scenarios[1:] != scenarios[:-1]))
        return cost_to_go(batch["costs"], batch["weights"], batch["scenarios"]).numpy()[first_rows]

    problem, solver = two_step_solver()
    result = solve(solver, problem.simulate, max_iterations=2)
    for iteration, batch in enumerate(problem.batches):
        # Step 2 fits the policy-path costs, and the log reports them
        np.testing.assert_allclose(problem.fitted[iteration],
                                   cost_to_go(batch["costs"], batch["weights"], batch["scenarios"]))
        assert result["log"][iteration]["policy_cost"] == pytest.approx(policy_costs(batch).mean())
        assert "penalized_policy_cost" not in result["log"][iteration]
    assert "action_values" not in problem.events

    # the initial value network: 2.5 at state 0 and 4 at state 1
    problem, solver = two_step_solver(is_cv_included=True, value_network=linear(1, 1, [1.5], [2.5]))
    result = solve(solver, problem.simulate, problem.action_values, max_iterations=2)
    # the action values once per iteration, also after a fit
    assert problem.events == ["simulate", "action_values", "fit", "simulate", "action_values", "fit"]
    for iteration, batch in enumerate(problem.batches):
        assert result["log"][iteration]["policy_cost"] == pytest.approx(policy_costs(batch).mean())
        assert "penalized_policy_cost" in result["log"][iteration]
    # the second part of the advantage estimate is the penalized policy-path cost minus the mean action value under
    # the policy of Step 1, and Step 2 fits the penalized policy-path cost at the first states of the periods
    batch, step_1 = problem.batches[0], problem.step_1[0]
    states = batch["features"][:, 0].numpy()
    mean_action_values = (batch["action_probabilities"] * step_1["action_values"]).sum(dim=1).numpy()
    penalized_costs = problem.advantages[0][1].numpy() + mean_action_values
    np.testing.assert_allclose(problem.fitted[0], penalized_costs[states == 0])


def test_with_the_penalty_step_2_fits_the_first_states_of_the_periods():
    # scenario 0: state 0 books (row 0), state 1 ends the period (row 1) and state 0 ends the second period (row 2);
    # scenario 1: state 0 ends its one period (row 3). The first states of the periods are the rows 0, 2 and 3.
    problem, solver = two_step_solver(is_cv_included=True)
    batch = tensors({
        "features": [[0.0], [1.0], [0.0], [0.0]],
        "feasible": [[True, True], [False, True], [True, True], [True, True]],
        "actions": [0, 1, 1, 1],
        "action_probabilities": [[0.5, 0.5], [0.0, 1.0], [0.5, 0.5], [0.5, 0.5]],
        "costs": [1.0, 2.0, 4.0, 4.0],
        "scenarios": [0, 0, 0, 1],
        "weights": [1.0, 1.0, 0.9, 1.0],
    })
    fitted_features = []
    fit = solver.fit_value_function

    def recording_fit(features, targets, *arguments):
        fitted_features.append(features.numpy())
        return fit(features, targets, *arguments)

    solver.fit_value_function = recording_fit
    solve(solver, lambda iteration: (batch["features"], batch["feasible"], batch["actions"],
                                     torch.log(batch["action_probabilities"]), batch["costs"], batch["scenarios"],
                                     batch["weights"]), problem.action_values)
    np.testing.assert_array_equal(fitted_features[0], [[0.0], [0.0], [0.0]])


def test_resumed_training_with_the_penalty_equals_uninterrupted_training():
    problem, solver = two_step_solver(is_cv_included=True)
    full = solve(solver, problem.simulate, problem.action_values, max_iterations=4, checkpoint_every=1)

    class Interrupted(Exception):
        pass

    saved = []

    def checkpoint(state):
        saved.append(state)
        if state["iteration"] == 2:
            raise Interrupted

    problem, solver = two_step_solver(is_cv_included=True)
    with pytest.raises(Interrupted):
        solve(solver, problem.simulate, problem.action_values, max_iterations=4, checkpoint_every=1,
              checkpoint=checkpoint)
    problem, solver = two_step_solver(is_cv_included=True)
    resumed = solve(solver, problem.simulate, problem.action_values, max_iterations=4, checkpoint_every=1,
                    state=saved[-1])
    # the third iteration has the value function approximation of the second, so its Step 1 computes the action
    # values before its fit
    assert problem.events[:3] == ["simulate", "action_values", "fit"]
    for key in ("policy_coefficients", "value_coefficients"):
        for name in full[key]:
            np.testing.assert_allclose(resumed[key][name], full[key][name], rtol=1e-12, atol=1e-12)


def test_quadratic_value_network_is_fitted_by_gradient_steps():
    from decision_maker.network.quadratic_in_w import QuadraticInWaitlistNetwork

    rng = np.random.default_rng(0)
    planning_horizon, num_types = 3, 2
    features = rng.uniform(0.0, 1.0, size=(256, 2 * planning_horizon + num_types))
    waitlist = features[:, 2 * planning_horizon:]
    targets = (1000.0 + 300.0 * features[:, 0] * waitlist[:, 0] + 200.0 * waitlist[:, 1] ** 2
               - 100.0 * waitlist[:, 0] * waitlist[:, 1])
    value_network = QuadraticInWaitlistNetwork(
        planning_horizon, num_types, {"hidden_sizes": [8], "activation": "tanh"}, np.random.default_rng(1))
    policy_network = torch.nn.Sequential(torch.nn.Linear(features.shape[1], 2)).double()
    solver = make_solver(policy_network, value_network)
    assert solver.affine_value_layer is None
    features, targets = torch.as_tensor(features), torch.as_tensor(targets)
    solver.rng = np.random.default_rng(2)
    first = solver.fit_value_function(features, targets, value_epochs=1, batch_size=64, update_threads=1)
    solver.rng = np.random.default_rng(3)
    later = solver.fit_value_function(features, targets, value_epochs=50, batch_size=64, update_threads=1)
    assert later < first


def dense_objective_with_penalty(scores, feasible, actions, old_log_probabilities, first_parts, second_parts, weights,
                                 clip_parameter):
    log_probabilities = torch.log_softmax(scores.masked_fill(~feasible, float('-inf')), dim=-1)
    old_probabilities = torch.exp(old_log_probabilities)
    changes = torch.where(feasible, log_probabilities - old_log_probabilities, torch.zeros_like(scores))
    ratios = torch.exp(torch.clamp(changes, max=50.0))
    selected_ratios = ratios.gather(1, actions.unsqueeze(1)).squeeze(1)
    return (clipped_objective(ratios, first_parts, weights.unsqueeze(1) * old_probabilities, clip_parameter)
            + clipped_objective(selected_ratios, second_parts, weights, clip_parameter))


def penalty_batch(rows=40, actions=7, seed=0, zero_log_probability=float('-inf')):
    rng = np.random.default_rng(seed)
    feasible = rng.random((rows, actions)) < 0.4
    feasible[:, -1] = True
    feasible[:3, :-1] = False
    scores = np.where(feasible, rng.normal(scale=2.0, size=(rows, actions)), -np.inf)
    old = np.exp(scores - scores.max(axis=1, keepdims=True))
    old /= old.sum(axis=1, keepdims=True)
    selected = np.array([rng.choice(np.flatnonzero(feasible[row]), p=old[row, feasible[row]])
                         for row in range(rows)])
    zero_rows = [row for row in range(3, rows) if np.count_nonzero(feasible[row]) >= 2][:4]
    old_log = torch.log(torch.as_tensor(old))
    for row in zero_rows:
        old_log[row, next(action for action in np.flatnonzero(feasible[row]) if action != selected[row])] = (
            zero_log_probability)
    return {
        "features": torch.as_tensor(rng.normal(size=(rows, 3))),
        "feasible": torch.as_tensor(feasible),
        "actions": torch.as_tensor(selected),
        "old_log_probabilities": old_log,
        "first_parts": torch.as_tensor(np.where(feasible, rng.normal(size=(rows, actions)), 0.0)),
        "second_parts": torch.as_tensor(rng.normal(size=rows)),
        "weights": torch.as_tensor(rng.uniform(0.5, 1.5, size=rows)),
    }


@pytest.mark.parametrize("batch_rows", [None, [0, 1, 2, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37]])
# A feasible atomic action of probability 0 in floating point: log probability -inf, or -800, whose exp is 0.
@pytest.mark.parametrize("zero_log_probability", [float('-inf'), -800.0])
def test_objective_over_the_feasible_atomic_actions_equals_the_dense_objective(batch_rows, zero_log_probability):
    from metaheuristic_algorithm.ppo_solver import FeasibleEntries, objective_with_penalty
    batch = penalty_batch(zero_log_probability=zero_log_probability)
    assert (batch["feasible"].sum(dim=1) == 1).any()
    assert ((torch.exp(batch["old_log_probabilities"]) == 0) & batch["feasible"]).any()
    torch.manual_seed(0)
    network = torch.nn.Sequential(torch.nn.Linear(3, 7)).double()
    rows = torch.arange(40) if batch_rows is None else torch.as_tensor(batch_rows)

    def value_and_gradient(objective):
        network.zero_grad()
        value = objective()
        value.backward()
        return value.item(), [parameter.grad.clone() for parameter in network.parameters()]

    dense_value, dense_gradient = value_and_gradient(lambda: dense_objective_with_penalty(
        network(batch["features"][rows]), *(batch[key][rows] for key in (
            "feasible", "actions", "old_log_probabilities", "first_parts", "second_parts", "weights")),
        clip_parameter=0.2))
    entries = FeasibleEntries(**batch)
    value, gradient = value_and_gradient(lambda: objective_with_penalty(
        network, entries, None if batch_rows is None else rows, clip_parameter=0.2))
    assert value == pytest.approx(dense_value, rel=1e-10)
    for parameter_gradient, dense_parameter_gradient in zip(gradient, dense_gradient):
        np.testing.assert_allclose(parameter_gradient.numpy(), dense_parameter_gradient.numpy(), rtol=1e-10,
                                   atol=1e-12 * float(dense_parameter_gradient.abs().max()))


def test_update_threads_is_the_thread_count_of_the_gradient_steps_only():
    class Recording(torch.nn.Module):
        def __init__(self, network, record):
            super().__init__()
            self.network = network
            self.record = record

        def forward(self, features):
            if torch.is_grad_enabled():
                self.record.append(torch.get_num_threads())
            return self.network(features)

    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        torch.manual_seed(0)
        policy_threads, value_threads, simulate_threads = [], [], []
        policy_network = Recording(torch.nn.Sequential(torch.nn.Linear(1, 3)).double(), policy_threads)
        value_network = Recording(torch.nn.Sequential(
            torch.nn.Linear(1, 4), torch.nn.Tanh(), torch.nn.Linear(4, 1)).double(), value_threads)
        problem = TwoActionProblem(policy_network)
        value_network.expectation_over_arrivals = problem.expectation_over_arrivals

        def simulate(iteration):
            simulate_threads.append(torch.get_num_threads())
            return problem.simulate(iteration)

        solver = make_solver(policy_network, value_network)
        solve(solver, simulate, end_of_period_action=2, max_iterations=2, update_threads=3)
        assert simulate_threads == [1, 1]
        assert policy_threads and set(policy_threads) == {3}
        assert value_threads and set(value_threads) == {3}
        assert torch.get_num_threads() == 1
    finally:
        torch.set_num_threads(previous)


def update_threads_of_solve(monkeypatch, **kwargs):
    """The thread counts that solve gives to the gradient steps."""
    import metaheuristic_algorithm.ppo_solver as ppo_solver
    with_update_threads, threads = ppo_solver._with_update_threads, []

    def recording(function, update_threads):
        threads.append(update_threads)
        return with_update_threads(function, update_threads)

    monkeypatch.setattr(ppo_solver, "_with_update_threads", recording)
    problem, solver = two_action_solver()
    solve(solver, problem.simulate, end_of_period_action=2, **kwargs)
    return set(threads)


def test_default_update_threads_is_the_cpu_budget_of_the_job(monkeypatch):
    monkeypatch.setenv("MCMADASP_CPU_BUDGET", "3")
    assert update_threads_of_solve(monkeypatch) == {3}


def test_explicit_update_threads_wins_over_the_cpu_budget(monkeypatch):
    monkeypatch.setenv("MCMADASP_CPU_BUDGET", "3")
    assert update_threads_of_solve(monkeypatch, update_threads=2) == {2}


def test_without_a_cpu_budget_the_default_is_the_cores_the_process_may_run_on(monkeypatch):
    import metaheuristic_algorithm.ppo_solver as ppo_solver
    monkeypatch.delenv("MCMADASP_CPU_BUDGET", raising=False)
    monkeypatch.setattr(ppo_solver.os, "sched_getaffinity", lambda pid: {0, 2, 5, 7, 9}, raising=False)
    assert update_threads_of_solve(monkeypatch) == {5}


def test_the_update_runs_with_the_default_thread_count_and_restores_the_count_before(monkeypatch):
    monkeypatch.setenv("MCMADASP_CPU_BUDGET", "3")
    previous = torch.get_num_threads()
    threads = []
    try:
        torch.set_num_threads(2)
        problem, solver = two_action_solver()
        forward = solver.policy_network.forward

        def recording_forward(features):
            if torch.is_grad_enabled():
                threads.append(torch.get_num_threads())
            return forward(features)

        monkeypatch.setattr(solver.policy_network, "forward", recording_forward)
        solve(solver, problem.simulate, end_of_period_action=2)
        assert threads and set(threads) == {3}
        assert torch.get_num_threads() == 2
    finally:
        torch.set_num_threads(previous)
