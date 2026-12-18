import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from decision_maker import ALPGreedyAgent, ALPRowGenerationAgent
from experiments import get_config_by_type


def coefficients(env, W_0=0.0, U=None, V=None, W=None):
    U = 100.0 * env.discount_factor ** np.arange(env.planning_horizon) if U is None else U
    V = np.zeros(env.planning_horizon) if V is None else V
    W = np.full(env.num_types, 500.0) if W is None else W
    return [W_0, *U, *V, *W]


def state(env, regular_bookings=0, waitlist=(0, 0)):
    u = np.full(env.planning_horizon, regular_bookings, dtype=int)
    return u, np.zeros(env.planning_horizon, dtype=int), np.array(waitlist)


def objective(agent, state, action):
    next_state = agent.env.get_next_state(state, action, agent.env.arrival_generator.mean_by_type)
    return agent.env.cost_fn(state, action) + agent.discount_factor * agent.get_approx_value_fn(
        next_state, agent.W_0, agent.U, agent.V, agent.W)


class ALPGreedyAgentTest(unittest.TestCase):
    def setUp(self):
        self.env = get_config_by_type('toy').env

    def test_matches_the_alp_policy_under_light_load(self):
        for W in ([500.0, 500.0], [50.0, 800.0], [0.0, 0.0], [2000.0, 30.0]):
            theta = coefficients(self.env, W=np.array(W))
            greedy = ALPGreedyAgent(self.env, self.env.discount_factor, coefficients=theta)
            alp = ALPRowGenerationAgent(self.env, self.env.discount_factor, coefficients=theta)
            for waitlist in ((1, 0), (0, 2), (1, 2)):
                s = state(self.env, waitlist=waitlist)
                largest_slots = self.env.treatment_pattern.max(axis=0)
                self.assertTrue(np.all(s[0] + np.dot(s[2], largest_slots) <= self.env.regular_capacity))
                alp_value, _, _ = alp.solve(s, t=1)
                greedy_value, greedy_action, _ = greedy.solve(s, t=1)
                self.assertAlmostEqual(greedy_value, objective(greedy, s, greedy_action), places=6)
                self.assertAlmostEqual(greedy_value, alp_value, places=6)

    def test_postpones_every_treatment_when_no_booking_lowers_the_objective(self):
        # The postponing cost is 2,000 and day 1 carries no continuation value, so W_i below -2,000 / gamma makes
        # every coefficient of x positive.
        theta = coefficients(self.env, W=np.full(self.env.num_types, -2500.0))
        agent = ALPGreedyAgent(self.env, self.env.discount_factor, coefficients=theta)
        _, (x, y), _ = agent.solve(state(self.env, waitlist=(2, 3)), t=1)
        self.assertEqual(x.sum(), 0)
        self.assertEqual(y.sum(), 0)

    def test_the_type_with_the_smaller_minimum_coefficient_gets_the_contested_day(self):
        # Day 1 is the best start day of both types and has three free regular slots and no free overtime: one
        # type-0 treatment (3 slots) or one type-1 treatment (2 slots) fits, not both. Type 0 has the smaller
        # minimum.
        theta = coefficients(self.env, V=np.full(self.env.planning_horizon, 1e4), W=np.array([900.0, 300.0]))
        agent = ALPGreedyAgent(self.env, self.env.discount_factor, coefficients=theta)
        s = state(self.env, regular_bookings=self.env.regular_capacity, waitlist=(1, 1))
        s[0][0] = self.env.regular_capacity - 3
        s[1][0] = self.env.overtime_capacity
        _, (x, y), _ = agent.solve(s, t=1)
        np.testing.assert_array_equal(x[0], [1, 0])
        self.assertEqual(y.sum(), 0)

    def test_uses_overtime_only_when_it_lowers_the_objective(self):
        s = state(self.env, regular_bookings=self.env.regular_capacity, waitlist=(1, 0))
        cheap = ALPGreedyAgent(self.env, self.env.discount_factor, coefficients=coefficients(
            self.env, W=np.array([5000.0, 0.0])))
        _, (x, y), _ = cheap.solve(s, t=1)
        self.assertEqual(x.sum(), 1)
        np.testing.assert_array_equal(y, cheap.regular_first_overtime(s, x))
        # Day 1: the coefficient of x is -2,000 + 0.99 * 1,850 < 0, but three overtime slots add 3 * o_1 = 300.
        costly = ALPGreedyAgent(self.env, self.env.discount_factor, coefficients=coefficients(
            self.env, V=np.full(self.env.planning_horizon, 1e4), W=np.array([-1850.0, 0.0])))
        _, (x, y), _ = costly.solve(s, t=1)
        self.assertEqual(x.sum(), 0)

    def test_actions_are_feasible_with_regular_first_overtime(self):
        rng = np.random.default_rng(0)
        agent = ALPGreedyAgent(self.env, self.env.discount_factor, coefficients=coefficients(
            self.env, W=np.array([3000.0, 1500.0])))
        for _ in range(200):
            u = rng.integers(0, self.env.regular_capacity + 1, self.env.planning_horizon)
            v = np.where(u == self.env.regular_capacity,
                         rng.integers(0, self.env.overtime_capacity + 1, self.env.planning_horizon), 0)
            u[-1] = v[-1] = 0
            s = (u, v, rng.integers(0, 6, self.env.num_types))
            _, (x, y), _ = agent.solve(s, t=1)
            self.assertTrue(np.all(x >= 0))
            self.assertTrue(np.all(x.sum(axis=0) <= s[2]))
            np.testing.assert_array_equal(y, agent.regular_first_overtime(s, x))
            self.assertTrue(np.all(v + y <= self.env.overtime_capacity))


if __name__ == '__main__':
    unittest.main()
