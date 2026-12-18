import numpy as np

from decision_maker.alp_rg_agent import ALPRowGenerationAgent


class ALPGreedyAgent(ALPRowGenerationAgent):
    """ALP-based greedy policy after Theorem 3 of Patrick, Puterman and Queyranne (2008): the treatments are
    scheduled in the order given by the coefficients of x and y in the objective of the ALP policy, without
    solving its integer program."""

    def __init__(self, env, discount_factor, coefficients, grb_env=None):
        super().__init__(env, discount_factor, coefficients=coefficients, grb_env=grb_env)
        U_previous_day = self.U @ self.env.shift_matrix      # U_{j-1} on day j, 0 on day 1
        V_previous_day = self.V @ self.env.shift_matrix
        self.x_coefficients = (
            self.env.waiting_cost_coeffs - self.env.postponing_cost_coeffs - discount_factor * self.W
            + discount_factor * (U_previous_day @ self.env.booking_mapping_matrix).reshape(
                self.env.booking_window_size, self.env.num_types))
        self.y_coefficients = self.env.overtime_cost_coeffs + discount_factor * (V_previous_day - U_previous_day)
        type_order = np.argsort(self.x_coefficients.min(axis=0), kind='stable')
        self.booking_order = [
            (i, [n for n in np.argsort(self.x_coefficients[:, i], kind='stable') if self.x_coefficients[n, i] < 0])
            for i in type_order]

    def solve(self, state, t):
        regular_bookings, overtimes, waitlist = state
        x = np.zeros((self.env.booking_window_size, self.env.num_types), dtype=int)
        new_booking_slots = np.zeros(self.env.planning_horizon)
        y = np.zeros(self.env.planning_horizon)
        for i, days in self.booking_order:
            for overtime_allowed in (False, True):
                for n in days:
                    slots = self.env.booking_mapping_matrix[:, n * self.env.num_types + i]
                    while x[:, i].sum() < waitlist[i]:
                        next_y = np.maximum(regular_bookings + new_booking_slots + slots - self.env.regular_capacity, 0)
                        change = self.x_coefficients[n, i] + self.y_coefficients @ (next_y - y)
                        if (change >= 0 or np.any(overtimes + next_y > self.env.overtime_capacity)
                                or (not overtime_allowed and np.any(next_y > y))):
                            break
                        x[n, i] += 1
                        new_booking_slots += slots
                        y = next_y
        action = (x, self.regular_first_overtime(state, x))
        next_state = self.env.get_next_state(state, action, self.env.arrival_generator.mean_by_type)
        value = self.env.cost_fn(state, action) + self.discount_factor * self.get_approx_value_fn(
            next_state, self.W_0, self.U, self.V, self.W)
        return value, action, {}
