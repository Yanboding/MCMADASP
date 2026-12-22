import numpy as np
import torch

from decision_maker.network import state_feature_scale, state_feature_size
from decision_maker.network.mlp import MLP


class AtomicCostNetwork(torch.nn.Module):
    """The scores of an MLP minus cost_coefficient times the atomic costs of the atomic actions at the state, in
    units of the cost of an overtime slot of today. The atomic cost of a booking action is its waiting cost plus
    the cost of the overtime slots it adds, and that of the end-of-period action is the postponing cost of the
    waitlist. cost_coefficient starts at 0, so that the network starts as the MLP."""

    def __init__(self, env, spec, rng=None):
        super().__init__()
        horizon, num_types = env.planning_horizon, env.num_types
        end = env.booking_window_size * num_types
        self.mlp = MLP(state_feature_size(env), end + 1, spec, rng)
        self.cost_coefficient = torch.nn.Parameter(torch.zeros((), dtype=torch.float64))

        booking_slots = torch.tensor(np.asarray(env.booking_mapping_matrix, dtype=float))
        overtime_costs = torch.tensor(np.asarray(env.overtime_cost_coeffs, dtype=float))
        waiting_costs = torch.tensor(np.asarray(env.waiting_cost_coeffs, dtype=float).reshape(-1))
        postponing_costs = torch.tensor(np.asarray(env.postponing_cost_coeffs, dtype=float))
        # The atomic costs are linear in the terms of a state: its waitlist features and, for every day and every
        # number of slots that a booking action adds to a day, the overtime that this number of slots needs on the
        # day, as a share of the regular capacity.
        slot_numbers = torch.unique(booking_slots[booking_slots > 0])
        days = torch.arange(horizon).repeat_interleave(len(slot_numbers))
        slots = slot_numbers.repeat(horizon)
        self.term_features = torch.cat([torch.arange(2 * horizon, 2 * horizon + num_types), days])
        self.term_offsets = torch.cat([slots.new_zeros(num_types), slots / env.regular_capacity - 1.0])
        self.costs_of_terms = slots.new_zeros((num_types + len(days), end + 1))
        self.costs_of_terms[:num_types, end] = postponing_costs * state_feature_scale(env)[2 * horizon:]
        self.costs_of_terms[num_types:, :end] = (
            (booking_slots[days] == slots[:, None]) * overtime_costs[days, None] * env.regular_capacity)
        self.costs_of_terms /= overtime_costs[0]
        self.waiting_costs = torch.cat([waiting_costs, slots.new_zeros(1)]) / overtime_costs[0]

    def atomic_costs(self, features):
        terms = torch.clamp(features[..., self.term_features] + self.term_offsets, min=0.0)
        return self.waiting_costs + terms @ self.costs_of_terms

    def forward(self, features):
        return self.mlp(features) - self.cost_coefficient * self.atomic_costs(features)
