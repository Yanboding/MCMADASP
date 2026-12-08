import numpy as np
import torch

from decision_maker.network.mlp import MLP


class QuadraticInWaitlistNetwork(torch.nn.Module):
    """Value function approximation that is a polynomial of degree two in w. The coefficient network
    maps the 2H entries of (u, v) to 1 + I + I(I + 1)/2 coefficients, and the value is their inner
    product with the monomials 1, w_i and w_i w_j for i <= j. The input is (u, v, w), or (u, v, w)
    followed by the I(I + 1)/2 values that take the place of the products w_i w_j, which gives the
    expectation of the value over w from the first and second moments of w."""

    def __init__(self, planning_horizon, num_types, spec, rng=None):
        super().__init__()
        self.booking_size = 2 * planning_horizon
        self.num_types = num_types
        self.pair_rows, self.pair_columns = (list(index) for index in np.triu_indices(num_types))
        self.coefficient_network = MLP(
            self.booking_size, 1 + num_types + len(self.pair_rows), spec, rng)

    def forward(self, features):
        waitlist_end = self.booking_size + self.num_types
        waitlist = features[:, self.booking_size:waitlist_end]
        if features.shape[1] > waitlist_end:
            products = features[:, waitlist_end:]
        else:
            products = waitlist[:, self.pair_rows] * waitlist[:, self.pair_columns]
        monomials = torch.cat([torch.ones_like(waitlist[:, :1]), waitlist, products], dim=1)
        return torch.sum(self.coefficient_network(features[:, :self.booking_size]) * monomials, dim=1,
                         keepdim=True)

    def rows_per_state(self, generator, sample_number):
        return 1

    def expectation_over_arrivals(self, next_period_states, feature_scale, generator, sample_number, rng):
        """One row per state: the scaled (u, v), the scaled mean of w and the scaled expectations of w_i w_j
        for i <= j after the arrival vector, from its first and second moments."""
        mean, second_moment = torch.as_tensor(generator.mean_by_type), torch.as_tensor(generator.second_moment_by_type)
        waitlist = next_period_states[:, self.booking_size:]
        scale = feature_scale[self.booking_size:]
        rows, columns = self.pair_rows, self.pair_columns
        products = (waitlist[:, rows] * waitlist[:, columns] + waitlist[:, rows] * mean[columns]
                    + mean[rows] * waitlist[:, columns] + second_moment[rows, columns])
        features = torch.cat([
            next_period_states / feature_scale + torch.cat([mean.new_zeros(self.booking_size), mean / scale]),
            products / (scale[rows] * scale[columns])], dim=1)
        return features[:, None, :], None
