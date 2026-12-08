import torch

from decision_maker.network.mlp import initialize_linear_layers


class AffineNetwork(torch.nn.Sequential):
    """Value function approximation that is an affine function of (u, v, w): one linear layer."""

    def __init__(self, input_size, rng=None):
        super().__init__(torch.nn.Linear(input_size, 1))
        self.double()
        initialize_linear_layers(self, rng)

    def rows_per_state(self, generator, sample_number):
        return 1

    def expectation_over_arrivals(self, next_period_states, feature_scale, generator, sample_number, rng):
        """One row per state: the expectation of an affine function is its value at the mean arrival."""
        mean = torch.as_tensor(generator.mean_by_type)
        states = next_period_states[:, None, :].clone()
        states[:, :, -len(mean):] += mean
        return states / feature_scale, None
