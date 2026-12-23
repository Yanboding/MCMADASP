import torch

from decision_maker.network.mlp import MLP


class StandardizedMLP(MLP):
    """An MLP of the state (u, v, w) with every entry standardized and the outputs in units of unit_cost."""

    def __init__(self, input_size, output_size, spec, unit_cost, rng=None):
        super().__init__(input_size, output_size, spec, rng)
        self.float()
        self.unit_cost = float(unit_cost)
        self.register_buffer('mean', torch.zeros(input_size))
        self.register_buffer('scale', torch.ones(input_size))

    def standardize(self, states):
        """Takes the mean and the standard deviation of every entry from the states. An entry that changes by less than
        one slot or patient is only centered."""
        self.mean.copy_(states.mean(dim=0))
        self.scale.copy_(states.std(dim=0).clamp(min=1.0))

    def units(self, states):
        """The outputs of the last hidden layer."""
        units = (states.float() - self.mean) / self.scale
        for layer in list(self)[:-1]:
            units = layer(units)
        return units

    def forward(self, states):
        return self.unit_cost * self[-1](self.units(states))
