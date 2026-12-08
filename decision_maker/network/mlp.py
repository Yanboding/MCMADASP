import math

import numpy as np
import torch

from decision_maker.network import ACTIVATIONS


def initialize_linear_layers(network, rng):
    # The distribution of the default initialization of torch.nn.Linear, drawn from rng.
    if rng is None:
        return
    with torch.no_grad():
        for layer in network:
            if isinstance(layer, torch.nn.Linear):
                bound = 1.0 / math.sqrt(layer.in_features)
                layer.weight.copy_(torch.as_tensor(rng.uniform(-bound, bound, size=tuple(layer.weight.shape))))
                layer.bias.copy_(torch.as_tensor(rng.uniform(-bound, bound, size=tuple(layer.bias.shape))))


class MLP(torch.nn.Sequential):
    """Linear layers of the sizes hidden_sizes, each followed by the activation, and a last linear layer."""

    def __init__(self, input_size, output_size, spec, rng=None):
        spec = dict(spec or {})
        hidden_sizes = [int(size) for size in spec.get('hidden_sizes', [])]
        activation = spec.get('activation', 'tanh')
        if activation not in ACTIVATIONS:
            raise ValueError(f"Unknown activation {activation!r}. Available: {sorted(ACTIVATIONS)}")
        sizes = [input_size] + hidden_sizes
        layers = []
        for inputs, outputs in zip(sizes[:-1], sizes[1:]):
            layers.append(torch.nn.Linear(inputs, outputs))
            layers.append(getattr(torch.nn, ACTIVATIONS[activation])())
        layers.append(torch.nn.Linear(sizes[-1], output_size))
        super().__init__(*layers)
        self.double()
        initialize_linear_layers(self, rng)

    def rows_per_state(self, generator, sample_number):
        """The number of arrival vectors per state: sample_number, or the number of all arrival vectors when
        sample_number is None."""
        if sample_number is None:
            return math.comb(generator.maximum_arrival + generator.num_types, generator.num_types)
        return sample_number

    def expectation_over_arrivals(self, next_period_states, feature_scale, generator, sample_number, rng):
        """The rows (states, vectors, features) at the states after the arrival vectors, and their weights:
        None for the average over sample_number vectors that rng draws, or the probabilities of every arrival
        vector for sample_number None."""
        rows = len(next_period_states)
        if sample_number is None:
            vectors, probabilities = every_arrival_vector(generator)
        else:
            vectors = generator.rvs(rows * sample_number, rng, as_tensor=True).reshape(rows, sample_number, -1)
            probabilities = None
        states = next_period_states[:, None, :].repeat(1, vectors.shape[1], 1)
        states[:, :, -vectors.shape[2]:] += vectors
        return states / feature_scale, probabilities


def every_arrival_vector(generator):
    """Every arrival vector of one period, of the shape (1, number, I), and its probability. In the order of
    increasing entries, the last type first, so that every sum over the vectors is taken in the same order."""
    probabilities, vectors = zip(*generator.get_system_dynamic())
    vectors, probabilities = np.array(vectors, dtype=float), np.array(probabilities)
    order = np.lexsort(vectors.T[::-1])
    return torch.from_numpy(vectors[order][None, :, :]), torch.from_numpy(probabilities[order])
