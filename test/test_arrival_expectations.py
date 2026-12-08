import numpy as np
import pytest

from environment.arrival_generator import MultiClassPoissonArrivalGenerator
from experiments import get_config_by_type
from generating_function import AbsorptionLinearPenaltyFunction, LinearPenaltyFunction


@pytest.mark.parametrize("rate, cap", [(3.0, 9), (8.0, 2), (3.0, 0), (0.0, 9)])
def test_mean_by_type_matches_enumerated_distribution(rate, cap):
    generator = MultiClassPoissonArrivalGenerator(
        mean_arrival_rate=rate,
        maximum_arrival=cap,
        type_probs=[0.2, 0.3, 0.5],
        use_qmc=False,
    )
    probabilities, arrivals = zip(*generator.get_system_dynamic())
    exact_mean = np.asarray(probabilities) @ np.asarray(arrivals)

    np.testing.assert_allclose(generator.mean_by_type, exact_mean, rtol=1e-12, atol=1e-12)
    assert generator.mean_arrival == rate


@pytest.mark.parametrize("penalty_class", [LinearPenaltyFunction, AbsorptionLinearPenaltyFunction])
def test_expected_penalty_features_match_enumerated_arrivals(penalty_class):
    env = get_config_by_type('toy').env
    state = (
        np.full(env.planning_horizon, 2.0),
        np.ones(env.planning_horizon),
        np.full(env.num_types, 3.0),
    )
    scheduling = np.zeros((env.booking_window_size, env.num_types))
    scheduling[0] = 1.0
    action = (scheduling, np.ones(env.planning_horizon))
    penalty = penalty_class(env)
    exact_features = sum(
        probability * penalty.features(state, action, arrival).dense()
        for probability, arrival in env.arrival_generator.get_system_dynamic()
    )

    np.testing.assert_allclose(
        penalty.expected_features(state, action).dense(),
        exact_features,
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.parametrize("rate, cap", [(3.0, 9), (8.0, 2), (3.0, 0), (0.0, 9)])
def test_second_moment_by_type_matches_enumerated_distribution(rate, cap):
    generator = MultiClassPoissonArrivalGenerator(
        mean_arrival_rate=rate,
        maximum_arrival=cap,
        type_probs=[0.2, 0.3, 0.5],
        use_qmc=False,
    )
    probabilities, arrivals = zip(*generator.get_system_dynamic())
    arrivals = np.asarray(arrivals, dtype=float)
    exact_second_moment = (arrivals * np.asarray(probabilities)[:, None]).T @ arrivals

    assert generator.second_moment_by_type.shape == (3, 3)
    np.testing.assert_allclose(generator.second_moment_by_type, exact_second_moment, rtol=1e-12, atol=1e-12)


def arrivals_drawn_one_total_at_a_time(generator, size, rng):
    totals = rng.choice(generator.maximum_arrival + 1, size=size, p=generator.truncate_poisson_pmf)
    return np.array([rng.multinomial(total, generator.type_probs) for total in totals])


@pytest.mark.parametrize("seed", [0, 1, 7, 42, 2026])
@pytest.mark.parametrize("size", [0, 1, 7, 4096])
@pytest.mark.parametrize("given_rng", [True, False])
def test_rvs_draws_what_a_multinomial_per_total_draws(seed, size, given_rng):
    def generator():
        return MultiClassPoissonArrivalGenerator(
            mean_arrival_rate=3.0, maximum_arrival=9, type_probs=[0.2, 0.3, 0.5], random_seed=seed, use_qmc=False)

    drawing, reference = generator(), generator()
    if given_rng:
        drawing_rng, reference_rng = np.random.default_rng(seed + 100), np.random.default_rng(seed + 100)
        found = drawing.rvs(size=size, rng=drawing_rng)
    else:
        drawing_rng, reference_rng = drawing.rng, reference.rng
        found = drawing.rvs(size=size)
    expected = arrivals_drawn_one_total_at_a_time(reference, size, reference_rng)

    assert found.shape == expected.shape and found.dtype == expected.dtype
    np.testing.assert_array_equal(found, expected)
    assert drawing_rng.bit_generator.state == reference_rng.bit_generator.state
    assert drawing.rng.bit_generator.state == reference.rng.bit_generator.state


def test_rvs_as_tensor_gives_the_float64_tensor_of_the_same_draw():
    torch = pytest.importorskip("torch")
    generator = MultiClassPoissonArrivalGenerator(
        mean_arrival_rate=3.0, maximum_arrival=9, type_probs=[0.2, 0.3, 0.5], use_qmc=False)
    found = generator.rvs(12, np.random.default_rng(5), as_tensor=True)
    expected = generator.rvs(12, np.random.default_rng(5))

    assert isinstance(found, torch.Tensor) and found.dtype == torch.float64
    np.testing.assert_array_equal(found.numpy(), expected)
