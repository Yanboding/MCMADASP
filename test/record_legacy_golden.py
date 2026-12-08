import numpy as np

from experiments import get_config_by_type
from generating_function import LinearPenaltyFunction

THETA_SEED = 2026
# 4 paths: round(0.5 * 4) = 2 long + 2 short (lambda_0 = 0.1 would round to 0 long paths).
MIXTURE = dict(target_discount_factor=0.99, discount_factor_proposal=0.95, lambda_0=0.5)


def fresh_env():
    config = get_config_by_type('toy')
    env = config.env
    env.reset_random_seeds()
    return config, env


def thetas(env):
    n = LinearPenaltyFunction(env).number_of_coefficients
    rng = np.random.default_rng(THETA_SEED)
    return {'a': (rng.normal(size=n) * 5.0).tolist(), 'b': (rng.normal(size=n) * 20.0).tolist()}


def per_scenario_states(env, count):
    return [tuple(np.array(c) for c in env.generate_initial_state()) for _ in range(count)]
