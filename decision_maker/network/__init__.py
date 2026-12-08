"""The networks of the atomic policy: the check of their specs and the functions that build them. The
record generation and the agent both check the specs, so that a field the code does not know fails
before training instead of being ignored. Importing this package does not import PyTorch, so that the
record generation runs without it; the build functions import the networks when they are called."""

POLICY_NETWORK_FIELDS = ('hidden_sizes', 'activation')
VALUE_NETWORK_FIELDS = ('hidden_sizes', 'activation', 'structure')
# The names of the activations and the torch.nn modules that mlp.py builds for them.
ACTIVATIONS = {'tanh': 'Tanh', 'relu': 'ReLU'}
# affine: one linear layer of (u, v, w), the same network as hidden_sizes []. quadratic_in_w: the value is
# a polynomial of degree two in the waitlist entries, with coefficients given by a network of the booked
# regular-hour and overtime slots.
VALUE_NETWORK_STRUCTURES = ('affine', 'quadratic_in_w')


def check_network_spec(spec, fields, name):
    unknown = sorted(set(spec or {}) - set(fields))
    if unknown:
        raise ValueError(f"{name} has unknown fields {unknown}; use {list(fields)}")
    activation = (spec or {}).get('activation')
    if activation is not None and activation not in ACTIVATIONS:
        raise ValueError(f"{name} has the unknown activation {activation!r}; use {list(ACTIVATIONS)}")
    structure = (spec or {}).get('structure')
    if structure is not None and structure not in VALUE_NETWORK_STRUCTURES:
        raise ValueError(f"{name} has the unknown structure {structure!r}; use {list(VALUE_NETWORK_STRUCTURES)}")


def check_policy_network_spec(spec):
    check_network_spec(spec, POLICY_NETWORK_FIELDS, 'policy_network_spec')


def check_value_network_spec(spec):
    check_network_spec(spec, VALUE_NETWORK_FIELDS, 'value_network_spec')
    spec = spec or {}
    if spec.get('structure') == 'affine' and spec.get('hidden_sizes'):
        raise ValueError(f"value_network_spec with the structure 'affine' has no hidden layers; got hidden_sizes "
                         f"{spec['hidden_sizes']}")


def state_feature_size(env):
    return 2 * env.planning_horizon + env.num_types


def build_policy_network(env, spec, rng=None):
    """Input (u, v, w). Output N * I + 1 scores: booking action (n, i) at index n * I + i, and the
    end-of-period action at the last index."""
    from decision_maker.network.mlp import MLP
    check_policy_network_spec(spec)
    return MLP(state_feature_size(env), env.booking_window_size * env.num_types + 1, spec, rng)


def build_value_network(env, spec, rng=None):
    """Input (u, v, w). Output the value function approximation at the state. With the structure affine
    or with hidden_sizes [] it is an AffineNetwork, an affine function of (u, v, w) with 1 + 2H + I
    coefficients. With the structure quadratic_in_w it is a QuadraticInWaitlistNetwork, and otherwise
    an MLP."""
    from decision_maker.network.affine import AffineNetwork
    from decision_maker.network.mlp import MLP
    from decision_maker.network.quadratic_in_w import QuadraticInWaitlistNetwork
    check_value_network_spec(spec)
    spec = spec or {}
    if spec.get('structure') == 'quadratic_in_w':
        return QuadraticInWaitlistNetwork(env.planning_horizon, env.num_types, spec, rng)
    if spec.get('structure') == 'affine' or not spec.get('hidden_sizes'):
        return AffineNetwork(state_feature_size(env), rng)
    return MLP(state_feature_size(env), 1, spec, rng)


__all__ = [
    'POLICY_NETWORK_FIELDS',
    'VALUE_NETWORK_FIELDS',
    'ACTIVATIONS',
    'VALUE_NETWORK_STRUCTURES',
    'check_network_spec',
    'check_policy_network_spec',
    'check_value_network_spec',
    'state_feature_size',
    'build_policy_network',
    'build_value_network',
]
