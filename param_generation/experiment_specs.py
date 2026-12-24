import copy

from experiments import get_config_by_type
from utils import get_uid

DEFAULT_AGENT_ARGS = {
    'policy_id': 'approx_penalized_hindsight',
    'agent_name': 'approx_penalized_hindsight',
    'agent_args': {
        'sample_path_number': 256,
        'current_decision_var_type': 'integer',
        'future_decision_var_type': 'continuous',
        'penalty_ratio': 1,
        'generating_function_spec': {'name': 'linear_penalty'},
    },
}

# Starting values of atomic policy training by PPO. They are not tuned.
DEFAULT_ATOMIC_PPO_AGENT_ARGS = {
    'agent_name': 'atomic_ppo',
    'agent_args': {
        # None is replaced by the geometric proposal with the discount factor of the environment.
        'sample_path_length_proposal': None,
        'policy_network_spec': {'hidden_sizes': [64, 64], 'activation': 'tanh'},
        'value_network_spec': {'hidden_sizes': [64, 64], 'activation': 'tanh'},
        'arrival_sample_number': 16,
        'max_iterations': 200,
        'clip_parameter': 0.2,
        'value_epochs': 10,
        'policy_epochs': 10,
        'batch_size': 4096,
        'value_learning_rate': 0.001,
        'policy_learning_rate': 0.0003,
        'checkpoint_every': 10,
        'seed': 0,
    },
}

# Fields of AtomicActionAgent that a record holds only when --agent-args gives them, so that the uid of a
# record without them does not change. Without a field the agent takes scenarios='new',
# is_cv_included=False (the record's key of this flag is penalty), arrival_expectation='sampled' and
# update_threads=None, all available cores.
OPTIONAL_ATOMIC_PPO_AGENT_ARGS = ('scenarios', 'penalty', 'arrival_expectation', 'update_threads')

# Starting values of atomic policy training by policy iteration with coupled rollouts (CoupledRolloutSolver).
DEFAULT_ATOMIC_COUPLED_ROLLOUTS_AGENT_ARGS = {
    'agent_name': 'atomic_coupled_rollouts',
    'agent_args': {
        # None is replaced by the geometric proposal with the discount factor of the environment.
        'sample_path_length_proposal': None,
        'policy_network_spec': {'hidden_sizes': [512], 'activation': 'relu'},
        # Every sampling_interval-th atomic state of the sample paths is a sampled state. No starting value: the
        # rollouts of an iteration grow with sample_path_number / sampling_interval, so --agent-args must give it.
        'sampling_interval': None,
        # The branches start from every branch_interval-th sampled state.
        'branch_interval': 20,
        'heldout_path_number': 65536,
        'max_iterations': 100,
        'max_iterations_without_update': 10,
        # The steps from psi_b to psi' whose policies are followed on the held-out paths.
        'steps': [1, 0.5, 0.25],
        'value_epochs': 4,
        'policy_epochs': 30,
        'batch_size': 512,
        'value_learning_rate': 0.0005,
        'policy_learning_rate': 0.003,
        'seed': 0,
    },
}

OPTIONAL_ATOMIC_COUPLED_ROLLOUTS_AGENT_ARGS = ('update_threads', 'complete_costs', 'kept_data', 'more_gradient_steps',
                                               'keep_present_action', 'follow_rejected_policy', 'hold_uncovered_states',
                                               'path_groups')

# The starting values and the optional fields of an atomic policy training, by the method of train --method.
ATOMIC_TRAINING_AGENT_ARGS = {
    'atomic_ppo': (DEFAULT_ATOMIC_PPO_AGENT_ARGS, OPTIONAL_ATOMIC_PPO_AGENT_ARGS),
    'atomic_coupled_rollouts': (DEFAULT_ATOMIC_COUPLED_ROLLOUTS_AGENT_ARGS,
                                OPTIONAL_ATOMIC_COUPLED_ROLLOUTS_AGENT_ARGS),
}


class ExperimentSpec:
    def __init__(self, name, config_type, val_args, mutate=None, agent_mutate=None):
        self.name = name
        self.config_type = config_type
        self.val_args = val_args
        self.mutate = mutate
        self.agent_mutate = agent_mutate

    def is_single_variant(self):
        return len(self.val_args) == 1 and self.val_args[0] is None


def build_variation_test_env(spec):
    base_env_args = get_config_by_type(spec.config_type).args
    test_params = {}
    for val in spec.val_args:
        env_args = copy.deepcopy(base_env_args)
        agent_args = copy.deepcopy(DEFAULT_AGENT_ARGS)
        if spec.mutate is not None:
            spec.mutate(env_args, val)
        if spec.agent_mutate is not None:
            spec.agent_mutate(agent_args, val)
        group_uid = get_uid({'env_args': env_args, 'agent_args': agent_args})
        key = group_uid if spec.is_single_variant() else (group_uid, spec.name, val)
        test_params[key] = {'env_args': env_args, 'agent_args': agent_args}
    return test_params
