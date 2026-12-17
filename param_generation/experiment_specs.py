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

# Starting values of atomic policy training by PPO with exact rollout advantages (PPORolloutSolver).
DEFAULT_ATOMIC_PPO_ROLLOUT_AGENT_ARGS = {
    'agent_name': 'atomic_ppo_rollout',
    'agent_args': {
        # None is replaced by the geometric proposal with the discount factor of the environment.
        'sample_path_length_proposal': None,
        'policy_network_spec': {'hidden_sizes': [64, 64], 'activation': 'tanh'},
        'heldout_path_number': 256,
        'patience': 16,
        'initial_greedy_probability': 0.9,
        'max_iterations': 400,
        'clip_parameter': 0.2,
        'policy_epochs': 10,
        'batch_size': 4096,
        'policy_learning_rate': 0.0003,
        'checkpoint_every': 10,
        'seed': 0,
    },
}

# Fields of the rollout training that a record holds only when --agent-args gives them. Without them the training
# takes the cores of the job for its worker processes and for its PyTorch threads.
OPTIONAL_ATOMIC_PPO_ROLLOUT_AGENT_ARGS = ('workers', 'update_threads')

# Starting values of atomic policy training by rollout policy iteration with a candidate set (PPOCandidateSolver).
DEFAULT_ATOMIC_PPO_CANDIDATE_AGENT_ARGS = {
    'agent_name': 'atomic_ppo_candidate',
    'agent_args': {
        # None is replaced by the geometric proposal with the discount factor of the environment.
        'sample_path_length_proposal': None,
        'policy_network_spec': {'hidden_sizes': [64, 64], 'activation': 'tanh'},
        # Every sampling_interval-th booking step of a sample path is a sampled state. No starting value: the
        # branches of an iteration grow with sample_path_number / sampling_interval, so --agent-args must give it.
        'sampling_interval': None,
        # The objective of the policy update: 'expected', 'classification', 'pairwise' or 'hinge'.
        'objective': 'expected',
        'heldout_path_number': 256,
        'max_iterations': 400,
        'policy_epochs': 10,
        'batch_size': 4096,
        'policy_learning_rate': 0.0003,
        'checkpoint_every': 10,
        'seed': 0,
    },
}

# Fields of the candidate training that a record holds only when --agent-args gives them, as for the rollout training.
OPTIONAL_ATOMIC_PPO_CANDIDATE_AGENT_ARGS = ('workers', 'update_threads')

# The starting values and the optional fields of an atomic policy training, by the method of train --method.
ATOMIC_TRAINING_AGENT_ARGS = {
    'atomic_ppo': (DEFAULT_ATOMIC_PPO_AGENT_ARGS, OPTIONAL_ATOMIC_PPO_AGENT_ARGS),
    'atomic_ppo_rollout': (DEFAULT_ATOMIC_PPO_ROLLOUT_AGENT_ARGS, OPTIONAL_ATOMIC_PPO_ROLLOUT_AGENT_ARGS),
    'atomic_ppo_candidate': (DEFAULT_ATOMIC_PPO_CANDIDATE_AGENT_ARGS, OPTIONAL_ATOMIC_PPO_CANDIDATE_AGENT_ARGS),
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
