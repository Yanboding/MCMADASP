import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

torch = pytest.importorskip("torch")

from importance_sampling import arrays_from_sample_paths
from test.test_ppo_candidate_solver import settings
from test.test_ppo_candidate_solver import env, initial_state_sampler, make_agent, proposal

SAMPLE_PATH_NUMBER = 8


class RecordingProposal:
    def __init__(self, inner, num_types):
        self.inner, self.num_types, self.drawn = inner, num_types, []

    def sample_paths(self, **arguments):
        paths = self.inner.sample_paths(**arguments)
        if arguments['size'] == SAMPLE_PATH_NUMBER:
            self.drawn.append(arrays_from_sample_paths(paths, self.num_types))
        return paths


def recording_sampler(sampler, blocks):
    def recorded(iteration, size):
        states = sampler(iteration, size)
        if size == SAMPLE_PATH_NUMBER:
            blocks.append((iteration, np.array([np.concatenate(state) for state in states])))
        return states
    return recorded


def training_paths(env, train):
    recording = RecordingProposal(proposal(), env.num_types)
    blocks = []
    train(make_agent(env, seed=3), recording, recording_sampler(initial_state_sampler(env), blocks))
    return recording.drawn, blocks


def ppo_training(agent, sample_path_proposal, sampler):
    agent.train({'hidden_sizes': []}, SAMPLE_PATH_NUMBER, sample_path_proposal, sampler, is_cv_included=True,
                arrival_sample_number=2, max_iterations=3, value_epochs=1, policy_epochs=1, batch_size=64,
                verbose=False, update_threads=1)


def candidate_training(agent, sample_path_proposal, sampler):
    agent.train_candidate(**settings(agent.env, sample_path_number=SAMPLE_PATH_NUMBER,
                                     sample_path_proposal=sample_path_proposal, initial_state_sampler=sampler))


def test_both_trainings_draw_the_same_sample_paths_in_every_iteration(env):
    ppo_paths, ppo_blocks = training_paths(env, ppo_training)
    candidate_paths, candidate_blocks = training_paths(env, candidate_training)
    assert len(ppo_paths) == len(candidate_paths) == 3
    for ppo_arrays, candidate_arrays in zip(ppo_paths, candidate_paths):
        for ppo_array, candidate_array in zip(ppo_arrays, candidate_arrays):
            np.testing.assert_array_equal(ppo_array, candidate_array)
    assert [block for block, _ in ppo_blocks] == [block for block, _ in candidate_blocks] == [1, 2, 3]
    for (_, ppo_states), (_, candidate_states) in zip(ppo_blocks, candidate_blocks):
        np.testing.assert_array_equal(ppo_states, candidate_states)


def test_every_iteration_draws_other_sample_paths(env):
    paths, blocks = training_paths(env, ppo_training)
    first_arrivals = [arrays[1] for arrays in paths]
    assert not any(np.array_equal(first_arrivals[0], later) for later in first_arrivals[1:])
    assert not any(np.array_equal(blocks[0][1], later) for _, later in blocks[1:])
