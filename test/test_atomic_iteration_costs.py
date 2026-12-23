import json
from unittest.mock import Mock

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import run
from param_generation.command_files import read_command_file_records
from policy_evaluator import atomic_iteration_costs
from test.test_atomic_policy_training import (SMALL_AGENT_ARGS, SMALL_COUPLED_AGENT_ARGS, eval_commands,  # noqa: F401
                                              forbid_local_training, read_policy_file, results_in_tmp_path, run_record,
                                              small_coupled_record, small_record)


def test_the_cost_of_every_iteration_and_of_the_last_policy_equals_the_total_cost_of_run_py_on_every_path(
        tmp_path, monkeypatch, forbid_local_training):
    record = small_record(tmp_path)
    run_record(record)
    iterations = len(read_policy_file(tmp_path, record)['iteration_coefficients'])
    spec = {f'atomic_ppo_{iteration}': {'agent_args': SMALL_AGENT_ARGS, 'sample_path_number': 4, 'iteration': iteration}
            for iteration in range(1, iterations + 1)}
    spec['atomic_ppo_last'] = {'agent_args': SMALL_AGENT_ARGS, 'sample_path_number': 4}
    eval_commands(tmp_path, ','.join(spec), '--variants', '6', '--name', 'atomic_eval',
                  '--atomic-policy-spec', json.dumps(spec))
    records = read_command_file_records(tmp_path / 'eval.dat')
    monkeypatch.setattr(run, 'acquire_grb_env', lambda *args, **kwargs: Mock())
    run.main(['--params', json.dumps(records), '--job_id', 'evaluation'])
    lines = (tmp_path / 'experiments' / 'results' / 'atomic_eval' / 'evaluation.jsonl').read_text().splitlines()
    rows = [json.loads(line) for line in lines]

    costs = atomic_iteration_costs.iteration_costs(records, record['experiment_name'], record['uid'], workers=1)
    assert costs.shape == (iterations + 1, len(records))
    for row_index, policy_id in enumerate([f'atomic_ppo_{iteration}' for iteration in range(1, iterations + 1)]
                                          + ['atomic_ppo_last']):
        expected = [row['total_cost'] for row in rows if row['policy_id'] == policy_id]
        np.testing.assert_allclose(costs[row_index], expected, rtol=1e-9)


def test_the_cost_of_every_iteration_of_a_coupled_training_equals_the_total_cost_of_run_py(
        tmp_path, monkeypatch, forbid_local_training):
    record = small_coupled_record(tmp_path)
    run_record(record)
    spec = {f'atomic_ppo_{iteration}': {'agent_args': SMALL_COUPLED_AGENT_ARGS, 'sample_path_number': 4,
                                        'iteration': iteration, 'method': 'atomic_coupled_rollouts'}
            for iteration in range(1, 4)}
    eval_commands(tmp_path, ','.join(spec), '--variants', '6', '--name', 'atomic_eval',
                  '--atomic-policy-spec', json.dumps(spec))
    records = read_command_file_records(tmp_path / 'eval.dat')
    monkeypatch.setattr(run, 'acquire_grb_env', lambda *args, **kwargs: Mock())
    run.main(['--params', json.dumps(records), '--job_id', 'evaluation'])
    lines = (tmp_path / 'experiments' / 'results' / 'atomic_eval' / 'evaluation.jsonl').read_text().splitlines()
    rows = [json.loads(line) for line in lines]
    costs = atomic_iteration_costs.iteration_costs(records, record['experiment_name'], record['uid'], workers=1)
    assert costs.shape == (4, len(records))
    for policy_id, found in zip(spec, costs):
        np.testing.assert_allclose(found, [row['total_cost'] for row in rows if row['policy_id'] == policy_id],
                                   rtol=1e-6)


def test_an_iteration_with_the_coefficients_of_the_previous_one_takes_its_costs(tmp_path, monkeypatch,
                                                                                 forbid_local_training):
    record = small_record(tmp_path)
    run_record(record)
    saved = read_policy_file(tmp_path, record)
    saved['iteration_coefficients'][1] = saved['iteration_coefficients'][0]
    run.atomic_pickle_dump(str(tmp_path / 'experiments' / 'results' / record['experiment_name'] / 'atomic_policy'
                               / f"{record['uid']}.pkl"), saved)
    eval_commands(tmp_path, 'atomic_ppo', '--variants', '6')
    records = read_command_file_records(tmp_path / 'eval.dat')
    evaluated = []
    policy_costs = atomic_iteration_costs.policy_costs
    monkeypatch.setattr(atomic_iteration_costs, 'policy_costs',
                        lambda *arguments: evaluated.append(1) or policy_costs(*arguments))
    costs = atomic_iteration_costs.iteration_costs(records, record['experiment_name'], record['uid'], workers=1)
    assert len(evaluated) == len(saved['iteration_coefficients'])
    np.testing.assert_array_equal(costs[1], costs[0])


class InProcessPool:
    def __init__(self):
        self.calls = []

    def map(self, task, arguments, chunksize):
        return list(map(task, arguments))

    def close(self):
        self.calls.append('close')

    def join(self):
        self.calls.append('join')


def test_the_worker_pool_is_closed_and_joined_after_the_costs(tmp_path, monkeypatch, forbid_local_training):
    record = small_record(tmp_path)
    run_record(record)
    eval_commands(tmp_path, 'atomic_ppo', '--variants', '6')
    records = read_command_file_records(tmp_path / 'eval.dat')
    pool = InProcessPool()
    monkeypatch.setattr(atomic_iteration_costs, 'worker_pool', lambda workers: pool)
    atomic_iteration_costs.iteration_costs(records, record['experiment_name'], record['uid'], workers=2)
    assert pool.calls == ['close', 'join']
