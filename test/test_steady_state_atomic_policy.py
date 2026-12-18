import json

import pytest

from param_generation import steady_state_atomic_policy
from utils.tools import get_uid

SEP = " --params '"
ATOMIC_POLICIES = [['atomic_ppo_fourier96_seed0', 'cloud_training', 'uid_a'],
                   ['atomic_ppo_affine_seed0', 'cloud_training', 'uid_b']]
ATOMIC_SPECS = [
    {'policy_id': 'atomic_ppo_fourier96_seed0', 'agent_name': 'atomic_ppo',
     'agent_args': {'training_experiment_name': 'cloud_training', 'training_uid': 'uid_a'}},
    {'policy_id': 'atomic_ppo_affine_seed0', 'agent_name': 'atomic_ppo',
     'agent_args': {'training_experiment_name': 'cloud_training', 'training_uid': 'uid_b'}},
]


def source_record(uid):
    alp = {'policy_id': 'row_gen_alp', 'agent_name': 'row_gen_alp', 'agent_args': {'coefficients': [1.0, 2.0]}}
    myopic = {'policy_id': 'myopic', 'agent_name': 'myopic', 'agent_args': {}}
    hindsight = {'policy_id': 'approx_penalized_hindsight', 'agent_name': 'approx_penalized_hindsight',
                 'agent_args': {'sample_path_number': 256}}
    return {'experiment_name': 'cs_alp_steady_state', 'mutate_val': 0.5, 'init_state': [[0, 0], [0, 0], [1]],
            'sample_path': [[1], [0], [2]], 'warm_up_periods': 2, 'env_args': {'booking_window_size': 2},
            'period_weights': [1.0, 0.99], 'terminal': 'absorbed', 'path_weight': 0.5, 'path_stratum': 0,
            'generating_function_spec': {'name': 'absorption_alp_penalty', 'coefficients': [1.0, 2.0]},
            'group_id': 'group', 'policy_specs': [alp, myopic, hindsight], 'warm_up_policy_id': 'row_gen_alp',
            'uid': uid}


def test_transform_keeps_the_instance_and_replaces_the_policies():
    record = source_record('source_uid')
    updated, source_uid = steady_state_atomic_policy.transform(record, 'cs_steady_state_atomic_ppo', ATOMIC_SPECS)
    assert source_uid == 'source_uid'
    assert {key: value for key, value in updated.items()
            if key not in ('experiment_name', 'policy_specs', 'uid', 'skip_information_relaxation')} == {
        key: value for key, value in record.items() if key not in ('experiment_name', 'policy_specs', 'uid')}
    assert updated['experiment_name'] == 'cs_steady_state_atomic_ppo'
    assert updated['policy_specs'] == [record['policy_specs'][0]] + ATOMIC_SPECS
    assert updated['skip_information_relaxation'] is True
    assert updated['uid'] == get_uid({'source_uid': 'source_uid', 'policy_specs': updated['policy_specs']})
    assert record == source_record('source_uid')


def write_source(path):
    path.write_text(''.join(f"{index} python run.py{SEP}{json.dumps([source_record(f'uid_{index}')])}'\n"
                            for index in (1, 2)))


def run_main(monkeypatch, source, dat, uid_map):
    arguments = ['steady_state_atomic_policy', '--source', str(source), '--dat', str(dat), '--uid-map', str(uid_map)]
    for policy in ATOMIC_POLICIES:
        arguments += ['--atomic-policy', *policy]
    monkeypatch.setattr('sys.argv', arguments)
    steady_state_atomic_policy.main()


def test_main_writes_one_line_per_source_line_and_the_uid_map(tmp_path, monkeypatch):
    source, dat, uid_map = tmp_path / 'source.dat', tmp_path / 'out.dat', tmp_path / 'uid_map.json'
    write_source(source)
    run_main(monkeypatch, source, dat, uid_map)
    lines = dat.read_text().splitlines()
    assert [line.split(SEP, 1)[0] for line in lines] == ['1 python run.py', '2 python run.py']
    (first,), (second,) = [json.loads(line.split(SEP, 1)[1].rsplit("'", 1)[0]) for line in lines]
    assert json.loads(uid_map.read_text()) == {first['uid']: 'uid_1', second['uid']: 'uid_2'}
    assert first['experiment_name'] == second['experiment_name'] == 'cs_alp_steady_state_atomic_ppo'
    assert first['policy_specs'][1:] == second['policy_specs'][1:] == ATOMIC_SPECS


def test_main_refuses_to_overwrite_a_command_file(tmp_path, monkeypatch):
    source, dat, uid_map = tmp_path / 'source.dat', tmp_path / 'out.dat', tmp_path / 'uid_map.json'
    write_source(source)
    dat.write_text('old')
    with pytest.raises(SystemExit):
        run_main(monkeypatch, source, dat, uid_map)
    assert dat.read_text() == 'old'
