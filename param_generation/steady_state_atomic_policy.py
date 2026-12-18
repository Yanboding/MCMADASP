"""Build evaluation commands for trained atomic policies from table_alp_steady_state.dat.

Every record keeps its initial state, sample path, warm-up, weights and penalty coefficients for the
policy-cost accounting. The evaluated policies change: row_gen_alp stays because it drives the shared
warm-up, and myopic and approx_penalized_hindsight become the atomic policies given by --atomic-policy.
Records compute policy costs only: no information-relaxation solves. The costs of the other policies and
the bounds come from the existing cs_alp_steady_state results, joined through the uid map
(new uid -> table_alp_steady_state.dat uid). The atomic policies are read by run.py from
experiments/results/<training experiment>/atomic_policy/<training uid>.pkl.

Run from the repository root: python -m param_generation.steady_state_atomic_policy --dat FILE --uid-map FILE
--atomic-policy POLICY_ID TRAINING_EXPERIMENT TRAINING_UID [--atomic-policy ...]
"""
import argparse
import json
import os

from utils.tools import get_uid

SEP = " --params '"


def transform(record, name, atomic_specs):
    source_uid = record['uid']
    warm = next(spec for spec in record['policy_specs'] if spec['policy_id'] == record['warm_up_policy_id'])
    updated = {**record, 'experiment_name': name, 'policy_specs': [warm] + atomic_specs,
               'skip_information_relaxation': True}
    updated['uid'] = get_uid({'source_uid': source_uid, 'policy_specs': updated['policy_specs']})
    return updated, source_uid


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', default=os.path.join('commands', 'table_alp_steady_state.dat'))
    parser.add_argument('--atomic-policy', nargs=3, action='append', required=True,
                        metavar=('POLICY_ID', 'TRAINING_EXPERIMENT', 'TRAINING_UID'))
    parser.add_argument('--name', default='cs_alp_steady_state_atomic_ppo')
    parser.add_argument('--dat', required=True)
    parser.add_argument('--uid-map', required=True)
    args = parser.parse_args()
    for path in (args.dat, args.uid_map):
        if os.path.exists(path):
            raise SystemExit(f'{path} already exists')
    atomic_specs = [{'policy_id': policy_id, 'agent_name': 'atomic_ppo',
                     'agent_args': {'training_experiment_name': experiment, 'training_uid': uid}}
                    for policy_id, experiment, uid in args.atomic_policy]
    uid_map = {}
    with open(args.source) as source, open(args.dat, 'w') as output:
        for line in source:
            prefix, payload = line.rstrip('\n').split(SEP, 1)
            records = []
            for record in json.loads(payload.rsplit("'", 1)[0]):
                updated, source_uid = transform(record, args.name, atomic_specs)
                uid_map[updated['uid']] = source_uid
                records.append(updated)
            output.write(f'{prefix}{SEP}{json.dumps(records)}\'\n')
    with open(args.uid_map, 'w') as handle:
        json.dump(uid_map, handle)
    print(f'{len(uid_map)} records written to {args.dat}')


if __name__ == '__main__':
    main()
