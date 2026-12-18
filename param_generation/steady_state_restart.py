"""Build evaluation commands that restart the records of table_alp_steady_state.dat at their stored warm-up states.

Every record keeps its tail sample path, weights, terminal and penalty coefficients, so the policy costs are paired
with the cs_alp_steady_state results through the uid map (new uid -> source uid). The warm-up is not repeated: the
record starts at the warm-up state of cs_alp_steady_state, read from the file that maps each source uid to it. Every
evaluated policy takes the ALP coefficients of the record. Records compute policy costs only.

Run from the repository root: python -m param_generation.steady_state_restart --warmup-states FILE --dat FILE
--uid-map FILE --policy POLICY_ID [--policy ...]
"""
import argparse
import json
import os

from utils.tools import get_uid

SEP = " --params '"


def transform(record, warmup_state, name, policy_ids):
    coefficients = next(spec['agent_args']['coefficients'] for spec in record['policy_specs']
                        if spec['policy_id'] == 'row_gen_alp')
    updated = {**record, 'experiment_name': name, 'init_state': warmup_state,
               'sample_path': record['sample_path'][record['warm_up_periods']:], 'warm_up_periods': 0,
               'warm_up_policy_id': None, 'skip_information_relaxation': True,
               'policy_specs': [{'policy_id': policy_id, 'agent_name': policy_id,
                                 'agent_args': {'coefficients': coefficients}} for policy_id in policy_ids]}
    updated['uid'] = get_uid({'source_uid': record['uid'], 'policy_specs': updated['policy_specs']})
    return updated


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', default=os.path.join('commands', 'table_alp_steady_state.dat'))
    parser.add_argument('--warmup-states', required=True)
    parser.add_argument('--policy', action='append', required=True)
    parser.add_argument('--name', default='cs_alp_steady_state_restart')
    parser.add_argument('--dat', required=True)
    parser.add_argument('--uid-map', required=True)
    args = parser.parse_args()
    for path in (args.dat, args.uid_map):
        if os.path.exists(path):
            raise SystemExit(f'{path} already exists')
    with open(args.warmup_states) as handle:
        warmup_states = {row['uid']: row['warmup_state'] for row in json.load(handle)}
    uid_map = {}
    with open(args.source) as source, open(args.dat, 'w') as output:
        for line in source:
            prefix, payload = line.rstrip('\n').split(SEP, 1)
            originals = json.loads(payload.rsplit("'", 1)[0])
            records = [transform(record, warmup_states[record['uid']], args.name, args.policy)
                       for record in originals]
            uid_map.update({record['uid']: original['uid'] for record, original in zip(records, originals)})
            output.write(f'{prefix}{SEP}{json.dumps(records)}\'\n')
    with open(args.uid_map, 'w') as handle:
        json.dump(uid_map, handle)
    print(f'{len(uid_map)} records written to {args.dat}')


if __name__ == '__main__':
    main()
