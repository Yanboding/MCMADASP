"""Build evaluation commands for the PO-penalized hindsight policy from table_toy_scaled.dat.

Every record keeps its sample path, warm-up, weights and penalty coefficients for the
policy-cost accounting (the ALP coefficients). The evaluated policies change:
row_gen_alp stays because it drives the shared warm-up, and alp_penalized_hindsight
becomes po_penalized_hindsight with the PO coefficients of the record's mutate_val.
Records compute policy costs only: no information-relaxation or partial-relaxation
solves. Lower-bound columns come from the existing toy_scaled results, joined through
the uid map (new uid -> table_toy_scaled.dat uid).

Run from the repository root: python -m param_generation.toy_scaled_po_policy --po-dir DIR --dat FILE --uid-map FILE
"""
import argparse
import copy
import json
import os

from param_generation.caching import load_trained_coefficient_record_from_folder
from utils.tools import get_uid

SEP = " --params '"


def po_coefficients(folder, mutate_val):
    record = load_trained_coefficient_record_from_folder(
        None, mutate_val=mutate_val, sample_path_number=512, folder_path=folder)
    if record is None:
        raise SystemExit(f'{folder} has no PO coefficients for mutate_val {mutate_val}')
    return [float(value) for value in record['coefficients']]


def transform(record, name, coefficients):
    source_uid = record['uid']
    alp = next(spec for spec in record['policy_specs'] if spec['policy_id'] == 'alp_penalized_hindsight')
    warm = next(spec for spec in record['policy_specs'] if spec['policy_id'] == record['warm_up_policy_id'])
    po = copy.deepcopy(alp)
    po['policy_id'] = 'po_penalized_hindsight'
    po['agent_args']['generating_function_spec']['coefficients'] = coefficients
    updated = {**record, 'experiment_name': name, 'policy_specs': [warm, po], 'skip_information_relaxation': True}
    del updated['partial_information_arrival_stream']
    updated['uid'] = get_uid({'source_uid': source_uid, 'policy_specs': updated['policy_specs']})
    return updated, source_uid


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', default=os.path.join('commands', 'table_toy_scaled.dat'))
    parser.add_argument('--po-dir', required=True)
    parser.add_argument('--name', default='toy_scaled_po_policy')
    parser.add_argument('--dat', required=True)
    parser.add_argument('--uid-map', required=True)
    args = parser.parse_args()
    for path in (args.dat, args.uid_map):
        if os.path.exists(path):
            raise SystemExit(f'{path} already exists')
    coefficients, uid_map = {}, {}
    with open(args.source) as source, open(args.dat, 'w') as output:
        for line in source:
            prefix, payload = line.rstrip('\n').split(SEP, 1)
            records = []
            for record in json.loads(payload.rsplit("'", 1)[0]):
                value = record['mutate_val']
                if value not in coefficients:
                    coefficients[value] = po_coefficients(args.po_dir, value)
                updated, source_uid = transform(record, args.name, coefficients[value])
                uid_map[updated['uid']] = source_uid
                records.append(updated)
            output.write(f'{prefix}{SEP}{json.dumps(records)}\'\n')
    with open(args.uid_map, 'w') as handle:
        json.dump(uid_map, handle)
    print(f'{len(uid_map)} records written to {args.dat}')


if __name__ == '__main__':
    main()
