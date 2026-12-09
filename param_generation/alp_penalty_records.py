"""Write fitted ALP coefficients as the penalty records that generate_params.py reads.

usage: python -m param_generation.alp_penalty_records EXPERIMENT --alp-train FILE --out-dir DIR
       python -m param_generation.alp_penalty_records NAME --alp-train FILE --out-dir DIR --mutate-val VALUE [--uid UID]

FILE is an alp_train.jsonl written by an ALP training command (one fit per environment, keyed by the environment uid).
The first form writes one record per variant of EXPERIMENT to DIR/alp_penalty_n<mutate_val>.jsonl. The second form
writes the single fit in FILE (or the fit with uid UID) to DIR/alp_penalty.jsonl, labelled NAME and VALUE.
"""
import argparse
import json
import os

from param_generation.experiment_specs import build_variation_test_env
from param_generation.registry import EXPERIMENT_SPECS
from utils import get_uid


def alp_fits(alp_train_file):
    with open(alp_train_file) as handle:
        return {record['uid']: record['result'] for record in map(json.loads, filter(str.strip, handle))}


def penalty_record(name, mutate_val, env_uid, fit, alp_train_file):
    objective = float(fit['obj_val'])
    return {'uid': get_uid({'source': env_uid, 'mutate_val': mutate_val}), 'experiment_name': name,
            'mutate_val': mutate_val, 'coefficients': [float(c) for c in fit['args']['coefficients']],
            'tight_penalized_lower_bound': objective, 'alp_objective': objective, 'source': alp_train_file}


def variant_records(experiment, alp_train_file):
    fits = alp_fits(alp_train_file)
    for (_, _, mutate_val), variant in build_variation_test_env(EXPERIMENT_SPECS[experiment]).items():
        env_uid = get_uid(variant['env_args'])
        if env_uid not in fits:
            raise SystemExit(f'{alp_train_file} has no ALP fit for {experiment}={mutate_val} (environment uid {env_uid})')
        yield f'alp_penalty_n{mutate_val}.jsonl', penalty_record(experiment, mutate_val, env_uid, fits[env_uid],
                                                                 alp_train_file)


def single_record(name, mutate_val, alp_train_file, uid):
    fits = alp_fits(alp_train_file)
    if uid is None:
        if len(fits) != 1:
            raise SystemExit(f'{alp_train_file} holds {len(fits)} fits; pick one with --uid')
        (uid,) = fits
    if uid not in fits:
        raise SystemExit(f'{alp_train_file} has no fit with uid {uid}')
    return 'alp_penalty.jsonl', penalty_record(name, mutate_val, uid, fits[uid], alp_train_file)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('experiment')
    parser.add_argument('--alp-train', required=True)
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--mutate-val', type=float)
    parser.add_argument('--uid')
    args = parser.parse_args(argv)
    if args.mutate_val is None:
        if args.experiment not in EXPERIMENT_SPECS:
            parser.error(f'unknown experiment {args.experiment}; give --mutate-val to write a single fit')
        records = list(variant_records(args.experiment, args.alp_train))
    else:
        records = [single_record(args.experiment, args.mutate_val, args.alp_train, args.uid)]
    os.makedirs(args.out_dir, exist_ok=True)
    for file_name, record in records:
        path = os.path.join(args.out_dir, file_name)
        with open(path, 'w') as handle:
            handle.write(json.dumps(record) + '\n')
        print('saved', path)


if __name__ == '__main__':
    main()
