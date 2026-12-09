"""Table tab:policy_performance_scaling: policy costs, improvement over Myopic and gaps to the lower bounds.

usage: python -m analysis.tables.policy_performance_scaling [--records PATH ...] [--po-records PATH ...]
                                                           [--out-dir DIR] [--refresh]

--records holds the toy_scaled results (table_toy_scaled.dat: ALP, Myopic and ALP-based penalized hindsight
policies, each record with the zero-penalty, ALP-based penalized and partial-information relaxation costs of its path).
--po-records holds the toy_scaled_po_policy results (table_toy_scaled_po_policy.dat: PO-based penalized hindsight
policy). PO records are matched to the toy_scaled path with the same instance, stratum, sample path and initial state,
so every policy is compared on the same paths and the same lower bounds. The extracted numbers are cached in
<first --records folder>/analysis_cache/policy_performance_scaling.pkl; --refresh rebuilds them.
"""
import argparse
import json
import os

import numpy as np

from analysis.common import COMMANDS_DIR, DEFAULT_OUT_DIR, RESULTS_ROOT, cached, check_out_dir, read_dat_records, \
    read_records

LABEL = 'tab:policy_performance_scaling'
TEX_FILE = 'policy_performance_scaling.tex'
CACHE_FILE, CACHE_VERSION = 'policy_performance_scaling.pkl', 1
DEFAULT_RECORDS = [os.path.join(RESULTS_ROOT, 'toy_scaled')]
DEFAULT_PO_RECORDS = [os.path.join(RESULTS_ROOT, 'toy_scaled_po_policy')]
COMMAND_FILE = os.path.join(COMMANDS_DIR, 'table_toy_scaled.dat')
PO_COMMAND_FILE = os.path.join(COMMANDS_DIR, 'table_toy_scaled_po_policy.dat')
SIZES = ((1, '(1,2,6,4)'), (5, '(5,10,30,20)'), (10, '(10,20,60,40)'))
POLICIES = (('alp_penalized_hindsight', 'ALP-penalized hindsight'), ('po_penalized_hindsight', 'PO-penalized hindsight'),
            ('myopic', 'Myopic'), ('row_gen_alp', 'ALP'))
BOUNDS = (('zero_information_relaxation_cost', 'Zero-penalty gap'),
          ('penalized_information_relaxation_cost', 'ALP-penalty gap'),
          ('partial_information_relaxation_cost', 'Partial-relaxation gap'))
CONFIDENCE = 0.95


def path_key(record):
    return record['mutate_val'], record['path_stratum'], json.dumps(record['sample_path']), \
        json.dumps(record['init_state'])


def po_uid_to_path_uid():
    paths = {path_key(record): record['uid'] for record in read_dat_records(COMMAND_FILE)}
    return {record['uid']: paths[path_key(record)] for record in read_dat_records(PO_COMMAND_FILE)}


def build_numbers(records, po_records):
    costs, bounds, strata, sizes = {}, {}, {}, {}
    for record in read_records(records):
        if 'total_cost' not in record:
            continue
        uid = record['uid']
        costs[(record['policy_id'], uid)] = record['total_cost']
        bounds[uid] = {key: record[key] for key, _ in BOUNDS}
        strata[uid], sizes[uid] = record['path_stratum'], record['mutate_val']
    to_path = po_uid_to_path_uid()
    for record in read_records(po_records):
        if record.get('policy_id') == 'po_penalized_hindsight' and 'total_cost' in record:
            costs[('po_penalized_hindsight', to_path[record['uid']])] = record['total_cost']
    return {'costs': costs, 'bounds': bounds, 'strata': strata, 'sizes': sizes}


def load_numbers(records, po_records, refresh=False):
    return cached(records[0], CACHE_FILE, CACHE_VERSION, lambda: build_numbers(records, po_records), refresh)


def stratified(values, strata):
    from utils.stratified_running_stat import StratifiedRunningStats
    stats = StratifiedRunningStats()
    for value, stratum in zip(values, strata):
        stats.record(value, None, stratum)
    return stats.mean, stats.half_window(CONFIDENCE)


def ratio(numerator, denominator, strata):
    from experiments.new_result_aggregration import _stratified_relative_improvement
    return _stratified_relative_improvement(numerator, denominator, np.ones(len(strata)), np.asarray(strata),
                                            CONFIDENCE)


def number(value, decimals):
    return f'{value:,.{decimals}f}'.replace(',', '{,}')


def pair(mean, half_width, decimals=0, hw_decimals=1):
    return f'\\({number(mean, decimals)} \\pm {number(half_width, hw_decimals)}\\)'


def size_cells(numbers, policy_id, size, expected_paths=4096):
    uids = sorted(uid for uid, s in numbers['sizes'].items() if s == size)
    missing = [uid for uid in uids for pid in (policy_id, 'myopic') if (pid, uid) not in numbers['costs']]
    if missing or len(uids) != expected_paths:
        raise ValueError(f'size {size}: {len(uids)} paths, {len(missing)} policy costs missing for {policy_id}')
    strata = [numbers['strata'][uid] for uid in uids]
    cost = np.array([numbers['costs'][(policy_id, uid)] for uid in uids])
    myopic = np.array([numbers['costs'][('myopic', uid)] for uid in uids])
    cells = {'Policy cost': (f'\\makebox[0pt][r]{{{pair(*stratified(cost, strata), 2, 2)}}}', '')}
    if policy_id != 'myopic':
        cells['Improvement over Myopic'] = (pair(*stratified(myopic - cost, strata)),
                                            pair(*ratio(myopic - cost, myopic, strata), 1))
    for key, label in BOUNDS:
        bound = np.array([numbers['bounds'][uid][key] for uid in uids])
        cells[label] = (pair(*stratified(cost - bound, strata)), pair(*ratio(cost - bound, bound, strata), 1))
    return cells


def latex(numbers):
    blocks = []
    for policy_id, name in POLICIES:
        per_size = [size_cells(numbers, policy_id, size) for size, _ in SIZES]
        lines = [f'{name} & & & & & & \\\\']
        for label in per_size[0]:
            lines.append(f'\\quad {label} & ' + ' & '.join(c for cells in per_size for c in cells[label]) + ' \\\\')
        blocks.append('\n'.join(lines))
    body = '\n\\addlinespace[2pt]\n'.join(blocks)
    header = ' & '.join(f'\\multicolumn{{2}}{{c}}{{\\({label}\\)}}' for _, label in SIZES)
    return f"""\\begin{{table}}[]
\\centering
\\begin{{threeparttable}}
\\caption{{Policy performance under instance scaling.}}
\\label{{{LABEL}}}
\\footnotesize
\\setlength{{\\tabcolsep}}{{2pt}}
\\renewcommand{{\\arraystretch}}{{1.12}}
\\begin{{tabular*}}{{\\linewidth}}{{@{{\\extracolsep{{\\fill}}}} lrrrrrr @{{}}}}
\\toprule
\\((\\lambda_1,\\lambda_2,C_r,C_o)\\) & {header} \\\\
\\cmidrule(lr){{2-3}} \\cmidrule(lr){{4-5}} \\cmidrule(lr){{6-7}}
& 95\\% CI & Gap \\% & 95\\% CI & Gap \\% & 95\\% CI & Gap \\% \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular*}}
\\end{{threeparttable}}
\\end{{table}}"""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--records', nargs='+', default=DEFAULT_RECORDS)
    parser.add_argument('--po-records', nargs='+', default=DEFAULT_PO_RECORDS)
    parser.add_argument('--out-dir', default=DEFAULT_OUT_DIR)
    parser.add_argument('--refresh', action='store_true', help='rebuild the numbers from the records')
    args = parser.parse_args(argv)
    try:
        out_dir = check_out_dir(args.out_dir)
    except ValueError as error:
        parser.error(str(error))
    numbers, source = load_numbers(args.records, args.po_records, args.refresh)
    text = latex(numbers)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, TEX_FILE)
    with open(path, 'w') as handle:
        handle.write(text + '\n')
    print(text)
    print('cache:', 'used' if source == 'cache' else 'built')
    print('saved', path)


if __name__ == '__main__':
    main()
