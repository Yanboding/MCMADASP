"""Table tab:lb_gap_partial_relaxation: gaps to the partial-information relaxation lower bound.

usage: python -m analysis.tables.lb_gap_partial_relaxation [--records PATH ...] [--out-dir DIR]

Each record is one evaluation path of a toy64_lb_*_bounds experiment (table_toy64_lb_eval_po.dat and
table_toy64_capacity_lb_eval_po.dat) and carries the zero-penalty, ALP-based penalized, PO-based penalized and
partial-information relaxation costs. --records takes .jsonl files or result folders. The ALP lower bound is the
affine approximation at the initial state, computed from the ALP coefficients in the command files.
Each entry is 100 (partial - other) / partial with a stratified delta-method 95% half-width.
"""
import argparse
import os

import numpy as np

from analysis.common import COMMANDS_DIR, DEFAULT_OUT_DIR, RESULTS_ROOT, check_out_dir, read_dat_records, \
    read_records, stratified_moments

LABEL = 'tab:lb_gap_partial_relaxation'
TEX_FILE = 'lb_gap_partial_relaxation.tex'
DEFAULT_RECORDS = [os.path.join(RESULTS_ROOT, f'toy64_lb_{setting}_bounds')
                   for setting in ('occupancy', 'type1_share', 'type2_target', 'type1_cost', 'capacity')]
COMMAND_FILES = [os.path.join(COMMANDS_DIR, 'table_toy64_lb_eval_po.dat'),
                 os.path.join(COMMANDS_DIR, 'table_toy64_capacity_lb_eval_po.dat')]
BASE = ('toy64_lb_occupancy_bounds', 0.5)
PANELS = (
    ('Regular and overtime capacities $(C_r,C_o)$',
     (('$(6,4)$', BASE), ('$(7,3)$', ('toy64_lb_capacity_bounds', 7)), ('$(8,2)$', ('toy64_lb_capacity_bounds', 8)))),
    ('Type 1 arrival proportion (\\%)',
     (('$0.3$', ('toy64_lb_type1_share_bounds', 0.3)), ('$0.5$', ('toy64_lb_type1_share_bounds', 0.5)),
      ('$0.9$', ('toy64_lb_type1_share_bounds', 0.9)))),
    ('Type 2 waiting-time target (days)',
     (('$1$', BASE), ('$3$', ('toy64_lb_type2_target_bounds', 3)), ('$5$', ('toy64_lb_type2_target_bounds', 5)))),
    ('Type 1 waiting-cost coefficient',
     (('$10$', ('toy64_lb_type1_cost_bounds', 10)), ('$100$', BASE), ('$200$', ('toy64_lb_type1_cost_bounds', 200)))),
)
BOUNDS = ('zero_information_relaxation_cost', 'centered_alp_information_relaxation_cost',
          'centered_fitted_information_relaxation_cost')
PARTIAL = 'partial_information_relaxation_cost'
Z = 1.959963984540054


def alp_lower_bounds(command_files=COMMAND_FILES):
    values = {}
    for dat in command_files:
        for record in read_dat_records(dat):
            state = [x for part in record['init_state'] for x in part]
            coefficients = record['alp_coefficients']
            values[(record['experiment_name'], record['mutate_val'])] = \
                coefficients[0] + float(np.dot(coefficients[1:], state))
    return values


def records_by_setting(paths):
    groups = {}
    for record in read_records(paths):
        groups.setdefault((record['experiment_name'], record['mutate_val']), {})[record['uid']] = record
    return groups


def gap_cells(records, alp_value):
    strata = [r['path_stratum'] for r in records]
    partial = np.array([r[PARTIAL] for r in records], dtype=float)
    mean, cov = stratified_moments([partial], strata)
    cells = [(100 * (1 - alp_value / mean[0]), 100 * Z * alp_value / mean[0] ** 2 * np.sqrt(cov[0, 0]))]
    for key in BOUNDS:
        other = np.array([r[key] for r in records], dtype=float)
        (d, p), c = stratified_moments([partial - other, partial], strata)
        variance = c[0, 0] / p ** 2 - 2 * d * c[0, 1] / p ** 3 + d ** 2 * c[1, 1] / p ** 4
        cells.append((100 * d / p, 100 * Z * np.sqrt(max(variance, 0.0))))
    return cells


def build_rows(paths=DEFAULT_RECORDS, command_files=COMMAND_FILES, expected_paths=4096):
    groups, alp = records_by_setting(paths), alp_lower_bounds(command_files)
    panels = []
    for title, rows in PANELS:
        out = []
        for label, key in rows:
            records = list(groups.get(key, {}).values())
            if len(records) != expected_paths:
                raise ValueError(f'{key}: {len(records)} of {expected_paths} paths found')
            out.append((label, gap_cells(records, alp[key])))
        panels.append((title, out))
    return panels


def latex(panels):
    body = []
    for i, (title, rows) in enumerate(panels):
        if i:
            body.append('\\addlinespace')
        body.append(f'\\multicolumn{{5}}{{@{{}}l}}{{\\textit{{{title}}}}} \\\\')
        for label, cells in rows:
            body.append(f'\\quad {label} & ' + ' & '.join(f'${m:.3f} \\pm {h:.3f}$' for m, h in cells) + ' \\\\')
    body = '\n'.join(body)
    return f"""\\begin{{table}}[]
\\centering
\\begin{{threeparttable}}
\\caption{{Gaps to the partial-information relaxation lower bound in the illustrative examples.}}
\\label{{{LABEL}}}
\\setlength{{\\tabcolsep}}{{2pt}}
\\renewcommand{{\\arraystretch}}{{1.12}}
\\begin{{tabular*}}{{\\linewidth}}{{@{{\\extracolsep{{\\fill}}}} lcccc @{{}}}}
\\toprule
Setting & \\shortstack{{Partial\\\\relaxation LB vs.\\\\ALP LB (\\%)}}
& \\shortstack{{Partial\\\\relaxation LB vs.\\\\zero-penalty LB (\\%)}}
& \\shortstack{{Partial\\\\relaxation LB vs.\\\\ALP-based\\\\penalized LB (\\%)}}
& \\shortstack{{Partial\\\\relaxation LB vs.\\\\PO-based\\\\penalized LB (\\%)}} \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular*}}
\\end{{threeparttable}}
\\end{{table}}"""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--records', nargs='+', default=DEFAULT_RECORDS)
    parser.add_argument('--out-dir', default=DEFAULT_OUT_DIR)
    args = parser.parse_args(argv)
    try:
        out_dir = check_out_dir(args.out_dir)
    except ValueError as error:
        parser.error(str(error))
    text = latex(build_rows(args.records))
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, TEX_FILE)
    with open(path, 'w') as handle:
        handle.write(text + '\n')
    print(text)
    print('saved', path)


if __name__ == '__main__':
    main()
