"""Tables tab:case_study_thresholds_replication and tab:saure_ejor_replication (Appendix B.3).

usage: python -m analysis.tables.saure_ejor_replication [--results-dir DIR] [--out-dir DIR] [--refresh]

DIR holds the results of table_saure_ejor_replication_2048.dat (ALP and myopic policies, empty start, 750-day
warm-up, 750 evaluation days). Both tables come from experiments/new_result_aggregration.py. The column with the
costs reported by Saure et al. (2012) is typed in the manuscript and is not produced here. The tables are cached in
<results folder>/analysis_cache/saure_ejor_replication.pkl; --refresh rebuilds them from the records.
"""
import argparse
import os

from analysis.common import DEFAULT_OUT_DIR, RESULTS_ROOT, cached, check_out_dir

DEFAULT_RESULTS_DIR = os.path.join(RESULTS_ROOT, 'cs_saure_replication_2048')
TEX_FILE = 'saure_ejor_replication.tex'
CACHE_FILE, CACHE_VERSION = 'saure_ejor_replication.pkl', 1


def tables(results_dir, refresh=False):
    from experiments import get_config_by_type
    from experiments.new_result_aggregration import SimulateEvaluationResult, saure_ejor_replication_table
    ser = SimulateEvaluationResult(results_dir, '*.jsonl', get_config_by_type('ejor').env, is_reuse=not refresh)
    thresholds = ser.waiting_time_target_ptc_table(label='tab:case_study_thresholds_replication')
    costs = saure_ejor_replication_table(os.path.dirname(results_dir), os.path.basename(results_dir), '*.jsonl',
                                         is_reuse=True)
    return {'text': thresholds + '\n\n' + costs}


def load_tables(results_dir, refresh=False):
    return cached(results_dir, CACHE_FILE, CACHE_VERSION, lambda: tables(results_dir, refresh), refresh)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--results-dir', default=DEFAULT_RESULTS_DIR)
    parser.add_argument('--out-dir', default=DEFAULT_OUT_DIR)
    parser.add_argument('--refresh', action='store_true', help='rebuild the numbers from the records')
    args = parser.parse_args(argv)
    try:
        out_dir = check_out_dir(args.out_dir)
    except ValueError as error:
        parser.error(str(error))
    data, source = load_tables(os.path.abspath(args.results_dir), args.refresh)
    text = data['text']
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, TEX_FILE)
    with open(path, 'w') as handle:
        handle.write(text + '\n')
    print(text)
    print('cache:', 'used' if source == 'cache' else 'built')
    print('saved', path)


if __name__ == '__main__':
    main()
