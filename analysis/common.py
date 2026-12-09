"""Parts shared by the analysis modules: folders, the per-module cache and the output-directory guard."""
import os
import pickle

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_ROOT = os.path.join(REPO_ROOT, 'experiments', 'results')
DEFAULT_RESULTS_DIR = os.path.join(RESULTS_ROOT, 'cs_alp_steady_state')
COMMANDS_DIR = os.path.join(REPO_ROOT, 'commands')
DEFAULT_OUT_DIR = os.path.join(REPO_ROOT, 'experiments', 'figures')
CACHE_DIR = 'analysis_cache'


def cached(results_dir, file_name, version, build, refresh=False):
    """Return (data, 'cache' or 'built').

    data is read from <results_dir>/analysis_cache/<file_name> when that file exists, carries `version` and
    refresh is False; otherwise data = build() is computed, tagged with `version` and saved there.
    This is the only file an analysis module writes inside the results tree.
    """
    path = os.path.join(results_dir, CACHE_DIR, file_name)
    if not refresh and os.path.exists(path):
        with open(path, 'rb') as handle:
            data = pickle.load(handle)
        if data.get('version') == version:
            return data, 'cache'
    data = build()
    data['version'] = version
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as handle:
        pickle.dump(data, handle, protocol=pickle.HIGHEST_PROTOCOL)
    return data, 'built'


def check_out_dir(out_dir):
    """Resolve the output directory; raise ValueError if it lies in experiments/results."""
    results = os.path.realpath(RESULTS_ROOT)
    resolved = os.path.realpath(out_dir)
    if resolved == results or resolved.startswith(results + os.sep):
        raise ValueError('the output directory must not be inside experiments/results')
    return resolved


def read_records(paths):
    """Yield the JSON records of every .jsonl file given, directly or inside a folder (recursively)."""
    import glob
    import json
    for path in paths:
        files = sorted(glob.glob(os.path.join(path, '**', '*.jsonl'), recursive=True)) if os.path.isdir(path) else [path]
        for file in files:
            with open(file) as handle:
                for line in handle:
                    if line.strip():
                        yield json.loads(line)


def read_dat_records(dat_file):
    """Yield the run.py records of a command file whose lines are `<id> python run.py --params '<json>'`."""
    import json
    with open(dat_file) as handle:
        for line in handle:
            params = json.loads(line.split(" --params '", 1)[1].rsplit("'", 1)[0])
            yield from params if isinstance(params, list) else [params]


def stratified_moments(columns, strata):
    """Stratified mean vector and covariance matrix of the mean; every stratum has the same weight."""
    import numpy as np
    columns = [np.asarray(column, dtype=float) for column in columns]
    strata = np.asarray(strata)
    levels = np.unique(strata)
    mean, cov = np.zeros(len(columns)), np.zeros((len(columns), len(columns)))
    for level in levels:
        index = strata == level
        block = np.vstack([column[index] for column in columns])
        mean += block.mean(axis=1) / len(levels)
        if index.sum() > 1:
            cov += np.atleast_2d(np.cov(block)) / index.sum() / len(levels) ** 2
    return mean, cov
