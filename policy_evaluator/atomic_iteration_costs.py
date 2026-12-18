import argparse
import pickle

import numpy as np
import torch

import run
from experiments import get_config_by_type
from metaheuristic_algorithm.ppo_candidate_solver import heldout_costs, share_with_workers, worker_pool
from param_generation.command_files import read_command_file_records


def sample_paths(records):
    states = torch.tensor(np.array([np.concatenate(record['init_state']) for record in records], dtype=float))
    lengths = torch.tensor([len(record['sample_path']) + 1 for record in records])
    arrivals = torch.zeros((len(records), int(lengths.max()) - 1, len(records[0]['sample_path'][0])),
                           dtype=torch.float64)
    weights = torch.zeros((len(records), int(lengths.max())), dtype=torch.float64)
    for row, record in enumerate(records):
        arrivals[row, :len(record['sample_path'])] = torch.tensor(record['sample_path'], dtype=torch.float64)
        weights[row, :lengths[row]] = torch.tensor(record['period_weights'][:lengths[row]], dtype=torch.float64)
    return states, (lengths, arrivals, weights)


def same_coefficients(first, second):
    return first.keys() == second.keys() and all(np.array_equal(first[name], second[name]) for name in first)


def iteration_costs(records, training_experiment_name, training_uid, workers):
    with open(run._atomic_policy_file(training_experiment_name, training_uid), 'rb') as handle:
        saved = pickle.load(handle)
    coefficients = saved['iteration_coefficients'] + [saved['policy_coefficients']]
    env = get_config_by_type('infinite_custom', args=records[0]['env_args']).env
    agent = run.build_atomic_policy_agent(env, training_experiment_name, training_uid, iteration=1)
    states, scenarios = sample_paths(records)
    share_with_workers(agent)
    pool = worker_pool(workers)
    try:
        costs = []
        for iteration, iteration_coefficients in enumerate(coefficients):
            if iteration and same_coefficients(iteration_coefficients, coefficients[iteration - 1]):
                costs.append(costs[-1])
            else:
                costs.append(heldout_costs(pool, iteration_coefficients, states, scenarios).numpy())
        return np.array(costs)
    finally:
        if pool is not None:
            pool.close()
            pool.join()


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--dat', required=True)
    parser.add_argument('--training-experiment', required=True)
    parser.add_argument('--training-uid', required=True)
    parser.add_argument('--workers', type=int, required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args(argv)
    costs = iteration_costs(read_command_file_records(args.dat), args.training_experiment, args.training_uid,
                            args.workers)
    np.savez(args.out, policy=costs)


if __name__ == '__main__':
    main()
