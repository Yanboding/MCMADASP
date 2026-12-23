import argparse
import multiprocessing
import pickle

import numpy as np
import torch

import run
from experiments import get_config_by_type
from metaheuristic_algorithm.ppo_solver import load_network_coefficients
from param_generation.command_files import read_command_file_records

CHUNK_PATHS = 32
_SHARED = {}


def sample_paths(records):
    """The first states of the paths, the numbers of periods, and the arrivals and weights of every period. The arrivals
    after the last period are zero."""
    states = torch.tensor(np.array([np.concatenate(record['init_state']) for record in records], dtype=float))
    lengths = torch.tensor([len(record['sample_path']) + 1 for record in records])
    arrivals = torch.zeros((len(records), int(lengths.max()), len(records[0]['sample_path'][0])), dtype=torch.float64)
    weights = torch.zeros((len(records), int(lengths.max())), dtype=torch.float64)
    for row, record in enumerate(records):
        arrivals[row, :len(record['sample_path'])] = torch.tensor(record['sample_path'], dtype=torch.float64)
        weights[row, :lengths[row]] = torch.tensor(record['period_weights'][:lengths[row]], dtype=torch.float64)
    return states, lengths, arrivals, weights


def _path_costs(arguments):
    """The policy cost of the most probable atomic actions of the policy network with the coefficients on some paths."""
    coefficients, paths = arguments
    agent, (states, lengths, arrivals, weights) = _SHARED['agent'], [column[paths] for column in _SHARED['paths']]
    load_network_coefficients(agent.policy_network, coefficients)
    waiting = slice(2 * agent.env.planning_horizon, None)
    costs, period, running = torch.zeros(len(paths), dtype=torch.float64), 0 * lengths, torch.arange(len(paths))
    while len(running):
        visited, periods = states[running], period[running]
        actions = agent._probabilities(visited, agent._feasible(visited)).argmax(dim=1)
        ends = actions == agent.end_of_period_action
        booked_states, booking_costs = agent._book(visited, torch.where(ends, 0, actions))
        next_period_states = agent._next_period_states(visited)
        next_period_states[:, waiting] += arrivals[running, periods]
        costs[running] += weights[running, periods] * torch.where(
            ends, visited[:, waiting] @ agent.postponing_costs, booking_costs)
        states[running] = torch.where(ends[:, None], next_period_states, booked_states)
        period[running] += ends
        running = running[period[running] < lengths[running]]
    return costs


def worker_pool(workers):
    return multiprocessing.get_context('fork').Pool(workers, initializer=torch.set_num_threads, initargs=(1,))


def policy_costs(agent, coefficients, paths, pool):
    """The policy cost of the policy with the coefficients on every path."""
    states, lengths, arrivals, weights = paths
    if pool is None:
        load_network_coefficients(agent.policy_network, coefficients)
        periods, borders = torch.arange(weights.shape[1]) < lengths[:, None], np.append(0, np.cumsum(lengths.numpy()))
        return agent.path_costs(agent.policy_network, (
            agent.rows(states), borders, arrivals[periods].numpy().astype(np.int16), weights[periods].numpy()))
    chunks = torch.arange(len(states)).split(CHUNK_PATHS)
    return torch.cat(pool.map(_path_costs, [(coefficients, chunk) for chunk in chunks], chunksize=1)).numpy()


def same_coefficients(first, second):
    return first.keys() == second.keys() and all(np.array_equal(first[name], second[name]) for name in first)


def iteration_costs(records, training_experiment_name, training_uid, workers):
    with open(run._atomic_policy_file(training_experiment_name, training_uid), 'rb') as handle:
        saved = pickle.load(handle)
    coefficients = saved['iteration_coefficients'] + [saved['policy_coefficients']]
    env = get_config_by_type('infinite_custom', args=records[0]['env_args']).env
    agent = run.build_atomic_policy_agent(env, training_experiment_name, training_uid, iteration=1)
    paths = sample_paths(records)
    if saved['record']['agent_args']['agent_name'] == 'atomic_coupled_rollouts':
        import numba
        numba.set_num_threads(min(workers, numba.config.NUMBA_NUM_THREADS))
        pool = None
    else:
        _SHARED.update(agent=agent, paths=paths)
        pool = worker_pool(workers)
    try:
        costs = []
        for iteration, iteration_coefficients in enumerate(coefficients):
            if iteration and same_coefficients(iteration_coefficients, coefficients[iteration - 1]):
                costs.append(costs[-1])
            else:
                costs.append(policy_costs(agent, iteration_coefficients, paths, pool))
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
