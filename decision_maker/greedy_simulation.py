"""The atomic MDP under the greedy policy of equation (1), compiled with numba. A state is a row: the slots booked by
day, where those above the regular capacity are overtime, and the waiting patients by type. The atomic action
day * number of types + i books a patient of type i from this day on, the largest one ends the period, and GREEDY
stands for the one of the policy."""
from collections import namedtuple

import numba
import numpy as np

GREEDY = -1

# One hidden layer of ReLU units. Their inputs are bias + slots booked @ slots + overtime @ overtime + waiting patients
# @ waiting, and output k is their positive parts @ outputs[k] + constants[k]. actions: the change of the inputs by
# every atomic action without overtime.
Network = namedtuple('Network', 'bias slots overtime waiting actions outputs constants')
# treatments[i, j]: the slots of a treatment of type i on its day j.
Problem = namedtuple('Problem', 'treatments waiting_costs overtime_costs postponing_costs regular_capacity capacity '
                                'discount_factor')


def problem_arrays(env, discount_factor):
    return Problem(*(np.ascontiguousarray(part, np.float32) for part in (
                       env.treatment_pattern.T, env.waiting_cost_coeffs, env.overtime_cost_coeffs,
                       env.postponing_cost_coeffs)),
                   np.float32(env.regular_capacity), np.float32(env.regular_capacity + env.overtime_capacity),
                   float(discount_factor))


def add(units, factor, change):
    for m in range(len(units)):
        units[m] += factor * change[m]


def value_after(units, change, output):
    """The output without its constant when the inputs of the units are units + change."""
    value = np.float32(0)
    for m in range(len(units)):
        unit = units[m] + change[m]
        if unit > 0:
            value += output[m] * unit
    return value


def units_at(slots, waiting, network, problem):
    """The inputs of the hidden units at a state."""
    units = network.bias.copy()
    for d in range(len(slots)):
        if slots[d] > 0:
            add(units, slots[d], network.slots[d])
        if slots[d] > problem.regular_capacity:
            add(units, slots[d] - problem.regular_capacity, network.overtime[d])
    for i in range(len(waiting)):
        if waiting[i] > 0:
            add(units, waiting[i], network.waiting[i])
    return units


def add_booking(units, slots, day, i, network, problem):
    """Adds the booking (day, i) at a state with the given slots to the units and returns its atomic cost."""
    cost = problem.waiting_costs[day, i]
    add(units, np.float32(1), network.actions[day * len(problem.treatments) + i])
    for j in range(problem.treatments.shape[1]):
        added = problem.treatments[i, j]
        overtime = min(slots[day + j] + added - problem.regular_capacity, added)
        if overtime > 0:
            add(units, overtime, network.overtime[day + j])
            cost += overtime * problem.overtime_costs[day + j]
    return cost


def most_slots(slots, day, i, treatments):
    """The largest number of slots after the booking (day, i) on the days of its treatment."""
    most, booked, added = np.float32(0), slots[day:], treatments[i]
    for j in range(len(added)):
        if added[j] > 0:
            most = max(most, booked[j] + added[j])
    return most


def greedy_action(slots, waiting, units, network, problem):
    """Equation (1): the feasible atomic action with the lowest atomic cost plus value after it."""
    window, num_types = problem.waiting_costs.shape
    end, change = window * num_types, np.empty_like(units)
    action, lowest = end, np.float32(np.inf)
    for day in range(window):
        for i in range(num_types):
            if waiting[i] == 0:
                continue
            most, row = most_slots(slots, day, i, problem.treatments), day * num_types + i
            if most > problem.capacity:
                continue
            if most > problem.regular_capacity:
                change[:] = 0
                value = add_booking(change, slots, day, i, network, problem)
                value += value_after(units, change, network.outputs[0])
            else:
                value = problem.waiting_costs[day, i] + value_after(units, network.actions[row], network.outputs[0])
            if value < lowest:
                action, lowest = row, value
    end_value = network.constants[1] + value_after(units, network.actions[end], network.outputs[1])
    for i in range(num_types):
        end_value += waiting[i] * problem.postponing_costs[i]
    return action if lowest + network.constants[0] <= end_value else end


def finish_period(state, action, network, problem, most=np.inf):
    """Takes the atomic action and then the greedy ones until the period ends or `most` bookings are made. Returns the
    cost of the period and the number of bookings; the state becomes the one after them."""
    horizon, sessions = len(problem.overtime_costs), problem.treatments.shape[1]
    slots, waiting = state[:horizon], state[horizon:]
    units, cost, bookings = units_at(slots, waiting, network, problem), 0.0, 0
    while bookings < most:
        if action == GREEDY:
            action = greedy_action(slots, waiting, units, network, problem)
        if action == problem.waiting_costs.size:
            break
        day, i = divmod(action, len(waiting))
        cost += add_booking(units, slots, day, i, network, problem)
        slots[day:day + sessions] += problem.treatments[i]
        waiting[i] -= 1
        bookings += 1
        action = GREEDY
    for i in range(len(waiting)):
        cost += waiting[i] * problem.postponing_costs[i]
    return cost, bookings


def start_period(state, arrivals):
    """The state at the end of a period becomes the first state of the next one."""
    horizon = len(state) - len(arrivals)
    state[:horizon - 1] = state[1:horizon]
    state[horizon - 1] = 0
    state[horizon:] += arrivals


def simulated_paths(states, borders, arrivals, network, problem):
    """Follows the policy on the sample paths, in a random order that gives every thread about the same work: path r
    starts in states[r] and has the periods borders[r]:borders[r + 1], and arrivals[t] are the new patients after
    period t. Returns the first state, the number of bookings and the cost of every period."""
    first_states = np.empty((len(arrivals), states.shape[1]), np.int16)
    bookings, costs = np.empty(len(arrivals), np.int64), np.empty(len(arrivals))
    order = np.random.permutation(len(states))
    for q in numba.prange(len(states)):
        r = order[q]
        state = states[r].astype(np.float32)
        for t in range(borders[r], borders[r + 1]):
            first_states[t] = state
            costs[t], bookings[t] = finish_period(state, GREEDY, network, problem)
            start_period(state, arrivals[t])
    return first_states, bookings, costs


def states_after(states, steps, network, problem):
    """The states after steps[n] atomic actions of the policy from every state states[n]."""
    result = states.astype(np.float32)
    for n in numba.prange(len(states)):
        finish_period(result[n], GREEDY, network, problem, steps[n])
    return result.astype(np.int16)


def simulated_branches(states, begin, actions, borders, arrivals, likelihood_ratios, network, problem):
    """Follows the policy from every state states[n] of period begin[n] on one branch for each of the atomic actions
    actions[n], with the same arrivals, until the branches meet or their path ends. Returns the costs of the branches
    of every state, and for every later period, state by state, the number n, the first states of the branches and
    their costs from the period until they meet."""
    end, branches = borders[np.searchsorted(borders, begin, side='right')], actions.shape[1]
    first = np.cumsum(end - begin) - (end - begin)
    number = np.full(np.sum(end - begin), -1)
    first_states = np.empty((len(number), branches, states.shape[1]), np.int16)
    costs = np.empty((len(number), branches))
    order = np.random.permutation(len(states))
    for q in numba.prange(len(states)):
        n = order[q]
        shift, current = first[n] - begin[n], np.empty((branches, states.shape[1]), np.float32)
        current[:] = states[n]
        for t in range(begin[n], end[n]):
            number[t + shift] = n
            first_states[t + shift] = current
            for b in range(branches):
                action = actions[n, b] if t == begin[n] else GREEDY
                costs[t + shift, b] = finish_period(current[b], action, network, problem)[0]
                start_period(current[b], arrivals[t])
            if np.all(current == current[0]):
                break
        for t in range(t - 1, begin[n] - 1, -1):
            costs[t + shift] += likelihood_ratios[t + 1] / likelihood_ratios[t] * costs[t + shift + 1]
    number[first] = -1
    later = np.flatnonzero(number >= 0)
    return costs[first], number[later], first_states[later], costs[later]


def finished_periods(states, network, problem):
    """Follows the policy from every state until the period ends. Returns the costs and the states at the ends."""
    rows = states.reshape(-1, states.shape[-1])
    costs, ends = np.empty(len(rows), np.float32), np.empty_like(rows)
    for n in numba.prange(len(rows)):
        state = rows[n].astype(np.float32)
        costs[n], _ = finish_period(state, GREEDY, network, problem)
        ends[n] = state
    return costs.reshape(states.shape[:-1]), ends.reshape(states.shape)


def mean_units(units, changes):
    """The means of the outputs of the hidden units when their inputs are units + one of the changes."""
    means = np.zeros_like(units)
    for j in range(len(changes)):
        for m in range(len(units)):
            means[m] += max(units[m] + changes[j, m], np.float32(0))
    return means / np.float32(len(changes))


def next_value(state, changes, value_network, problem):
    """The discounted mean of the value network at the first state of the next period, from the state at the end of a
    period. changes: the change of the inputs of the units by every arrival vector."""
    horizon, value = len(problem.overtime_costs), 0.0
    units = units_at(state[1:horizon], state[horizon:], value_network, problem)
    for j in range(len(changes)):
        value += value_after(units, changes[j], value_network.outputs[0])
    return problem.discount_factor * (value / len(changes) + value_network.constants[0])


def next_units(ends, arrival_vectors, value_network, problem):
    """The discounted means of the outputs of the hidden units of the value network at the first state of the next
    period, for every state in ends."""
    horizon, rows = len(problem.overtime_costs), ends.reshape(-1, ends.shape[-1])
    means, changes = np.zeros((len(rows), len(value_network.bias)), np.float32), arrival_vectors @ value_network.waiting
    for n in numba.prange(len(rows)):
        slots, waiting = rows[n, 1:horizon].astype(np.float32), rows[n, horizon:].astype(np.float32)
        units = units_at(slots, waiting, value_network, problem)
        for j in range(len(changes)):
            for m in range(len(units)):
                means[n, m] += max(units[m] + changes[j, m], np.float32(0))
        means[n] *= problem.discount_factor / len(changes)
    return means.reshape(ends.shape[:-1] + (-1,))


def costs_to_go(states, feasible, arrival_vectors, network, value_network, problem):
    """Equation (2): the cost of the branch until the period ends plus the value after it for every feasible atomic
    action of the states, and zero for the others."""
    values, changes = np.zeros(feasible.shape, np.float32), arrival_vectors @ value_network.waiting
    for n in numba.prange(len(states)):
        for action in np.flatnonzero(feasible[n]):
            state = states[n].astype(np.float32)
            cost, _ = finish_period(state, action, network, problem)
            values[n, action] = cost + next_value(state, changes, value_network, problem)
    return values


def upper_costs_to_go(states, feasible, present, arrival_vectors, network, value_network, problem, quantile):
    """Equation (2) plus quantile standard errors of its difference to that of the atomic action present[n], for every
    feasible atomic action of the states, and zero for the others. The first output of the value network is that of
    equation (2). Each of the others leaves out one group of sample paths, which gives the standard errors
    (jackknife)."""
    values, changes = np.zeros(feasible.shape, np.float32), arrival_vectors @ value_network.waiting
    horizon, coefficients = len(problem.overtime_costs), np.ascontiguousarray(value_network.outputs.T)
    groups = coefficients.shape[1] - 1
    for n in numba.prange(len(states)):
        actions = np.flatnonzero(feasible[n])
        found = np.zeros((len(actions), groups + 1), np.float32)
        for a in range(len(actions)):
            state = states[n].astype(np.float32)
            cost, _ = finish_period(state, actions[a], network, problem)
            units = units_at(state[1:horizon], state[horizon:], value_network, problem)
            means = mean_units(units, changes)
            for m in range(len(means)):
                add(found[a], means[m], coefficients[m])
            found[a] = cost + problem.discount_factor * (found[a] + value_network.constants)
        others = found[:, 1:] - found[np.searchsorted(actions, present[n]), 1:]
        for a in range(len(actions)):
            squares = np.sum((others[a] - others[a].mean()) ** 2)
            values[n, actions[a]] = found[a, 0] + quantile * np.sqrt(squares * (groups - 1) / groups)
    return values


def action_values(states, feasible, network, problem):
    """Equation (1): the atomic cost plus the value after it for every feasible atomic action of the states, and zero
    for the others."""
    horizon, num_types = len(problem.overtime_costs), len(problem.treatments)
    values = np.zeros(feasible.shape, np.float32)
    for n in numba.prange(len(states)):
        slots, waiting = states[n, :horizon].astype(np.float32), states[n, horizon:].astype(np.float32)
        units, end = units_at(slots, waiting, network, problem), feasible.shape[1] - 1
        for action in np.flatnonzero(feasible[n]):
            change, output = np.zeros_like(units), int(action == end)
            if action == end:
                cost = waiting @ problem.postponing_costs
            else:
                cost = add_booking(change, slots, action // num_types, action % num_types, network, problem)
            values[n, action] = cost + network.constants[output] + value_after(units, change, network.outputs[output])
    return values


def network_arrays(rows, constants, problem):
    """The arrays of a network from a matrix that has them one after the other in its rows."""
    horizon = len(problem.overtime_costs)
    first_waiting, first_action = 1 + 2 * horizon, 1 + 2 * horizon + len(problem.treatments)
    return Network(rows[0], rows[1:1 + horizon], rows[1 + horizon:first_waiting], rows[first_waiting:first_action],
                   rows[first_action:-2], rows[-2:], constants)


def action_value_gradients(states, slopes, network, problem, threads):
    """The gradient of the sum of slopes * action_values with respect to every array of the network. The slopes of the
    atomic actions that are not feasible are zero."""
    horizon, (num_types, sessions) = len(problem.overtime_costs), problem.treatments.shape
    end = slopes.shape[1] - 1
    parts = np.empty((threads, 1 + 2 * horizon + num_types + slopes.shape[1] + 2, len(network.bias)), np.float32)
    for thread in numba.prange(threads):
        parts[thread] = 0
        gradient = network_arrays(parts[thread], network.constants, problem)
        for n in range(thread, len(states), threads):
            slots, waiting = states[n, :horizon].astype(np.float32), states[n, horizon:].astype(np.float32)
            units = units_at(slots, waiting, network, problem)
            total, slope = np.zeros_like(units), np.empty_like(units)
            for action in np.flatnonzero(slopes[n]):
                (day, i), output, after = divmod(action, num_types), int(action == end), units.copy()
                if action != end:
                    add_booking(after, slots, day, i, network, problem)
                for m in range(len(units)):
                    slope[m] = slopes[n, action] * network.outputs[output, m] * (after[m] > 0)
                    after[m] = max(after[m], 0)
                add(gradient.outputs[output], slopes[n, action], after)
                add(total, np.float32(1), slope)
                add(gradient.actions[action], np.float32(1), slope)
                for j in range(sessions if action != end else 0):
                    added = problem.treatments[i, j]
                    overtime = min(slots[day + j] + added - problem.regular_capacity, added)
                    if overtime > 0:
                        add(gradient.overtime[day + j], overtime, slope)
            add(gradient.bias, np.float32(1), total)
            for d in range(horizon):
                add(gradient.slots[d], slots[d], total)
                add(gradient.overtime[d], max(slots[d] - problem.regular_capacity, np.float32(0)), total)
            for i in range(num_types):
                add(gradient.waiting[i], waiting[i], total)
    rows = np.empty(parts.shape[1:], np.float32)
    for row in numba.prange(len(rows)):
        rows[row] = parts[:, row].sum(axis=0)
    constants = np.array([slopes[:, :end].sum(), slopes[:, end].sum()], np.float32)
    return network_arrays(rows, constants, problem)


add = numba.njit(add, fastmath=True, error_model='numpy', cache=True)
value_after = numba.njit(value_after, fastmath=True, error_model='numpy', cache=True)
units_at = numba.njit(units_at, error_model='numpy', cache=True)
add_booking = numba.njit(add_booking, error_model='numpy', cache=True)
most_slots = numba.njit(most_slots, fastmath=True, error_model='numpy', cache=True)
greedy_action = numba.njit(greedy_action, error_model='numpy', cache=True)
finish_period = numba.njit(finish_period, error_model='numpy', cache=True)
start_period = numba.njit(start_period, error_model='numpy', cache=True)
simulated_paths = numba.njit(simulated_paths, parallel=True, error_model='numpy', cache=True)
states_after = numba.njit(states_after, parallel=True, error_model='numpy', cache=True)
simulated_branches = numba.njit(simulated_branches, parallel=True, error_model='numpy', cache=True)
finished_periods = numba.njit(finished_periods, parallel=True, error_model='numpy', cache=True)
next_value = numba.njit(next_value, error_model='numpy', cache=True)
next_units = numba.njit(next_units, parallel=True, fastmath=True, error_model='numpy', cache=True)
costs_to_go = numba.njit(costs_to_go, parallel=True, error_model='numpy', cache=True)
mean_units = numba.njit(mean_units, fastmath=True, error_model='numpy', cache=True)
upper_costs_to_go = numba.njit(upper_costs_to_go, parallel=True, error_model='numpy', cache=True)
action_values = numba.njit(action_values, parallel=True, error_model='numpy', cache=True)
network_arrays = numba.njit(network_arrays, cache=True)
action_value_gradients = numba.njit(action_value_gradients, parallel=True, fastmath=True, error_model='numpy',
                                    cache=True)
