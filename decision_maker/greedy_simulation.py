"""The atomic MDP under the policy of Algorithm 1, compiled with numba. A state is a row: the slots booked by day, where
those above the regular capacity are overtime, and the waiting patients by type. The atomic action
day * number of types + i books a patient of type i from this day on, and the largest one ends the period. The policy
books one patient after the other, each time with the lowest atomic cost plus V_theta after it, until nobody can be
booked. It ends the period after the booking for which its cost plus the mean of V_theta after it is the lowest, and
then changes the days of one or of two patients at a time, as long as this lowers the sum. A decision is an array:
decision[n, i] patients of type i are booked on day n and, in its last row, wait."""
from collections import namedtuple

import numba
import numpy as np

# A change of a decision has to lower the cost by more than the rounding errors of single precision.
_TOLERANCE = 0.01

# V_theta up to a constant: the positive parts of bias + inputs(state) @ weights, the inputs of its units, @ output.
# actions: the change of these inputs by every booking without overtime.
Network = namedtuple('Network', 'bias weights actions output')
# The mean of V_theta after the arrivals, without its constant, at the state at the end of a period. bias, weights and
# actions are those of a Network for this state. A unit with the input h adds levels[k, j] + (x - j) * rises[k, j] to
# the mean, where x = (h - lowest[k]) * rates[k], and j is its integer part, but at least 0 and at most the last one.
NextValue = namedtuple('NextValue', 'bias weights actions lowest rates levels rises')
# treatments[i, j]: the slots of a treatment of type i on its day j. patient_slots[n, i] and patient_costs[n, i]: the
# slots by day and the cost of a patient of type i booked on day n and, for the last n, of one who waits.
Problem = namedtuple('Problem', 'treatments waiting_costs overtime_costs postponing_costs regular_capacity capacity '
                                'discount_factor patient_slots patient_costs')


def problem_arrays(env, discount_factor):
    treatments, window = np.array(env.treatment_pattern.T), env.booking_window_size
    patient_slots = np.zeros((window + 1, env.num_types, env.planning_horizon))
    for n in range(window):
        patient_slots[n, :, n:n + treatments.shape[1]] = treatments
    arrays = (treatments, env.waiting_cost_coeffs, env.overtime_cost_coeffs, env.postponing_cost_coeffs, patient_slots,
              np.vstack([env.waiting_cost_coeffs, env.postponing_cost_coeffs]))
    *arrays, patient_slots, patient_costs = (np.ascontiguousarray(part, np.float32) for part in arrays)
    return Problem(*arrays, np.float32(env.regular_capacity), np.float32(env.regular_capacity + env.overtime_capacity),
                   float(discount_factor), patient_slots, patient_costs)


def weights_after(weights, horizon):
    """The weights of a network for the state at the end of a period, whose day n is day n - 1 of the next period."""
    shifted = weights.copy()
    for first in (0, horizon):
        shifted[first] = 0
        shifted[first + 1:first + horizon] = weights[first:first + horizon - 1]
    return shifted


def next_value(network, arrival_vectors, problem, cells=64):
    """The NextValue of a value network. Every unit's mean is a convex function of its input before the arrivals and is
    tabulated in cells between the inputs below which it is 0 and above which it is linear."""
    window, horizon = len(problem.waiting_costs), len(problem.overtime_costs)
    weights = weights_after(network.weights, horizon)
    actions = problem.patient_slots.reshape(-1, horizon) @ weights[:horizon]
    actions[:window * len(problem.treatments)] -= np.tile(weights[2 * horizon:], (window, 1))
    changes = arrival_vectors @ weights[2 * horizon:]
    low, high = -changes.max(axis=0), -changes.min(axis=0)
    width = np.maximum((high - low) / cells, 1e-6 * (1 + np.abs(low)))
    means = np.array([np.maximum(low + j * width + changes, 0).mean(axis=0) for j in range(cells + 1)])
    levels, rises = np.vstack([means[:1], means]), np.vstack([0 * width, np.diff(means, axis=0), width])
    scale = problem.discount_factor * network.output
    return NextValue(*(np.ascontiguousarray(part, np.float32) for part in (
        network.bias, weights, actions, low - width, 1 / width, (scale * levels).T, (scale * rises).T)))


def add(units, factor, change):
    for k in range(len(units)):
        units[k] += factor * change[k]


def dot(x, y):
    total = np.float32(0)
    for k in range(len(x)):
        total += x[k] * y[k]
    return total


def inputs(state, problem):
    """The slots and the overtime slots by day and the waiting patients by type."""
    horizon = len(problem.overtime_costs)
    factors = np.empty(horizon + len(state), np.float32)
    for d in range(horizon):
        factors[d] = state[d]
        factors[horizon + d] = max(factors[d] - problem.regular_capacity, np.float32(0))
    factors[2 * horizon:] = state[horizon:]
    return factors


def add_inputs(units, factors, weights):
    for e in range(len(factors)):
        if factors[e] != 0:
            for k in range(len(units)):
                units[k] += factors[e] * weights[e, k]


def units_at(state, network, problem):
    """The inputs of the hidden units at a state."""
    units = network.bias.copy()
    add_inputs(units, inputs(state, problem), network.weights)
    return units


def value_after(units, change, output):
    """The output without its constant when the inputs of the units are units + change."""
    value = np.float32(0)
    for k in range(len(units)):
        value += output[k] * max(units[k] + change[k], np.float32(0))
    return value


def mean_after(units, value):
    """The NextValue when the inputs of the units are units."""
    mean, last = np.float32(0), value.levels.shape[1] - 1
    for k in range(len(units)):
        x = (units[k] - value.lowest[k]) * value.rates[k]
        j = min(max(int(x), 0), last)
        mean += value.levels[k, j] + (x - np.float32(j)) * value.rises[k, j]
    return mean


def mean_slopes(units, value):
    """The derivative of mean_after in the input of every unit."""
    slopes, last = np.empty_like(units), value.levels.shape[1] - 1
    for k in range(len(units)):
        j = min(max(int((units[k] - value.lowest[k]) * value.rates[k]), 0), last)
        slopes[k] = value.rises[k, j] * value.rates[k]
    return slopes


def add_booking(units, slots, day, i, network, problem):
    """Adds the booking (day, i) at a state with the given slots to the units and returns its atomic cost."""
    cost, horizon = problem.waiting_costs[day, i], len(problem.overtime_costs)
    add(units, np.float32(1), network.actions[day * len(problem.treatments) + i])
    for j in range(problem.treatments.shape[1]):
        added = problem.treatments[i, j]
        overtime = min(slots[day + j] + added - problem.regular_capacity, added)
        if overtime > 0:
            add(units, overtime, network.weights[horizon + day + j])
            cost += overtime * problem.overtime_costs[day + j]
    return cost


def most_slots(slots, day, i, treatments):
    """The largest number of slots after the booking (day, i) on the days of its treatment."""
    most, booked, added = np.float32(0), slots[day:], treatments[i]
    for j in range(len(added)):
        if added[j] > 0:
            most = max(most, booked[j] + added[j])
    return most


def booking_values(state, units, network, problem):
    """The atomic cost of every booking plus V_theta after it, infinity where a booking is infeasible."""
    window, num_types = problem.waiting_costs.shape
    slots, change = state[:len(problem.overtime_costs)], np.empty_like(units)
    values = np.full(window * num_types, np.inf, np.float32)
    for i in np.flatnonzero(state[len(slots):]):
        for day in range(window):
            most, action = most_slots(slots, day, i, problem.treatments), day * num_types + i
            if most <= problem.regular_capacity:
                values[action] = value_after(units, network.actions[action], network.output)
                values[action] += problem.waiting_costs[day, i]
            elif most <= problem.capacity:
                change[:] = 0
                values[action] = add_booking(change, slots, day, i, network, problem)
                values[action] += value_after(units, change, network.output)
    return values


def take(state, action, problem):
    """Takes an atomic action and returns its cost. The end of the period leaves the state as it is."""
    horizon = len(problem.overtime_costs)
    if action == problem.waiting_costs.size:
        return dot(state[horizon:], problem.postponing_costs)
    day, i = divmod(action, len(problem.treatments))
    added = problem.patient_slots[day, i]
    cost = problem.waiting_costs[day, i] + overtime_cost(state[:horizon], added, problem.overtime_costs, problem)
    state[:horizon] += added
    state[horizon + i] -= 1
    return cost


def greedy_bookings(state, network, problem):
    """Books one patient after the other, always with the lowest of the booking_values, until nobody can be booked."""
    bookings, units = [], units_at(state, network, problem)
    while True:
        values = booking_values(state, units, network, problem)
        action = values.argmin()
        if values[action] == np.inf:
            break
        day, i = divmod(action, len(problem.treatments))
        add_booking(units, state, day, i, network, problem)
        take(state, action, problem)
        bookings.append(action)
    return np.array(bookings)


def greedy_decision(state, network, value, problem):
    """The greedy bookings up to the one after which the cost of the period plus the mean of V_theta after it is the
    lowest. The state becomes the one after them."""
    bookings, end = greedy_bookings(state.copy(), network, problem), problem.waiting_costs.size
    after, units, cost = state.copy(), units_at(state, value, problem), 0.0
    decision = np.zeros_like(problem.patient_costs)
    lowest, number = take(after, end, problem) + mean_after(units, value), 0
    for k in range(len(bookings)):
        day, i = divmod(bookings[k], len(problem.treatments))
        cost += add_booking(units, after, day, i, value, problem)
        take(after, bookings[k], problem)
        total = cost + take(after, end, problem) + mean_after(units, value)
        if total < lowest:
            lowest, number = total, k + 1
    for action in bookings[:number]:
        take(state, action, problem)
        decision.ravel()[action] += 1
    decision[-1] = state[len(problem.overtime_costs):]
    return decision


def overtime_cost(slots, added, prices, problem):
    """How much more the overtime costs at these prices by day with the added slots."""
    cost = np.float32(0)
    for d in range(len(slots)):
        cost += prices[d] * (max(slots[d] + added[d] - problem.regular_capacity, np.float32(0))
                             - max(slots[d] - problem.regular_capacity, np.float32(0)))
    return cost


def period_cost(before, slots, decision, problem):
    """The cost of a decision that raises the booked slots from before to slots."""
    return (float(overtime_cost(before, slots - before, problem.overtime_costs, problem))
            + float(np.sum(decision * problem.patient_costs)))


def combine(added, first, factor, second, slots, prices, near, problem):
    """added becomes the slots by day first + factor * second. Returns how much more the overtime costs at these prices
    with them, the sum of their absolute values times near, and whether no day exceeds its capacity."""
    cost, total, most = np.float32(0), np.float32(0), np.float32(0)
    for d in range(len(slots)):
        added[d] = first[d] + factor * second[d]
        cost += prices[d] * (max(slots[d] + added[d] - problem.regular_capacity, np.float32(0))
                             - max(slots[d] - problem.regular_capacity, np.float32(0)))
        total += near[d] * abs(added[d])
        most = max(most, slots[d] + added[d])
    return cost, total, most <= problem.capacity


def single_changes(slots, units, decision, value, problem):
    """The changes of a decision that give one patient another day, the one with the lowest reduced cost first, after a
    change of nothing. Returns the atomic actions that every change takes back and takes (waiting comes after the last
    one of them), the slots that it adds by day, its reduced cost without and with the overtime, a bound on how much
    less it can cost together with another change than the two alone, whether it is feasible alone, and the prices of
    the overtime slots. The prices are the derivatives of the cost of the period plus the mean of V_theta."""
    (choices, num_types), horizon, slopes = decision.shape, len(slots), mean_slopes(units, value)
    regular_prices, prices = np.empty_like(slots), np.empty_like(slots)
    near, largest = np.zeros_like(slots), 2 * problem.treatments.max()
    for d in range(horizon):
        regular_prices[d] = dot(value.weights[d], slopes)
        prices[d] = problem.overtime_costs[d] + dot(value.weights[horizon + d], slopes)
        if abs(slots[d] - problem.regular_capacity) < largest:
            near[d] = abs(prices[d])
    size, c = 1 + (choices - 1) * np.count_nonzero(decision), 1
    old, new, added = np.zeros(size, np.int64), np.zeros(size, np.int64), np.zeros((size, horizon), np.float32)
    booking, reduced, saving = np.zeros(size, np.float32), np.zeros(size, np.float32), np.zeros(size, np.float32)
    feasible, costs = np.ones(size, np.bool_), np.empty(choices, np.float32)
    for i in range(num_types):
        days = np.flatnonzero(decision[:, i])
        if len(days) > 0:
            for n in range(choices):
                costs[n] = problem.patient_costs[n, i] + dot(problem.patient_slots[n, i], regular_prices)
            costs[:-1] -= dot(value.weights[2 * horizon + i], slopes)
            for before in days:
                for day in range(choices - 1):
                    if day != before:
                        old[c], new[c] = before * num_types + i, day * num_types + i
                        booking[c] = costs[day] - costs[before]
                        cost, saving[c], feasible[c] = combine(
                            added[c], problem.patient_slots[day, i], np.float32(-1), problem.patient_slots[before, i],
                            slots, prices, near, problem)
                        reduced[c] = booking[c] + cost
                        c += 1
    order = np.append(0, 1 + np.argsort(reduced[1:c]))
    return (old[order], new[order], added[order], booking[order], reduced[order], saving[order], feasible[order],
            prices)


def double_changes(changes, slots, decision, problem):
    """The two single changes of every pair of them with a negative reduced cost that is lower than those of the two
    alone, or of which one is not feasible alone, the lowest one first."""
    old, _, added, booking, reduced, saving, feasible, prices = changes
    patients, both, found = decision.ravel(), np.empty_like(slots), [(np.float32(0), 0, 0)]
    for first in range(1, len(reduced)):
        for second in range(first, len(reduced)):
            alone = reduced[first] + reduced[second]
            if alone >= saving[first]:
                break
            if alone < saving[second] and (old[first] != old[second] or patients[old[first]] > 1):
                cost, _, fit = combine(both, added[first], np.float32(1), added[second], slots, prices, prices, problem)
                cost += booking[first] + booking[second]
                if fit and cost < 0 and (cost < alone - _TOLERANCE or not (feasible[first] and feasible[second])):
                    found.append((cost, first, second))
    found.sort()
    return [(first, second) for _, first, second in found if first > 0]


def carry_out_first(pairs, changes, slots, units, decision, value, problem):
    """Carries out the first one of the pairs of single changes that lowers the cost of the period plus the mean of
    V_theta after it. Returns whether there is one."""
    old, new, added = changes[:3]
    patients, costs, mean = decision.ravel(), problem.patient_costs.ravel(), mean_after(units, value)
    for first, second in pairs:
        change, cost, both = np.zeros_like(units), np.float32(0), added[first] + added[second]
        for c in (first, second):
            if c > 0:
                add(change, np.float32(1), value.actions[new[c]])
                add(change, np.float32(-1), value.actions[old[c]])
                cost += costs[new[c]] - costs[old[c]]
        for d in range(len(slots)):
            overtime = (max(slots[d] + both[d] - problem.regular_capacity, np.float32(0))
                        - max(slots[d] - problem.regular_capacity, np.float32(0)))
            if overtime != 0:
                add(change, overtime, value.weights[len(slots) + d])
                cost += overtime * problem.overtime_costs[d]
        change += units
        if cost + mean_after(change, value) - mean <= -_TOLERANCE:
            slots += both
            units[:] = change
            for c in (first, second):
                patients[old[c]] -= 1
                patients[new[c]] += 1
            return True
    return False


def improve(slots, units, decision, value, problem):
    """Gives one or two patients at a time another day, as long as this lowers the cost of the period plus the mean of
    V_theta after it. Nobody goes back to the waiting patients. Two patients are changed only if no single change
    helps."""
    improved = True
    while improved:
        changes = single_changes(slots, units, decision, value, problem)
        reduced, feasible = changes[4], changes[6]
        singles = [(0, c) for c in range(1, len(reduced)) if reduced[c] < 0 and feasible[c]]
        improved = (carry_out_first(singles, changes, slots, units, decision, value, problem)
                    or carry_out_first(double_changes(changes, slots, decision, problem), changes, slots, units,
                                       decision, value, problem))


def finish_period(state, network, value, problem):
    """Follows the policy until the period ends. Returns the cost and the decision, and the state becomes the one after
    it."""
    horizon = len(problem.overtime_costs)
    before = state[:horizon].copy()
    decision = greedy_decision(state, network, value, problem)
    improve(state[:horizon], units_at(state, value, problem), decision, value, problem)
    state[horizon:] = decision[-1]
    return period_cost(before, state[:horizon], decision, problem), decision


def start_period(state, arrivals):
    """The state at the end of a period becomes the first state of the next one."""
    horizon = len(state) - len(arrivals)
    state[:horizon - 1] = state[1:horizon]
    state[horizon - 1] = 0
    state[horizon:] += arrivals


def simulated_paths(states, borders, arrivals, network, value, problem):
    """Follows the policy on the sample paths, in a random order that gives every thread about the same work: path r
    starts in states[r] and has the periods borders[r]:borders[r + 1], and arrivals[t] are the new patients after
    period t. Returns the first and the last state and the cost of every period."""
    shape = len(arrivals), states.shape[1]
    first_states, last_states = np.empty(shape, np.int16), np.empty(shape, np.int16)
    costs, order = np.empty(len(arrivals)), np.random.permutation(len(states))
    for q in numba.prange(len(states)):
        r = order[q]
        state = states[r].astype(np.float32)
        for t in range(borders[r], borders[r + 1]):
            first_states[t] = state
            costs[t] = finish_period(state, network, value, problem)[0]
            last_states[t] = state
            start_period(state, arrivals[t])
    return first_states, last_states, costs


def simulated_periods(states, network, value, problem):
    """Follows the policy for one period from every state. Returns the last states and the costs."""
    last_states, costs = np.empty_like(states), np.empty(len(states))
    for n in numba.prange(len(states)):
        state = states[n].astype(np.float32)
        costs[n] = finish_period(state, network, value, problem)[0]
        last_states[n] = state
    return last_states, costs


def other_action(state, network, value, problem):
    """An atomic action that does not belong to the decision of the policy at a state: the end of the period or a
    booking. They are ranked, the end of the period first and the feasible bookings by their booking_values, and the
    one of rank r is drawn with probability proportional to 1 / r."""
    end = problem.waiting_costs.size
    values = booking_values(state, units_at(state, network, problem), network, problem)
    ranked = np.append(end, np.argsort(values)[:np.count_nonzero(values < np.inf)])
    own = finish_period(state.copy(), network, value, problem)[1].ravel()[:end + 1] > 0
    own[end] = not np.any(own[:end])
    others = ranked[~own[ranked]]
    return others[(np.arange(1, 1 + len(others)) * np.random.exponential(1, len(others))).argmin()]


def new_pairs(periods, seeds, paths, other_ends, arrivals, network, value, problem):
    """From the first state of every period periods[n] of the paths of the policy, the pair of states to which another
    action and the policy lead, and a pair of states in which the next period begins with two different arrivals. If
    another policy ends the period in another state other_ends[periods[n]], its decision is the other action with
    probability 1/2. Otherwise, it is an other_action, after which the period goes on. Returns the pairs, and the
    period in which the first one of every n begins."""
    states, last_states = paths[:2]
    pairs, begins = np.empty((len(periods), 2, 2, states.shape[1]), np.int16), periods.copy()
    for n in numba.prange(len(periods)):
        np.random.seed(seeds[n])
        t = periods[n]
        for k in range(2):
            state = last_states[t].astype(np.float32)
            start_period(state, arrivals[np.random.randint(len(arrivals))])
            pairs[n, 1, k] = state
        if np.random.random() < 0.5 and np.any(other_ends[t] != last_states[t]):
            state = other_ends[t].astype(np.float32)
            begins[n] += 1
        else:
            state = states[t].astype(np.float32)
            action = other_action(state, network, value, problem)
            take(state, action, problem)
            begins[n] += action == problem.waiting_costs.size
        if begins[n] > t:
            start_period(state, arrivals[t])
        pairs[n, 0, 0], pairs[n, 0, 1] = state, states[begins[n]]
    return pairs, begins


def simulated_branches(pairs, periods, ends, paths, arrivals, network, value, problem):
    """Follows the policy from both states of pairs[n], with the arrivals of the paths from period periods[n] on, until
    the two branches meet or before period ends[n]. A state on the paths, which are those of this policy, needs no new
    decision. Returns the pairs of states on the way, the pairs in which their periods end, and how much more the
    period of the first state costs."""
    states, last_states, path_costs = paths
    rows = np.append(0, np.cumsum(ends - periods))
    shape = rows[-1], 2, states.shape[1]
    first_states, final_states = np.empty(shape, np.int16), np.empty(shape, np.int16)
    costs, used, order = np.empty(shape[0]), np.zeros(shape[0], np.bool_), np.random.permutation(len(periods))
    for q in numba.prange(len(periods)):
        n = order[q]
        branches, period_costs, row = pairs[n].astype(np.float32), np.empty(2), rows[n]
        for t in range(periods[n], ends[n]):
            if not np.any(branches[0] != branches[1]):
                break
            first_states[row] = branches
            for k in range(2):
                if np.any(branches[k] != states[t]):
                    period_costs[k] = finish_period(branches[k], network, value, problem)[0]
                else:
                    branches[k] = last_states[t]
                    period_costs[k] = path_costs[t]
            final_states[row] = branches
            used[row], costs[row] = True, period_costs[0] - period_costs[1]
            for k in range(2):
                start_period(branches[k], arrivals[t])
            row += 1
    return first_states[used], final_states[used], costs[used]


def one_period_errors(first_states, last_states, costs, network, value, problem):
    """The cost of a period plus the mean of V_theta after it minus V_theta at its first state, up to the constants of
    V_theta, which cancel between two paths."""
    errors = costs.copy()
    for n in numba.prange(len(errors)):
        units = units_at(first_states[n], network, problem)
        errors[n] -= value_after(units, np.zeros_like(units), network.output)
        units = units_at(last_states[n], value, problem)
        errors[n] += mean_after(units, value)
    return errors


def best_decision(state, network, value, problem):
    """The decision with the lowest cost of the period plus mean of V_theta after it among that of the policy and those
    in which the policy goes on after any feasible booking. Returns it after its cost."""
    after = state.copy()
    cost, decision = finish_period(after, network, value, problem)
    lowest, best = cost + mean_after(units_at(after, value, problem), value), (cost, decision)
    for action in np.flatnonzero(booking_values(state, units_at(state, network, problem), network, problem) < np.inf):
        after = state.copy()
        cost = take(after, action, problem)
        rest, decision = finish_period(after, network, value, problem)
        total = cost + rest + mean_after(units_at(after, value, problem), value)
        if total < lowest:
            decision.ravel()[action] += 1
            lowest, best = total, (cost + rest, decision)
    return best


def compiled_network(rows, mean, scale, unit_cost, horizon):
    """The Network of the coefficients of V_theta with standardized inputs, without actions. rows: the bias of the
    hidden units, their weights for every input and their weights in the output. The inputs of a Network are not
    standardized, and its slots of a day include the overtime slots."""
    weights = rows[1:-1] / scale.reshape(-1, 1)
    bias = rows[0] - mean @ weights
    weights[horizon:2 * horizon] -= weights[:horizon]
    return Network(bias, weights, weights[:0], unit_cost * rows[-1])


def network_inputs(pairs, batch, later, mean, scale, problem):
    """A one for the bias and the standardized (u, v, w), for the two states of every pair pairs[batch[n]], one after
    the other, or for those `later` periods after them without arrivals."""
    horizon = len(problem.overtime_costs)
    x = np.zeros((2 * len(batch), 1 + len(mean)), np.float32)
    for r in range(len(x)):
        state = pairs[batch[r // 2], r % 2]
        for d in range(horizon - later):
            overtime = max(state[later + d] - problem.regular_capacity, np.float32(0))
            x[r, 1 + d], x[r, 1 + horizon + d] = state[later + d] - overtime, overtime
        for i in range(horizon, len(state)):
            x[r, 1 + horizon + i] = state[i]
        for e in range(len(mean)):
            x[r, 1 + e] = (x[r, 1 + e] - mean[e]) / scale[e]
        x[r, 0] = 1
    return x


def difference_gradient(gradient, pairs, last_pairs, costs, batch, arrival_vectors, coefficients, mean, scale,
                        unit_cost, problem):
    """gradient becomes that of the sum of the losses of line 5 over the pairs pairs[batch[n]] in the coefficients: the
    absolute differences between the one-period errors of V_theta in the two states. The periods end in last_pairs,
    their costs differ by costs, and the arrival vectors replace the expectation, which is held fixed."""
    hidden, output, num_types = coefficients[:-1], unit_cost * coefficients[-1], arrival_vectors.shape[1]
    x = network_inputs(pairs, batch, 0, mean, scale, problem)
    units = np.maximum(x @ hidden, np.float32(0))
    values, slopes = units @ output, np.empty(len(x), np.float32)
    errors = values[::2] - values[1::2] - costs[batch]
    changes = (arrival_vectors / scale[-num_types:]) @ hidden[-num_types:]
    later_units = network_inputs(last_pairs, batch, 1, mean, scale, problem) @ hidden
    for n in range(len(batch)):
        for j in range(len(changes)):
            errors[n] -= problem.discount_factor / len(changes) * (
                value_after(later_units[2 * n], changes[j], output)
                - value_after(later_units[2 * n + 1], changes[j], output))
    slopes[::2], slopes[1::2] = np.sign(errors), -np.sign(errors)
    gradient[-1] = unit_cost * (slopes @ units)
    for r in range(len(x)):
        for k in range(len(output)):
            units[r, k] = slopes[r] * output[k] if units[r, k] > 0 else np.float32(0)
    np.dot(x.T, units, gradient[:-1])


def gradient_step(coefficients, means, parts, step, learning_rate, batch, pairs, last_pairs, costs, arrival_vectors,
                  mean, scale, unit_cost, problem):
    """Step number step of Adam (Kingma and Ba 2015), in place, for the mean of the losses of difference_gradient over
    the batch. means are the running means of the gradient and of its square, and parts[thread] is the part of the
    gradient that a thread computes."""
    threads = len(parts)
    for thread in numba.prange(threads):
        difference_gradient(parts[thread], pairs, last_pairs, costs, batch[thread::threads], arrival_vectors,
                            coefficients, mean, scale, unit_cost, problem)
    rate, correction = np.float32(learning_rate / (1 - 0.9 ** step)), np.float32(1 / np.sqrt(1 - 0.999 ** step))
    for row in numba.prange(len(coefficients)):
        gradient = np.zeros_like(coefficients[row])
        for thread in range(threads):
            add(gradient, np.float32(1 / len(batch)), parts[thread, row])
        first, second, values = means[0, row], means[1, row], coefficients[row]
        for k in range(len(gradient)):
            first[k] += np.float32(0.1) * (gradient[k] - first[k])
            second[k] += np.float32(0.001) * (gradient[k] * gradient[k] - second[k])
            values[k] -= rate * first[k] / (np.sqrt(second[k]) * correction + np.float32(1e-8))


weights_after = numba.njit(weights_after, error_model='numpy', cache=True)
add = numba.njit(add, fastmath=True, error_model='numpy', cache=True)
dot = numba.njit(dot, fastmath=True, error_model='numpy', cache=True)
inputs = numba.njit(inputs, error_model='numpy', cache=True)
add_inputs = numba.njit(add_inputs, fastmath=True, error_model='numpy', cache=True)
units_at = numba.njit(units_at, error_model='numpy', cache=True)
value_after = numba.njit(value_after, fastmath=True, error_model='numpy', cache=True)
mean_after = numba.njit(mean_after, fastmath=True, error_model='numpy', cache=True)
mean_slopes = numba.njit(mean_slopes, fastmath=True, error_model='numpy', cache=True)
add_booking = numba.njit(add_booking, error_model='numpy', cache=True)
most_slots = numba.njit(most_slots, fastmath=True, error_model='numpy', cache=True)
booking_values = numba.njit(booking_values, error_model='numpy', cache=True)
overtime_cost = numba.njit(overtime_cost, fastmath=True, error_model='numpy', cache=True)
take = numba.njit(take, error_model='numpy', cache=True)
greedy_bookings = numba.njit(greedy_bookings, error_model='numpy', cache=True)
greedy_decision = numba.njit(greedy_decision, error_model='numpy', cache=True)
period_cost = numba.njit(period_cost, error_model='numpy', cache=True)
combine = numba.njit(combine, fastmath=True, error_model='numpy', cache=True)
single_changes = numba.njit(single_changes, error_model='numpy', cache=True)
double_changes = numba.njit(double_changes, error_model='numpy', cache=True)
carry_out_first = numba.njit(carry_out_first, error_model='numpy', cache=True)
improve = numba.njit(improve, error_model='numpy', cache=True)
finish_period = numba.njit(finish_period, error_model='numpy', cache=True)
start_period = numba.njit(start_period, error_model='numpy', cache=True)
other_action = numba.njit(other_action, error_model='numpy', cache=True)
simulated_paths = numba.njit(simulated_paths, parallel=True, error_model='numpy', cache=True)
simulated_periods = numba.njit(simulated_periods, parallel=True, error_model='numpy', cache=True)
new_pairs = numba.njit(new_pairs, parallel=True, error_model='numpy', cache=True)
simulated_branches = numba.njit(simulated_branches, parallel=True, error_model='numpy', cache=True)
one_period_errors = numba.njit(one_period_errors, parallel=True, error_model='numpy', cache=True)
best_decision = numba.njit(best_decision, error_model='numpy', cache=True)
compiled_network = numba.njit(compiled_network, parallel=True, error_model='numpy', cache=True)
network_inputs = numba.njit(network_inputs, fastmath=True, error_model='numpy', cache=True)
difference_gradient = numba.njit(difference_gradient, fastmath=True, error_model='numpy', cache=True)
gradient_step = numba.njit(gradient_step, parallel=True, fastmath=True, error_model='numpy', cache=True)
