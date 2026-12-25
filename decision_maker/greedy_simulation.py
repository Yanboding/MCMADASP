"""The atomic MDP under the policy of Algorithm 1, compiled with numba. A state is a row: the slots booked by day, where
those above the regular capacity are overtime, and the waiting patients by type. The atomic action
day * number of types + i books a patient of type i from this day on, the largest one ends the period, and POLICY
stands for the one of the policy. The policy takes the greedy atomic actions of equation (1) until the period ends.
With a V_theta, it then changes the days of one or of two patients at a time, as long as this lowers the cost of the
period plus the mean of V_theta after it. A decision is an array: decision[n, i] patients of type i are booked on day n
and, in its last row, wait."""
from collections import namedtuple

import numba
import numpy as np

POLICY = -1
# A change of a decision has to lower the cost by more than the rounding errors of single precision.
_TOLERANCE = 0.01

# One hidden layer of ReLU units. Their inputs are bias + inputs(state) @ weights, and output k is their positive parts
# @ outputs[k] + constants[k]. actions: the change of the units' inputs by every atomic action without overtime.
Network = namedtuple('Network', 'bias weights actions outputs constants')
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
    scale = problem.discount_factor * network.outputs[0]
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
    slots = state[:horizon].astype(np.float32)
    return np.concatenate((slots, np.maximum(slots - problem.regular_capacity, np.float32(0)),
                           state[horizon:].astype(np.float32)))


def add_inputs(units, factors, weights):
    for e in np.flatnonzero(factors):
        add(units, factors[e], weights[e])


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
    end_value += dot(waiting, problem.postponing_costs)
    return action if lowest + network.constants[0] <= end_value else end


def greedy_decision(state, action, network, problem, most=np.inf):
    """Takes the atomic action and then the greedy ones until the period ends or `most` bookings are made. Returns the
    decision, and the state becomes the one after it."""
    horizon, sessions = len(problem.overtime_costs), problem.treatments.shape[1]
    slots, waiting, units = state[:horizon], state[horizon:], units_at(state, network, problem)
    decision, bookings = np.zeros(problem.patient_costs.shape, np.float32), 0
    while bookings < most:
        if action == POLICY:
            action = greedy_action(slots, waiting, units, network, problem)
        if action == problem.waiting_costs.size:
            break
        day, i = divmod(action, len(waiting))
        add_booking(units, slots, day, i, network, problem)
        slots[day:day + sessions] += problem.treatments[i]
        waiting[i] -= 1
        decision[day, i] += 1
        bookings += 1
        action = POLICY
    decision[-1] = waiting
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


def carry_out(slots, units, added, change, cost, value, problem):
    """Adds the slots and the change of the units, which contains no overtime yet, if they are feasible and lower the
    cost of the period plus the mean of V_theta after it. cost: the change of the cost without overtime."""
    horizon, new_units = len(slots), units + change
    for d in np.flatnonzero(added):
        if slots[d] + added[d] > problem.capacity:
            return False
        overtime = (max(slots[d] + added[d] - problem.regular_capacity, np.float32(0))
                    - max(slots[d] - problem.regular_capacity, np.float32(0)))
        add(new_units, overtime, value.weights[horizon + d])
    cost += overtime_cost(slots, added, problem.overtime_costs, problem)
    if cost + mean_after(new_units, value) - mean_after(units, value) > -_TOLERANCE:
        return False
    slots += added
    units[:] = new_units
    return True


def single_changes(slots, units, decision, value, problem):
    """The changes of a decision that give one patient another day. The first one changes nothing. Returns the atomic
    actions that every change takes back and takes (waiting comes after the last one of them), the slots that it adds by
    day, its reduced cost without and with the overtime, a bound on how much less it can cost together with another
    change than the two alone, whether it is feasible alone, and the prices. These are the derivatives of the cost of
    the period plus the mean of V_theta."""
    (choices, num_types), horizon, slopes = decision.shape, len(slots), mean_slopes(units, value)
    prices = problem.overtime_costs.copy()
    for d in range(horizon):
        prices[d] += dot(value.weights[horizon + d], slopes)
    near = np.abs(prices) * (np.abs(slots - problem.regular_capacity) < 2 * problem.treatments.max())
    size, c = 1 + (choices - 1) * np.count_nonzero(decision), 1
    old, new, added = np.zeros(size, np.int64), np.zeros(size, np.int64), np.zeros((size, horizon), np.float32)
    booking, reduced, saving = np.zeros(size, np.float32), np.zeros(size, np.float32), np.zeros(size, np.float32)
    feasible = np.ones(size, np.bool_)
    for i in range(num_types):
        if np.any(decision[:, i]):
            costs = problem.patient_costs[:, i].copy()
            for n in range(choices):
                costs[n] += dot(value.actions[n * num_types + i], slopes)
            for before in np.flatnonzero(decision[:, i]):
                for day in range(choices - 1):
                    if day != before:
                        old[c], new[c] = before * num_types + i, day * num_types + i
                        added[c] = problem.patient_slots[day, i] - problem.patient_slots[before, i]
                        booking[c] = costs[day] - costs[before]
                        reduced[c] = booking[c] + overtime_cost(slots, added[c], prices, problem)
                        saving[c] = dot(near, np.abs(added[c]))
                        feasible[c] = np.all(slots + added[c] <= problem.capacity)
                        c += 1
    return old[:c], new[:c], added[:c], booking[:c], reduced[:c], saving[:c], feasible[:c], prices


def improve(slots, units, decision, value, problem):
    """Changes the days of one or of two patients at a time, as long as this lowers the cost of the period plus the mean
    of V_theta after it. Nobody goes back to the waiting patients. Two patients are changed only if no single change
    helps, and only if their reduced cost together is lower than those of the two changes alone or one of these is not
    feasible."""
    flat, costs, improved = decision.ravel(), problem.patient_costs.ravel(), True
    while improved:
        old, new, added, booking, reduced, saving, feasible, prices = single_changes(slots, units, decision, value,
                                                                                     problem)
        order, improved = 1 + np.argsort(reduced[1:]), False
        for pairs in range(2):
            found = [(reduced[c], 0, c) for c in order if pairs == 0 and reduced[c] < 0]
            for place in range(pairs * len(order)):
                first = order[place]
                for second in order[place:]:
                    alone = reduced[first] + reduced[second]
                    if alone >= saving[first]:
                        break
                    if alone < saving[second] and (old[first] != old[second] or flat[old[first]] > 1):
                        together = booking[first] + booking[second] + overtime_cost(
                            slots, added[first] + added[second], prices, problem)
                        both_feasible = feasible[first] and feasible[second]
                        if together < 0 and (together < alone - _TOLERANCE or not both_feasible):
                            found.append((together, first, second))
            found.sort()
            for _, first, second in found:
                change, cost = np.zeros_like(units), np.float32(0)
                for c in (first, second):
                    change += value.actions[new[c]] - value.actions[old[c]]
                    cost += costs[new[c]] - costs[old[c]]
                if carry_out(slots, units, added[first] + added[second], change, cost, value, problem):
                    for c in (first, second):
                        flat[old[c]] -= 1
                        flat[new[c]] += 1
                    improved = True
                    break
            if improved:
                break


def finish_period(state, action, network, value, problem):
    """Takes the atomic action and then those of the policy until the period ends. A given atomic action stays, like the
    bookings that the state contains. Returns the cost, the number of greedy bookings and the decision, and the state
    becomes the one after it."""
    horizon, end = len(problem.overtime_costs), problem.waiting_costs.size
    slots, before = state[:horizon], state[:horizon].copy()
    decision = greedy_decision(state, action, network, problem)
    bookings, given = int(decision[:-1].sum()), decision.ravel()[action:action + 1]
    if len(value.bias) > 0 and action != end:
        if action != POLICY:
            given -= 1
        improve(slots, units_at(state, value, problem), decision, value, problem)
        if action != POLICY:
            given += 1
        state[horizon:] = decision[-1]
    return period_cost(before, slots, decision, problem), bookings, decision


def start_period(state, arrivals):
    """The state at the end of a period becomes the first state of the next one."""
    horizon = len(state) - len(arrivals)
    state[:horizon - 1] = state[1:horizon]
    state[horizon - 1] = 0
    state[horizon:] += arrivals


def simulated_paths(states, borders, arrivals, network, value, problem):
    """Follows the policy on the sample paths, in a random order that gives every thread about the same work: path r
    starts in states[r] and has the periods borders[r]:borders[r + 1], and arrivals[t] are the new patients after
    period t. Returns the first and the last state, the number of greedy bookings and the cost of every period."""
    shape = len(arrivals), states.shape[1]
    first_states, last_states = np.empty(shape, np.int16), np.empty(shape, np.int16)
    bookings, costs = np.empty(len(arrivals), np.int64), np.empty(len(arrivals))
    order = np.random.permutation(len(states))
    for q in numba.prange(len(states)):
        r = order[q]
        state = states[r].astype(np.float32)
        for t in range(borders[r], borders[r + 1]):
            first_states[t] = state
            costs[t], bookings[t], _ = finish_period(state, POLICY, network, value, problem)
            last_states[t] = state
            start_period(state, arrivals[t])
    return first_states, last_states, bookings, costs


def simulated_periods(states, network, value, problem):
    """Follows the policy for one period from every state. Returns the last states and the costs."""
    last_states, costs = np.empty_like(states), np.empty(len(states))
    for n in numba.prange(len(states)):
        state = states[n].astype(np.float32)
        costs[n] = finish_period(state, POLICY, network, value, problem)[0]
        last_states[n] = state
    return last_states, costs


def states_after(states, steps, network, problem):
    """The states after steps[n] greedy atomic actions from every state states[n]."""
    result = states.astype(np.float32)
    for n in numba.prange(len(states)):
        greedy_decision(result[n], POLICY, network, problem, steps[n])
    return result.astype(np.int16)


def simulated_branches(states, actions, borders, arrivals, likelihood_ratios, network, value, problem):
    """From every state states[n], in the first period of its scenario borders[n]:borders[n + 1], follows the policy and
    follows it again after the atomic action actions[n], until the two branches meet or the scenario ends. arrivals[t]
    are the new patients after period t. Returns, for every later period, the number n (-1 after they have met), the two
    states in which the branches begin the period and the two in which they end it, how much more the period costs after
    actions[n], and how much more all periods from it on cost, and for every state how much more the whole branch
    costs."""
    shape = len(arrivals), 2, states.shape[1]
    first_states, last_states = np.empty(shape, np.int16), np.empty(shape, np.int16)
    number, differences, totals = np.full(len(arrivals), -1), np.zeros(len(arrivals)), np.zeros(len(arrivals))
    G, order = np.zeros(len(states)), np.random.permutation(len(states))
    for q in numba.prange(len(states)):
        n = order[q]
        branch, own = states[n].astype(np.float32), states[n].astype(np.float32)
        last, total = borders[n], 0.0
        G[n] = (finish_period(branch, actions[n], network, value, problem)[0]
                - finish_period(own, POLICY, network, value, problem)[0])
        for t in range(borders[n] + 1, borders[n + 1]):
            start_period(branch, arrivals[t - 1])
            start_period(own, arrivals[t - 1])
            if np.all(branch == own):
                break
            number[t], last = n, t
            first_states[t, 0], first_states[t, 1] = branch, own
            differences[t] = (finish_period(branch, POLICY, network, value, problem)[0]
                              - finish_period(own, POLICY, network, value, problem)[0])
            last_states[t, 0], last_states[t, 1] = branch, own
        for t in range(last, borders[n], -1):
            total += differences[t]
            totals[t] = total
            total *= likelihood_ratios[t] / likelihood_ratios[t - 1]
        G[n] += total
    return number, first_states, last_states, differences, totals, G


def one_period_errors(first_states, last_states, costs, network, value, problem):
    """The cost of a period plus the mean of V_theta after it minus V_theta at its first state, up to the constants of
    V_theta, which cancel between two paths."""
    errors = costs.copy()
    for n in numba.prange(len(errors)):
        units = units_at(first_states[n], network, problem)
        errors[n] -= value_after(units, np.zeros_like(units), network.outputs[0])
        units = units_at(last_states[n], value, problem)
        errors[n] += mean_after(units, value)
    return errors


def pair_units(state, other, network, problem):
    """The inputs of the units at two states that differ in a few entries only."""
    units, features = network.bias.copy(), inputs(other, problem)
    add_inputs(units, features, network.weights)
    other_units, difference = units.copy(), inputs(state, problem) - features
    add_inputs(units, difference, network.weights)
    return units, other_units, difference, features


def next_value_differences(last_states, others, arrival_vectors, network, problem):
    """The discounted mean of V_theta after the arrivals at every state last_states[n] at the end of a period minus that
    at others[n], where the arrival vectors replace the expectation."""
    horizon, differences = len(problem.overtime_costs), np.zeros(len(last_states), np.float32)
    after = Network(network.bias, weights_after(network.weights, horizon), network.actions, network.outputs,
                    network.constants)
    changes = arrival_vectors @ network.weights[2 * horizon:]
    for n in numba.prange(len(last_states)):
        if np.any(last_states[n] != others[n]):
            units, other_units, _, _ = pair_units(last_states[n], others[n], after, problem)
            for j in range(len(changes)):
                differences[n] += (value_after(units, changes[j], network.outputs[0])
                                   - value_after(other_units, changes[j], network.outputs[0]))
    return differences * np.float32(problem.discount_factor / len(changes))


def feasible_actions(slots, waiting, problem):
    """The feasible atomic actions at a state. The last one ends the period."""
    (window, num_types), actions = problem.waiting_costs.shape, []
    for day in range(window):
        for i in range(num_types):
            if waiting[i] > 0 and most_slots(slots, day, i, problem.treatments) <= problem.capacity:
                actions.append(day * num_types + i)
    actions.append(window * num_types)
    return np.array(actions)


def action_value(slots, waiting, units, action, network, problem):
    """Equation (1): the atomic cost plus the value after it for one feasible atomic action at a state."""
    change, output = np.zeros_like(units), int(action == problem.waiting_costs.size)
    if output == 1:
        cost = dot(waiting, problem.postponing_costs)
    else:
        cost = add_booking(change, slots, action // len(waiting), action % len(waiting), network, problem)
    return cost + network.constants[output] + value_after(units, change, network.outputs[output])


def compared_actions(states, number, seeds, network, problem):
    """The atomic action of the policy at every state and then `number` other feasible ones, drawn without replacement
    with probabilities proportional to 1 / k for the k-th one in the order of their values. Once all are drawn, -1."""
    horizon, compared = len(problem.overtime_costs), np.full((len(states), number + 1), -1, np.int16)
    for n in numba.prange(len(states)):
        np.random.seed(seeds[n])
        state = states[n].astype(np.float32)
        slots, waiting, units = state[:horizon], state[horizon:], units_at(state, network, problem)
        actions = feasible_actions(slots, waiting, problem)
        values = np.array([action_value(slots, waiting, units, action, network, problem) for action in actions])
        drawn = np.argsort(np.arange(len(actions)) * np.random.exponential(1, len(actions)))[:number + 1]
        compared[n, :len(drawn)] = actions[np.argsort(values)][drawn]
    return compared


def costs_to_go(states, actions, network, value, problem):
    """Equation (2) for the atomic actions[n] of every state states[n]: the cost until the period ends if the greedy
    atomic actions follow, plus the mean of V_theta after it. Infinity where the atomic action is -1."""
    horizon, values = len(problem.overtime_costs), np.full(actions.shape, np.inf, np.float32)
    for n in numba.prange(len(states)):
        for k in np.flatnonzero(actions[n] >= 0):
            state = states[n].astype(np.float32)
            before = state[:horizon].copy()
            decision = greedy_decision(state, actions[n, k], network, problem)
            values[n, k] = (period_cost(before, state[:horizon], decision, problem)
                            + mean_after(units_at(state, value, problem), value))
    return values


def best_decision(state, network, value, problem):
    """The decision with the lowest cost of the period plus mean of V_theta after it among that of the policy and those
    in which the policy goes on after any feasible atomic action. Without a V_theta, that of the policy. Returns it
    after its cost."""
    horizon, lowest = len(problem.overtime_costs), np.inf
    best = 0.0, np.zeros(problem.patient_costs.shape, np.float32)
    first = np.array([POLICY])
    if len(value.bias) > 0:
        first = np.append(first, feasible_actions(state[:horizon], state[horizon:], problem))
    for action in first:
        after = state.astype(np.float32)
        cost, _, decision = finish_period(after, action, network, value, problem)
        total = cost + mean_after(units_at(after, value, problem), value)
        if total < lowest:
            lowest, best = total, (cost, decision)
    return best


def compiled_network(rows, constants, mean, scale, unit_cost, action_inputs, horizon):
    """The Network of the coefficients of a network with standardized inputs. rows: the bias of the hidden units, their
    weights for every input and their weights in every output. The inputs of a Network are not standardized, and its
    slots of a day include the overtime slots."""
    weights = rows[1:1 + len(scale)] / scale.reshape(-1, 1)
    bias = rows[0] - mean @ weights
    weights[horizon:2 * horizon] -= weights[:horizon]
    return Network(bias, weights, action_inputs @ weights, unit_cost * rows[1 + len(scale):], unit_cost * constants)


def coefficient_gradients(rows, constants, mean, scale, unit_cost, horizon):
    """The gradients with respect to the coefficients from those with respect to their compiled_network."""
    weights = rows[1:1 + len(scale)]
    weights[:horizon] -= weights[horizon:2 * horizon]
    for e in range(len(scale)):
        weights[e] = (weights[e] - mean[e] * rows[0]) / scale[e]
    rows[1 + len(scale):] *= unit_cost
    return rows, unit_cost * constants


def adam_step(values, gradient, first, second, step, learning_rate):
    """Step number step of Adam (Kingma and Ba 2015), in place. first and second are its running means of the gradient
    and of the squared gradient."""
    first += np.float32(0.1) * (gradient - first)
    second += np.float32(0.001) * (gradient * gradient - second)
    rate, correction = np.float32(learning_rate / (1 - 0.9 ** step)), np.float32(1 / np.sqrt(1 - 0.999 ** step))
    values -= rate * first / (np.sqrt(second) * correction + np.float32(1e-8))


def add_gradient(gradient, slope, output, state, units, network, problem):
    """Adds slope times the gradient of an output at a state to the rows of gradient, which belong to the bias, the
    weights and the outputs of the network."""
    slopes, factors = slope * network.outputs[output] * (units > 0), inputs(state, problem)
    add(gradient[0], np.float32(1), slopes)
    for e in np.flatnonzero(factors):
        add(gradient[1 + e], factors[e], slopes)
    add(gradient[1 + len(factors) + output], slope, np.maximum(units, np.float32(0)))


def add_difference_gradient(gradient, slope, units, other_units, difference, factors, network):
    """Adds slope times the gradient of V_theta at a state minus V_theta at another one, with the results of pair_units.
    The two states differ in a few entries only, and most units are above 0 at both or at none."""
    slopes, rest = np.empty_like(units), np.empty_like(units)
    for k in range(len(units)):
        weight = slope * network.outputs[0, k]
        slopes[k] = weight * (units[k] > 0)
        rest[k] = slopes[k] - weight * (other_units[k] > 0)
        gradient[-1, k] += slope * (max(units[k], np.float32(0)) - max(other_units[k], np.float32(0)))
    switched = np.flatnonzero(rest)
    for k in switched:
        gradient[0, k] += rest[k]
    for e in np.flatnonzero(factors):
        row = gradient[1 + e]
        for k in switched:
            row[k] += factors[e] * rest[k]
    for e in np.flatnonzero(difference):
        add(gradient[1 + e], difference[e], slopes)


def summed(parts):
    """The sum of the gradients of all threads."""
    rows = np.empty(parts.shape[1:], np.float32)
    for row in numba.prange(len(rows)):
        rows[row] = parts[0, row]
        for thread in range(1, len(parts)):
            add(rows[row], np.float32(1), parts[thread, row])
    return rows


def difference_loss(states, others, targets, weights, network, problem, threads):
    """The mean absolute error of V_theta at every state states[n] minus V_theta at others[n] against targets[n], or the
    mean of the weighted squared errors if there are weights. Returns the same as selection_loss."""
    losses, parts = np.zeros(threads), np.empty((threads, 2 + len(network.weights), len(network.bias)), np.float32)
    none = np.zeros_like(network.bias)
    for thread in numba.prange(threads):
        parts[thread] = 0
        for n in range(thread, len(states), threads):
            units, other_units, difference, factors = pair_units(states[n], others[n], network, problem)
            error = (value_after(units, none, network.outputs[0]) - value_after(other_units, none, network.outputs[0])
                     - targets[n])
            loss, slope = (abs(error), np.sign(error)) if weights is None else (
                weights[n] * error ** 2, 2 * weights[n] * error)
            losses[thread] += loss
            add_difference_gradient(parts[thread], np.float32(slope / len(states)), units, other_units, difference,
                                    factors, network)
    return losses.sum() / len(states), summed(parts), np.zeros(1, np.float32)


def selection_loss(states, actions, G, network, problem, threads):
    """Equation (4) for the atomic actions[n] of every state states[n]: the mean of an upper bound on how much higher G
    of the atomic action with the lowest action_value is than the lowest G. The bound is convex in the action values
    (the SPO+ loss of Elmachtoub and Grigas 2022), and only its factor 2 makes them the mean of G if the errors of G are
    symmetric. Returns it and its gradient with respect to the bias, the weights and the outputs of the network, one
    after the other in the rows, and to its constants."""
    horizon, num_types, end = len(problem.overtime_costs), len(problem.treatments), problem.waiting_costs.size
    losses, constants = np.zeros(threads), np.zeros((threads, 2), np.float32)
    parts = np.empty((threads, 3 + len(network.weights), len(network.bias)), np.float32)
    for thread in numba.prange(threads):
        parts[thread] = 0
        for n in range(thread, len(states), threads):
            state = states[n].astype(np.float32)
            slots, waiting, units = state[:horizon], state[horizon:], units_at(state, network, problem)
            margins = np.full(actions.shape[1], np.inf, np.float32)
            for k in np.flatnonzero(actions[n] >= 0):
                margins[k] = 2 * action_value(slots, waiting, units, actions[n, k], network, problem) - G[n, k]
            best, lowest = G[n].argmin(), margins.argmin()
            losses[thread] += margins[best] - margins[lowest]
            if best != lowest:
                for k, slope in ((best, np.float32(2 / len(states))), (lowest, np.float32(-2 / len(states)))):
                    action, after = actions[n, k], state.copy()
                    if action != end:
                        day, i = divmod(action, num_types)
                        after[day:day + problem.treatments.shape[1]] += problem.treatments[i]
                        after[horizon + i] -= 1
                    output = int(action == end)
                    constants[thread, output] += slope
                    add_gradient(parts[thread], slope, output, after, units_at(after, network, problem), network,
                                 problem)
    return losses.sum() / len(states), summed(parts), constants.sum(axis=0)


weights_after = numba.njit(weights_after, error_model='numpy', cache=True)
add = numba.njit(add, fastmath=True, error_model='numpy', cache=True)
dot = numba.njit(dot, fastmath=True, error_model='numpy', cache=True)
inputs = numba.njit(inputs, error_model='numpy', cache=True)
add_inputs = numba.njit(add_inputs, error_model='numpy', cache=True)
units_at = numba.njit(units_at, error_model='numpy', cache=True)
value_after = numba.njit(value_after, fastmath=True, error_model='numpy', cache=True)
mean_after = numba.njit(mean_after, fastmath=True, error_model='numpy', cache=True)
mean_slopes = numba.njit(mean_slopes, fastmath=True, error_model='numpy', cache=True)
add_booking = numba.njit(add_booking, error_model='numpy', cache=True)
most_slots = numba.njit(most_slots, fastmath=True, error_model='numpy', cache=True)
greedy_action = numba.njit(greedy_action, error_model='numpy', cache=True)
greedy_decision = numba.njit(greedy_decision, error_model='numpy', cache=True)
overtime_cost = numba.njit(overtime_cost, fastmath=True, error_model='numpy', cache=True)
period_cost = numba.njit(period_cost, error_model='numpy', cache=True)
carry_out = numba.njit(carry_out, error_model='numpy', cache=True)
single_changes = numba.njit(single_changes, error_model='numpy', cache=True)
improve = numba.njit(improve, error_model='numpy', cache=True)
finish_period = numba.njit(finish_period, error_model='numpy', cache=True)
start_period = numba.njit(start_period, error_model='numpy', cache=True)
simulated_paths = numba.njit(simulated_paths, parallel=True, error_model='numpy', cache=True)
simulated_periods = numba.njit(simulated_periods, parallel=True, error_model='numpy', cache=True)
states_after = numba.njit(states_after, parallel=True, error_model='numpy', cache=True)
simulated_branches = numba.njit(simulated_branches, parallel=True, error_model='numpy', cache=True)
one_period_errors = numba.njit(one_period_errors, parallel=True, error_model='numpy', cache=True)
pair_units = numba.njit(pair_units, error_model='numpy', cache=True)
next_value_differences = numba.njit(next_value_differences, parallel=True, error_model='numpy', cache=True)
feasible_actions = numba.njit(feasible_actions, error_model='numpy', cache=True)
action_value = numba.njit(action_value, error_model='numpy', cache=True)
compared_actions = numba.njit(compared_actions, parallel=True, error_model='numpy', cache=True)
costs_to_go = numba.njit(costs_to_go, parallel=True, error_model='numpy', cache=True)
best_decision = numba.njit(best_decision, error_model='numpy', cache=True)
compiled_network = numba.njit(compiled_network, error_model='numpy', cache=True)
coefficient_gradients = numba.njit(coefficient_gradients, fastmath=True, error_model='numpy', cache=True)
adam_step = numba.njit(adam_step, fastmath=True, error_model='numpy', cache=True)
add_gradient = numba.njit(add_gradient, fastmath=True, error_model='numpy', cache=True)
add_difference_gradient = numba.njit(add_difference_gradient, fastmath=True, error_model='numpy', cache=True)
summed = numba.njit(summed, parallel=True, error_model='numpy', cache=True)
difference_loss = numba.njit(difference_loss, parallel=True, error_model='numpy', cache=True)
selection_loss = numba.njit(selection_loss, parallel=True, error_model='numpy', cache=True)
