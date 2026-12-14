import numpy as np
import torch

from decision_maker import InfiniteRTAgent
from decision_maker.network import build_policy_network, build_value_network
from metaheuristic_algorithm.ppo_solver import PPOSolver, feasible_log_probabilities, load_network_coefficients

# Streams of random numbers that one seed gives. Each is used as default_rng([seed, 0, stream]).
_POLICY_NETWORK_STREAM = 7
_VALUE_NETWORK_STREAM = 9

# The largest number of arrival vectors of one period that the exact expectation sums over, the largest number of
# states that one evaluation of the value function approximation takes, and the states of one block of the
# continuation, which bounds the scores of one pass of the policy network.
_MAXIMUM_ARRIVAL_VECTORS = 100_000
_VALUE_CHUNK = 200_000
_CONTINUATION_CHUNK = 20_000

# The tolerance of the comparisons of the slots with the capacities and of the waitlist with one patient.
_TOLERANCE = 1e-9


class AtomicActionAgent(InfiniteRTAgent):
    """Randomized step-independent atomic policy. Its policy network gives the probabilities of the
    atomic actions. Training samples the atomic actions from these probabilities, and solve() takes the
    most probable atomic action and forms the action of a period from the selected atomic actions."""

    def __init__(self, env, discount_factor, policy_network_spec, policy_coefficients=None, seed=0):
        super().__init__(env, discount_factor)
        self.seed = int(seed)

        booking_window_size, num_types = env.booking_window_size, env.num_types
        self.end_of_period_action = booking_window_size * num_types
        # Column n * I + i holds the slots that booking action (n, i) adds to every day.
        booking_slots = torch.tensor(np.asarray(env.booking_mapping_matrix, dtype=float))
        self.booking_costs = torch.tensor(np.asarray(env.waiting_cost_coeffs, dtype=float).reshape(-1))
        self.overtime_costs = torch.tensor(np.asarray(env.overtime_cost_coeffs, dtype=float))
        self.postponing_costs = torch.tensor(np.asarray(env.postponing_cost_coeffs, dtype=float))
        booking_types = torch.arange(num_types, dtype=torch.int64).repeat(booking_window_size)
        # Row n * I + i: the change of (u, v, w) by booking action (n, i) before its slots above the regular
        # capacity move to overtime. It adds its slots to u and takes one patient from the waitlist of type i.
        self.booking_state_changes = torch.cat([
            booking_slots.T, booking_slots.new_zeros((self.end_of_period_action, env.planning_horizon)),
            -torch.eye(num_types, dtype=torch.float64)[booking_types]], dim=1)
        # The lengths of u, v and w in a row of states.
        self.state_sizes = (env.planning_horizon, env.planning_horizon, num_types)
        # The distinct (day, slots) pairs that the booking actions add, and how many of them each booking
        # action adds: column n * I + i of booked_pairs_of_actions counts the pairs of action (n, i).
        days, actions = torch.nonzero(booking_slots, as_tuple=True)
        pairs, pair_of_entry = torch.unique(
            torch.stack([days.to(torch.float64), booking_slots[days, actions]]), dim=1, return_inverse=True)
        self.booked_days, self.booked_slots = pairs[0].to(torch.int64), pairs[1]
        self.booked_pairs_of_actions = booking_slots.new_zeros((pairs.shape[1], booking_slots.shape[1]))
        self.booked_pairs_of_actions.index_put_(
            (pair_of_entry, actions), booking_slots.new_ones(len(actions)), accumulate=True)
        # Column a counts what can put atomic action a outside the atomic action space: its (day, slots) pairs,
        # the waitlist entry of its type, and, in the last row, a day whose capacity is already exceeded before
        # the booking. The end-of-period action has none of them.
        booking_violations = torch.cat([
            self.booked_pairs_of_actions, torch.eye(num_types, dtype=torch.float64)[:, booking_types],
            booking_slots.new_ones((1, self.end_of_period_action))])
        self.violations_of_actions = torch.cat(
            [booking_violations, booking_violations.new_zeros((len(booking_violations), 1))], dim=1)
        # NumPy views of the tables for _feasible_state and _book_state. They share the data of the tensors.
        self.booked_days_numpy, self.booked_slots_numpy = self.booked_days.numpy(), self.booked_slots.numpy()
        self.violations_of_actions_numpy = self.violations_of_actions.numpy()
        self.booking_state_changes_numpy = self.booking_state_changes.numpy()
        self.booking_costs_numpy, self.overtime_costs_numpy = self.booking_costs.numpy(), self.overtime_costs.numpy()
        # The features of the networks: u divided by C_r, v divided by C_o, and each w_i divided by 3 times the
        # mean of the type-i arrivals.
        feature_scale = torch.tensor(np.concatenate([
            np.full(env.planning_horizon, env.regular_capacity, dtype=float),
            np.full(env.planning_horizon, env.overtime_capacity, dtype=float),
            3.0 * np.asarray(env.arrival_generator.mean_by_type, dtype=float),
        ]))
        feature_scale[feature_scale <= 0] = 1.0
        self.feature_scale = feature_scale

        self.policy_network = build_policy_network(
            env, dict(policy_network_spec), np.random.default_rng([self.seed, 0, _POLICY_NETWORK_STREAM]))
        if policy_coefficients is not None:
            load_network_coefficients(self.policy_network, policy_coefficients)

    # ----- atomic problem, for tensors with one row (u, v, w) per state -----

    def _feasible(self, states):
        """(rows, N * I + 1) bool. True where the atomic action is in the atomic action space. A booking action
        is in it when every day is within capacity before it, every (day, slots) pair it adds stays within
        capacity (a day it adds no slots to is unchanged), and the waitlist of its type is not empty. The
        violations of every state are counted for every atomic action by one product with
        violations_of_actions."""
        regular_bookings, overtime_bookings, waitlist = states.split(self.state_sizes, dim=1)
        overtime_capacity = self.env.overtime_capacity + _TOLERANCE
        pair_overtime = torch.clamp(
            regular_bookings[:, self.booked_days] + self.booked_slots - self.env.regular_capacity, min=0.0)
        exceeded_pairs = overtime_bookings[:, self.booked_days] + pair_overtime > overtime_capacity
        empty_waitlist = waitlist < 1 - _TOLERANCE
        exceeded_before = torch.any(
            overtime_bookings + torch.clamp(regular_bookings - self.env.regular_capacity, min=0.0) > overtime_capacity,
            dim=1, keepdim=True)
        violations = torch.cat([exceeded_pairs, empty_waitlist, exceeded_before], dim=1).to(states.dtype)
        return violations @ self.violations_of_actions == 0

    def _feasible_state(self, state):
        """The one-state form of _feasible, used by solve: on one state the fixed cost of every operation
        decides the time, and it is smaller in NumPy. state is (u, v, w) as one NumPy row, and the result is
        the bool vector over the atomic actions."""
        horizon = self.env.planning_horizon
        regular_bookings, overtime_bookings, waitlist = state[:horizon], state[horizon:2 * horizon], state[2 * horizon:]
        booked_days = self.booked_days_numpy
        overtime_capacity = self.env.overtime_capacity + _TOLERANCE
        pair_overtime = np.maximum(
            regular_bookings[booked_days] + self.booked_slots_numpy - self.env.regular_capacity, 0.0)
        exceeded_pairs = overtime_bookings[booked_days] + pair_overtime > overtime_capacity
        empty_waitlist = waitlist < 1 - _TOLERANCE
        exceeded_before = np.any(
            overtime_bookings + np.maximum(regular_bookings - self.env.regular_capacity, 0.0) > overtime_capacity)
        violations = np.concatenate([exceeded_pairs, empty_waitlist, [exceeded_before]]).astype(float)
        return violations @ self.violations_of_actions_numpy == 0

    def _book(self, states, actions):
        """The states after the booking actions and their atomic costs. The slots of an action fill the
        regular capacity first, and the slots above it move from u to v."""
        horizon = self.env.planning_horizon
        next_states = states + self.booking_state_changes[actions]
        overtime = torch.clamp(next_states[:, :horizon] - self.env.regular_capacity, min=0.0)
        next_states[:, :horizon] -= overtime
        next_states[:, horizon:2 * horizon] += overtime
        return next_states, self.booking_costs[actions] + overtime @ self.overtime_costs

    def _book_state(self, state, action):
        """The one-state form of _book, used by solve: on one state the fixed cost of every operation decides
        the time, and it is smaller in NumPy. Returns the state after the booking action and its atomic cost."""
        horizon = self.env.planning_horizon
        next_state = state + self.booking_state_changes_numpy[action]
        overtime = np.maximum(next_state[:horizon] - self.env.regular_capacity, 0.0)
        next_state[:horizon] -= overtime
        next_state[horizon:2 * horizon] += overtime
        return next_state, float(self.booking_costs_numpy[action] + overtime @ self.overtime_costs_numpy)

    def _next_period_states(self, states):
        """The states after the end-of-period action, before the arrivals: u and v move one day forward, and w
        is unchanged."""
        horizon = self.env.planning_horizon
        empty_day = states.new_zeros((len(states), 1))
        return torch.cat([states[:, 1:horizon], empty_day, states[:, horizon + 1:2 * horizon], empty_day,
                          states[:, 2 * horizon:]], dim=1)

    def _probabilities(self, states, feasible):
        """The probabilities of the atomic actions that the policy network gives at the states."""
        with torch.no_grad():
            return torch.exp(feasible_log_probabilities(self.policy_network(states / self.feature_scale), feasible))

    # ----- action of a period -----

    def solve(self, state, t):
        num_types = self.env.num_types
        current_state = np.concatenate(state).astype(float)
        advance_scheduling_decision = np.zeros((self.env.booking_window_size, num_types), dtype=int)
        obj_value = 0.0
        # No gradient is needed here, and inference mode makes the tensor operations of the policy network cheaper.
        with torch.inference_mode():
            while True:
                feasible = torch.from_numpy(self._feasible_state(current_state))[None, :]
                probabilities = self._probabilities(torch.from_numpy(current_state)[None, :], feasible)[0]
                action = int(torch.argmax(probabilities))
                if action == self.end_of_period_action:
                    obj_value += float(self.postponing_costs.numpy() @ current_state[2 * self.env.planning_horizon:])
                    break
                current_state, cost = self._book_state(current_state, action)
                obj_value += cost
                advance_scheduling_decision[divmod(action, num_types)] += 1
        overtime_decision = self.regular_first_overtime(state, advance_scheduling_decision)
        return obj_value, (advance_scheduling_decision, overtime_decision), {}

    # ----- training -----

    def train(self, value_network_spec, sample_path_number, sample_path_proposal, initial_state_sampler,
              scenarios='new', is_cv_included=False, arrival_expectation='sampled', arrival_sample_number=16,
              max_iterations=200, clip_parameter=0.2, value_epochs=10, policy_epochs=10,
              batch_size=4096, value_learning_rate=1e-3, policy_learning_rate=3e-4,
              checkpoint=None, checkpoint_every=10, state=None, verbose=True, update_threads=None):
        """Trains the policy network by PPO. scenarios: 'new' draws the scenarios of every iteration anew,
        and 'fixed' keeps those of the first iteration. is_cv_included: True runs the PPO algorithm with the
        penalty, which includes the martingale control variate. update_threads: the number of threads of PyTorch
        during the action values of Step 1, the fit of the value network and the gradient steps of the policy
        update; None takes all available cores (see available_threads).
        arrival_expectation: the expectation over the arrival vector of the next period is the average over
        arrival_sample_number sampled vectors ('sampled') or the sum over all arrival vectors ('exact').
        Returns the state of the solver: the coefficients of both networks, the state of the optimizers,
        the number of finished iterations, the log, and the state of the random number generator."""
        if value_network_spec is None:
            raise ValueError("Training needs value_network_spec.")
        if scenarios not in ('new', 'fixed'):
            raise ValueError(f"scenarios must be 'new' or 'fixed'; got {scenarios!r}")
        if arrival_expectation not in ('sampled', 'exact'):
            raise ValueError(f"arrival_expectation must be 'sampled' or 'exact'; got {arrival_expectation!r}")
        value_network = build_value_network(
            self.env, dict(value_network_spec), np.random.default_rng([self.seed, 0, _VALUE_NETWORK_STREAM]))
        vector_number = value_network.rows_per_state(self.env.arrival_generator, None)
        if arrival_expectation == 'exact' and vector_number > _MAXIMUM_ARRIVAL_VECTORS:
            raise ValueError(
                f"arrival_expectation='exact' sums over {vector_number} arrival vectors, more than "
                f"{_MAXIMUM_ARRIVAL_VECTORS}. Use arrival_expectation='sampled'.")
        # None: the sum over every arrival vector.
        arrival_sample_number = int(arrival_sample_number) if arrival_expectation == 'sampled' else None
        solver = PPOSolver(
            self.policy_network, value_network, self.discount_factor,
            value_learning_rate=value_learning_rate,
            policy_learning_rate=policy_learning_rate,
            is_cv_included=is_cv_included,
        )
        return solver.solve(
            self, int(sample_path_number), sample_path_proposal, initial_state_sampler,
            scenarios=scenarios,
            arrival_sample_number=arrival_sample_number,
            max_iterations=max_iterations,
            clip_parameter=clip_parameter,
            value_epochs=value_epochs,
            policy_epochs=policy_epochs,
            batch_size=batch_size,
            checkpoint=checkpoint,
            checkpoint_every=checkpoint_every,
            state=state,
            verbose=verbose,
            update_threads=update_threads,
        )

    # ----- Step 1 of the PPO iteration with the penalty -----

    def _continuation(self, states):
        """The most probable atomic actions of the policy from every state to the end-of-period action. A period
        has no arrivals, so the continuation is deterministic. Returns the states at the end of the period, the
        waiting costs of the bookings, and the first booking action of every type, -1 where it books none."""
        end, num_types = self.end_of_period_action, self.env.num_types
        current = states.clone()
        waiting_costs = states.new_zeros(len(states))
        first_bookings = torch.full((len(states), num_types), -1, dtype=torch.int64)
        # The blocks of states bound the memory of a pass, and within a block one pass per atomic action of the
        # continuation, over the states whose period has not ended.
        for start in range(0, len(states), _CONTINUATION_CHUNK):
            running = torch.arange(start, min(start + _CONTINUATION_CHUNK, len(states)))
            while len(running):
                visited = current[running]
                with torch.no_grad():
                    scores = self.policy_network(visited / self.feature_scale)
                actions = scores.masked_fill_(~self._feasible(visited), float('-inf')).argmax(dim=1)
                running, actions = running[actions != end], actions[actions != end]
                current[running] = self._book(current[running], actions)[0]
                waiting_costs[running] += self.booking_costs[actions]
                types = actions % num_types
                new = first_bookings[running, types] < 0
                first_bookings[running[new], types[new]] = actions[new]
        return current, waiting_costs, first_bookings

    def _action_values(self, states, feasible, value, rng, value_network, arrival_sample_number):
        """The action value of every atomic action at every visited state, generated by `value`, a function of
        the features of states. Zero where the atomic action is not feasible.
        Booking action (day n, type i): the atomic costs of the period when the first type-i booking of the
        continuation from the state is moved to day n, or added when the continuation books no type i, with the
        overtime of the period from the total slots of every day, plus the discount factor times `value` at the
        first state of the next period at the mean arrival, which is the expectation of an affine `value`. So
        `value` enters at the first states of the periods only, and the continuation gives the capacity coupling
        of the bookings of a period.
        End-of-period action: the atomic cost plus the discount factor times the expectation of `value` at the
        first state of the next period. rng draws the arrival vectors of arrival_expectation='sampled'.
        value_network and arrival_sample_number are those of train."""
        env, scale, end = self.env, self.feature_scale, self.end_of_period_action
        horizon, num_types, generator = env.planning_horizon, env.num_types, env.arrival_generator
        slots, types = self.booking_state_changes[:, :horizon], torch.arange(end) % num_types
        mean_arrival = torch.as_tensor(np.asarray(generator.mean_by_type, dtype=float))
        with torch.no_grad():
            end_states, waiting_costs, first_bookings = self._continuation(states)
            # Index end, in place of -1, selects a zero row of slots and a zero waiting cost.
            first_bookings = torch.where(first_bookings < 0, end, first_bookings)
            slots_or_none = torch.cat([slots, slots.new_zeros((1, horizon))])
            waiting_costs_or_none = torch.cat([self.booking_costs, self.booking_costs.new_zeros(1)])
            action_values = states.new_zeros(feasible.shape)
            # The blocks of states bound the memory of the entries, one per feasible booking action.
            block = max(1, _VALUE_CHUNK // end)
            for start in range(0, len(states), block):
                rows = slice(start, start + block)
                state_rows, actions = torch.nonzero(feasible[rows, :end], as_tuple=True)
                overtime_before = states[rows][state_rows, horizon:2 * horizon]
                u_end, v_end, w_end = end_states[rows][state_rows].split(self.state_sizes, dim=1)
                moved = first_bookings[rows][state_rows, types[actions]]
                added = (moved == end)[:, None]
                # The total slots of every day at the end of the period with the booking moved, and the overtime.
                total = u_end + v_end - overtime_before - slots_or_none[moved] + slots[actions]
                overtime = torch.clamp(total - env.regular_capacity, min=0.0)
                waitlist = w_end - added * torch.eye(num_types, dtype=states.dtype)[types[actions]]
                costs = (waiting_costs[rows][state_rows] - waiting_costs_or_none[moved] + self.booking_costs[actions]
                         + overtime @ self.overtime_costs + waitlist @ self.postponing_costs)
                next_period_states = self._next_period_states(
                    torch.cat([total - overtime, overtime_before + overtime, waitlist], dim=1))
                next_period_states[:, 2 * horizon:] += mean_arrival
                action_values[start + state_rows, actions] = (
                    costs + self.discount_factor * value(next_period_states / scale))

            # After the end-of-period action, the expectation over the arrival vector that is added to the waitlist.
            next_period_states = self._next_period_states(states)
            expected_values = states.new_empty(len(states))
            chunk = max(1, _VALUE_CHUNK // value_network.rows_per_state(generator, arrival_sample_number))
            for start in range(0, len(states), chunk):
                rows, weights = value_network.expectation_over_arrivals(
                    next_period_states[start:start + chunk], scale, generator, arrival_sample_number, rng)
                values = value(rows.reshape(-1, rows.shape[2])).reshape(rows.shape[:2])
                expected_values[start:start + chunk] = values.mean(dim=1) if weights is None else values @ weights
            action_values[:, end] = (states[:, 2 * horizon:] @ self.postponing_costs
                                     + self.discount_factor * expected_values)
        return action_values
