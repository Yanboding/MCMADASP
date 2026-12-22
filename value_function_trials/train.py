"""Policy iteration with a value network for the state after the atomic action. Trial code: it compares versions of the training and is not part of the package.

python value_function_trials/train.py --name NAME --version {one,two,theorem2} [--units 512]

The greedy policy of a network selects the atomic action with the lowest atomic cost + V(state after the atomic action); ending the period is an ordinary atomic action. One iteration:
1. The 1,024 sample paths of the iteration (those of atomic_ppo_candidate with the same seed) are walked by the greedy policy. After an iteration without update the rejected network walks them, because the
   cost change of a new policy is the mean of the old policy's advantage on the paths of the new policy.
2. V of the greedy policy is fitted by least squares on coupled rollouts: in every later period the difference between two branches is the difference of [cost of the period + gamma * mean of V at the start of the next period].
3. The greedy action, ending the period and other atomic actions are compared at every sampled state. Versions one and two: difference of [cost of the rest of the period + gamma * mean of V at the start of
   the next period]. Version theorem2: difference of the costs of coupled rollouts until the branches meet or the path ends, minus the martingale of V; V is fitted on the other half of the paths.
4. The network is fitted to these differences by least squares. The action it prefers at a state joins the comparison and the fit goes on, ROUNDS times. Version one: a single network, the fit starts from V and
   keeps the differences of step 2. Version two: a policy network of its own that starts from its last parameters. Version theorem2: the fit starts from V.
5. The new network replaces the old one if the upper 95% bound of its paired cost change on fixed held-out paths is below 0; otherwise the data are kept and the next iteration samples more."""
import argparse, ctypes, json, os, pickle, subprocess, sys, tempfile, time
from types import SimpleNamespace
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import run
from importance_sampling import build_proposal
from importance_sampling.sample_path import arrays_from_sample_paths
from metaheuristic_algorithm.ppo_solver import iteration_sample_paths

I, N, H = 18, 20, 56; X, A = H + I, N * I      # types, booking window, days of a state; entries of a state, bookings (A itself: ending the period)
UNIT = 100.0                                    # cost units per unit of the networks
PATHS, STRATA, BATCH, ROUNDS, DRAWS = 1024, 512, 512, 4, 8
f32, f64, i32, i64, u8 = np.float32, np.float64, np.int32, np.int64, np.uint8
long, dbl = ctypes.c_long, ctypes.c_double
def ptr(a): return a.ctypes.data_as(ctypes.c_void_p)
def c_(a, t): return np.ascontiguousarray(a, dtype=t)
def firsts(n): return np.concatenate([[0], np.cumsum(n)]).astype(i64)
def half(d): return 1.96 * d.std(ddof=1) / len(d) ** .5
def overtime(x): return np.maximum(x[:, :H] - env.regular_capacity, 0)

parser = argparse.ArgumentParser()
parser.add_argument('--name', required=True); parser.add_argument('--version', choices=('one', 'two', 'theorem2'), required=True); parser.add_argument('--units', type=int, default=512)
parser.add_argument('--interval', type=int, default=3); parser.add_argument('--rollouts', type=int, default=12000); parser.add_argument('--epochs', type=float, default=10.0); parser.add_argument('--test_paths', type=int, default=65536)
parser.add_argument('--minutes', type=float, default=165.0); parser.add_argument('--iterations', type=int, default=400); parser.add_argument('--seed', type=int, default=3); parser.add_argument('--threads', type=int, default=32); parser.add_argument('--out', default=os.path.join(HERE, 'results'))

# ----- the case study and the compiled simulation -----
problem = json.load(open(os.path.join(HERE, 'case_study.json')))
env = run.get_config_by_type('infinite_custom', args=problem['env_args']).env
initial_states = run._atomic_initial_state_sampler(problem['env_args'], problem['init_state_mode'], problem['init_state'], problem['init_state_seed'])
proposal = build_proposal({'type': 'stratified_geometric', 'discount_factor_proposal': env.discount_factor, 'num_strata': STRATA})
pattern = np.asarray(env.treatment_pattern, dtype=float); entries = np.array([(pattern[:, i] > 0).sum() for i in range(I)], dtype=i32); offsets, slots = np.zeros((I, H), dtype=i32), np.zeros((I, H), dtype=f32)
for i in range(I): days = np.flatnonzero(pattern[:, i] > 0); offsets[i, :len(days)], slots[i, :len(days)] = days, pattern[days, i]
waiting, overtime_cost, postponing = (c_(a, f32) for a in (np.reshape(env.waiting_cost_coeffs, (N, I)), env.overtime_cost_coeffs, env.postponing_cost_coeffs))
library = os.path.join(tempfile.mkdtemp(), 'simulation.so'); subprocess.run(['gcc', '-O3', '-march=native', '-mprefer-vector-width=512', '-ffast-math', '-fopenmp', '-shared', '-fPIC', '-o', library, os.path.join(HERE, 'simulation.c'), '-lm'], check=True); lib = ctypes.CDLL(library)
for name in ('set_threads', 'set_problem', 'prepare', 'quantize', 'path_costs', 'compared_actions', 'greedy_actions', 'one_period', 'one_period_targets'): getattr(lib, name).restype = None
for name in ('visited_states', 'later_periods', 'coupled_costs'): getattr(lib, name).restype = long
lib.squares.restype = dbl
lib.set_problem(ptr(entries), ptr(offsets), ptr(slots), ptr(waiting), ptr(overtime_cost), ptr(postponing), ctypes.c_float(env.regular_capacity), ctypes.c_float(env.overtime_capacity), dbl(env.discount_factor))
class Net_(ctypes.Structure): _fields_ = [('M', ctypes.c_int), ('kappa', ctypes.c_float)] + [(n, ctypes.c_void_p) for n in ('W', 'b', 'out', 'lin', 'D', 'dl', 'WV', 'lv', 'Dq', 'WVq', 'outq', 'scale')] + [('unit', ctypes.c_float)]

def loads(states): s = np.asarray(states, dtype=f32); return c_(np.concatenate([s[:, :H] + s[:, H:2 * H], s[:, 2 * H:]], 1), f32)      # (booked slots by day, waiting patients by type)
def arrivals(size, rng): return c_(np.asarray(env.arrival_generator.rvs(size=size, rng=rng)).reshape(size, I), u8)
def start_states(block, size): return loads([np.concatenate(s) for s in initial_states(block, size)])
def training_paths(iteration, seed):      # start states, periods, first row of the arrivals, arrivals after every period
    lengths, new, _ = arrays_from_sample_paths(iteration_sample_paths(SimpleNamespace(env=env, seed=seed), proposal, iteration, PATHS, env.discount_factor), I)
    return start_states(iteration, PATHS), lengths, firsts(lengths)[:-1], c_(new[np.arange(new.shape[1]) < lengths[:, None]], u8)
def own_paths(block, size, rng):      # paths of the same distribution for the held-out test and for fresh outcomes
    lengths = np.maximum(1, np.ceil(np.log1p(-(rng.permutation(size) + rng.random(size)) / size) / np.log(env.discount_factor))).astype(i64)
    return None if block is None else start_states(block, size), lengths, firsts(lengths)[:-1], arrivals(int(lengths.sum()), rng)

# ----- networks -----
def aligned(shape): size = int(np.prod(shape)); raw = np.zeros(2 * size + 64, dtype=u8); at = -raw.ctypes.data % 64; return raw[at:at + 2 * size].view(np.int16).reshape(shape)
class Network:      # V(x) = out . relu(W (z - center) / spread + b) + lin . z / spread with z = (booked slots by day, waiting patients by type, overtime slots by day); end, end_linear: change of the units and of V when the period has ended
    def __init__(self, center, spread, parameters): self.center, self.spread, self.parameters = center, spread, parameters
    def raw(self, parameters=None): W, b, out, lin, end, end_linear = parameters or self.parameters; W = W / self.spread[:, None]; return c_(W, f32), c_(b - self.center @ W, f32), c_(out, f32), c_(lin / self.spread, f32), c_(end, f32), float(end_linear[0])
    def compiled(self, parameters=None):
        W, b, out, lin, end, end_linear = self.raw(parameters); M = len(b); W, V, lin, over = c_(W[:X], f32), c_(W[X:], f32), c_(lin[:X], f32), c_(lin[X:], f32); D, dl = np.zeros((A + 1, M), dtype=f32), np.zeros(A + 1, dtype=f32)
        lib.prepare(M, ptr(W), ptr(lin), ptr(D), ptr(dl)); D[A], dl[A] = end, end_linear; net = Net_(M, 1 / UNIT, *map(ptr, (W, b, out, lin, D, dl, V, over))); net.arrays = [W, b, out, lin, D, dl, V, over]; return net
    def simulated(self):      # with 16-bit copies of the weights
        net = self.compiled(); W, b, out, lin, D, dl, V, over = net.arrays; M = len(b); largest = np.abs(REFERENCE @ W + b + overtime(REFERENCE) @ V).max(0); scale = c_(32767 / (2.5 * np.maximum(largest, 1e-3) + 4 * np.abs(D).max(0)), f32)
        unit = min(32767 / np.abs(out / scale).max(), 2.0 ** 28 / max(np.abs(out * largest * 2.5).reshape(-1, 32).sum(1).max(), 1e-9)); Dq, Vq, outq = aligned((A + 1, M)), aligned((H, M)), aligned((M,)); lib.quantize(M, ptr(D), ptr(V), ptr(out), ptr(scale), ctypes.c_float(unit), ptr(Dq), ptr(Vq), ptr(outq))
        Dq[A] = np.rint(np.clip(D[A] * scale, -32767, 32767)); net.Dq, net.WVq, net.outq, net.scale, net.unit = ptr(Dq), ptr(Vq), ptr(outq), ptr(scale), unit; net.arrays += [Dq, Vq, outq, scale]; return net
def random_network(x, M, rng): z = np.concatenate([x, overtime(x)], 1); size = X + H; return Network(z.mean(0).astype(f64), np.maximum(z.std(0), 1.0).astype(f64), [rng.normal(size=(size, M)) / size ** .5, rng.normal(size=M), rng.normal(size=M) / M, np.zeros(size), 2 * rng.normal(size=M) / size ** .5, np.zeros(1)])

def fit(start, steps, rate, rng, states=None, later=None, targets=None):      # Adam on the weighted squares; states: the comparisons at sampled states, later: the branches of coupled rollouts, half a batch each if both are given
    M = len(start.parameters[1]); p = [q.copy() for q in start.parameters]; m, v = [np.zeros_like(q) for q in p], [np.zeros_like(q) for q in p]; empty = np.zeros(1, dtype=i64); nothing = [np.zeros((1, X), dtype=u8), np.zeros(1, dtype=f32), np.zeros(1, dtype=f32)]
    zero = [np.zeros((1, X), dtype=f32), firsts([0]), np.zeros(1, dtype=i32), *nothing[1:], nothing[1]]; first = [states['s'], firsts(states['n']), states['action'], states['cost'], states['y'], states['w']] if states else zero; second = [firsts(later['n']), later['x'], later['y'], later['w']] if later else [firsts([0]), *nothing]
    B0, B1 = (BATCH // 2, BATCH // 2) if states and later else (BATCH, 0) if states else (0, BATCH); g = [np.zeros(a, dtype=f32) for a in ((X, M), (H, M), M, M, X, H, M, 1)]; other = dbl(); track, part = [], np.zeros(2)
    for t in range(1, steps + 1):
        rows0 = rng.integers(len(states['n']), size=B0).astype(i64) if B0 else empty; rows1 = rng.integers(len(later['n']), size=B1).astype(i64) if B1 else empty
        if targets: targets(rows1, p, t)
        net = start.compiled(p); part += lib.squares(ctypes.byref(net), long(B0), ptr(rows0), *map(ptr, first), long(B1), ptr(rows1), *map(ptr, second), *map(ptr, g), ctypes.byref(other)) / max(B0, 1), other.value / max(B1, 1); lr = rate * 0.5 * (1 + np.cos(np.pi * t / steps))
        for q, d, a, b in zip(p, [(np.concatenate([g[0], g[1]]) - start.center[:, None] * g[2]) / start.spread[:, None], g[2], g[3], np.concatenate([g[4], g[5]]) / start.spread, g[6], g[7]], m, v):
            d = d / BATCH; a *= 0.9; a += 0.1 * d; b *= 0.999; b += 0.001 * d * d; q -= lr * (a / (1 - 0.9 ** t)) / (np.sqrt(b / (1 - 0.999 ** t)) + 1e-8)
        if t % (steps // 10) == 0: track.append(part / (steps // 10)); part = np.zeros(2)
    return Network(start.center, start.spread, p), f'{steps} steps, squares ' + ' -> '.join(f'{a:.3f} + {b:.3f}' for a, b in (track[0], track[len(track) // 2], track[-1]))

# ----- simulation -----
def costs_of(policy, x, lengths, at, new): costs, ended = np.zeros(len(x)), long(); lib.path_costs(ctypes.byref(policy), len(x), ptr(x), ptr(c_(lengths, i32)), ptr(at), ptr(new), None, ptr(costs), ctypes.byref(ended)); return costs, ended.value / lengths.sum()
def visited(policy, x, lengths, at, new, interval, rng):      # every `interval`-th state of the paths: state, path, period
    size = int(lengths.sum()) * 25 // interval + 10 * len(x); s, own, path, period = np.zeros((size, X), dtype=f32), np.zeros(size, dtype=i32), np.zeros(size, dtype=i32), np.zeros(size, dtype=i32)
    n = lib.visited_states(ctypes.byref(policy), len(x), ptr(x), ptr(c_(lengths, i32)), ptr(at), ptr(new), interval, ptr(c_(rng.integers(interval, size=len(x)), i32)), long(size), ptr(s), ptr(own), ptr(path), ptr(period)); assert n <= size
    order = np.lexsort((np.arange(n), path[:n])); return s[:n][order], path[:n][order], period[:n][order]
def compared(policy, s, best, rest, seed): width = best + rest + 2; a, c = np.zeros((len(s), width), dtype=i32), np.zeros((len(s), width), dtype=f32); lib.compared_actions(ctypes.byref(policy), long(len(s)), ptr(s), best, rest, ctypes.c_uint64(seed), ptr(a), ptr(c)); return (a >= 0).sum(1), a[a >= 0], c[a >= 0]
def preferred(network, s): a, c = np.zeros(len(s), dtype=i32), np.zeros(len(s), dtype=f32); lib.greedy_actions(ctypes.byref(network.compiled()), long(len(s)), ptr(s), ptr(a), ptr(c)); return a, c
def one_period(policy, s, n, action): cost, end = np.zeros(len(action)), np.zeros((len(action), X), dtype=u8); lib.one_period(ctypes.byref(policy), long(len(s)), ptr(s), ptr(firsts(n)), ptr(action), ptr(cost), ptr(end)); return c_(cost, f32), end
def centered(y, n): state = np.repeat(np.arange(len(n)), n); return y - (np.bincount(state, weights=y) / n)[state]
def state_weights(y, n): ms = np.bincount(np.repeat(np.arange(len(n)), n), weights=centered(y, n) ** 2) / n; w = 1 / (ms + np.median(ms)); return w / w.mean()      # one weight per group: without them the largest differences decide the fit
def next_values(value, n, cost, z, pool, seed, K=32): y = np.zeros(len(cost), dtype=f32); lib.one_period_targets(ctypes.byref(value), long(len(n)), ptr(np.arange(len(n), dtype=i64)), ptr(firsts(n)), ptr(z), ptr(cost), K, ptr(pool), long(len(pool)), ctypes.c_uint64(seed), ptr(y)); return y
def rollouts(policy, s, left, begin, new, rng):      # the later periods of coupled rollouts from the states s
    n, action, _ = compared(policy, s, 7, 5, draw(rng)); size = 1000 * len(s) + 10 ** 6; total = np.zeros(len(action)); x, z = np.empty((size, X), dtype=u8), np.empty((size, X), dtype=u8); cost, later, count = (np.empty(size, dtype=f32) for _ in range(3)); m, state = np.empty(size, dtype=i32), np.empty(size, dtype=i64); groups = long()
    rows = lib.later_periods(ctypes.byref(policy), long(len(s)), ptr(s), ptr(firsts(n)), ptr(action), ptr(c_(left, i32)), ptr(c_(begin, i64)), ptr(new), 5, ctypes.c_uint64(draw(rng)), ptr(total), long(size), ptr(x), ptr(z), ptr(cost), ptr(later), ptr(count), ptr(m), ptr(state), ctypes.byref(groups)); assert rows >= 0, rows
    m, state = m[:groups.value].astype(i64), state[:groups.value]; return dict(x=x[:rows].copy(), z=z[:rows].copy(), cost=cost[:rows].copy(), later=later[:rows] / f32(UNIT), n=m, w=c_(count[:rows] * np.repeat(state_weights(total, n)[state], m), f32), path=state)
def draw(rng): return int(rng.integers(1 << 60))
def value_of_policy(start, g, pool, rng, epochs):      # V fitted on one-period differences; the targets use the parameters of at most 25 steps ago
    seed, held, steps = draw(rng), {}, max(500, int(epochs * len(g['n']) / BATCH)); d = dict(g, y=g['later'].copy(), w=c_(g['w'] / g['w'].mean(), f32)); f = firsts(g['n'])
    def targets(rows, p, t):
        if t % 25 == 1: held['net'] = start.compiled([q.copy() for q in p])
        lib.one_period_targets(ctypes.byref(held['net']), long(len(rows)), ptr(rows), ptr(f), ptr(g['z']), ptr(g['cost']), DRAWS, ptr(pool), long(len(pool)), ctypes.c_uint64(seed + t * 1000003), ptr(d['y']))
    text = ''
    if start.fresh: start, text = fit(start, steps, 3e-3, rng, later=d); start, more = fit(start, steps, 3e-3, rng, later=d, targets=targets); text += ' | ' + more + ' | '
    value, more = fit(start, steps, 5e-4, rng, later=d, targets=targets); value.fresh = False; return value, text + more
def theorem2(policy, values, which, s, n, action, left, begin, new, pool, rng):      # costs of coupled rollouts, without and with the control variate, in units of the networks
    plain, out = np.zeros(len(action)), np.zeros(len(action)); periods = lib.coupled_costs(ctypes.byref(policy), *map(ctypes.byref, values), ptr(c_(which, i32)), long(len(s)), ptr(s), ptr(firsts(n)), ptr(action), ptr(c_(left, i32)), ptr(c_(begin, i64)), ptr(new), DRAWS, ptr(pool), long(len(pool)), ctypes.c_uint64(draw(rng)), ptr(plain), ptr(out)); return plain / UNIT, out / UNIT, periods
def joined(d, network, extra):      # the action `network` prefers at a state joins the comparison where it is missing; extra(states, their actions): the other columns
    a, c = preferred(network, d['s']); state = np.repeat(np.arange(len(a)), d['n']); new = np.flatnonzero(np.bincount(state, weights=d['action'] == a[state], minlength=len(a)) == 0); more = dict(action=a[new], cost=c[new], **extra(new, a[new])); order = np.argsort(np.concatenate([state, new]), kind='stable')
    return dict(d, n=d['n'] + np.bincount(new, minlength=len(a)), **{k: np.concatenate([d[k], more[k]])[order] for k in more}), len(new) / len(a)
def together(p, q): return q if p is None else {k: np.concatenate([p[k], q[k]]) for k in q}

def main(o):
    global REFERENCE
    began, results = time.time(), os.path.join(o.out, o.name); os.makedirs(o.out, exist_ok=True); held = own_paths(16, o.test_paths, np.random.default_rng([o.seed, 10 ** 6])); REFERENCE = held[0][:2048]
    print(f'{vars(o)}\nheld-out paths: {time.time() - began:.0f} s', flush=True); policy = random_network(start_states(0, PATHS), o.units, np.random.default_rng([o.seed, 0])); simulated = policy.simulated()
    s, _, _ = visited(simulated, *(a[:512] for a in held[:3]), held[3], 200, np.random.default_rng(0)); REFERENCE = np.concatenate([REFERENCE, s[:4096]]); simulated = policy.simulated(); base, ended = costs_of(simulated, *held); print(f'start: held-out {base.mean():,.0f} +- {half(base):,.0f}, period ended early {ended:.2%}', flush=True)
    value, rejected, data, groups, spent, unit, amount = random_network(s, o.units, np.random.default_rng([o.seed, 1])), None, None, None, 0.0, 1, 0; value.fresh = True; policies, same, log = [policy.raw()], [False], [(base.mean(), 0.0)]
    for b in range(1, o.iterations + 1):
        if time.time() - began > 60 * o.minutes: break
        t0 = time.time(); rng = np.random.default_rng([o.seed, b, 1]); x, lengths, at, new = training_paths(b - 1, o.seed); pool = arrivals(200000, rng); text = []; amount += unit
        s, path, period = visited((rejected or policy).simulated(), x, lengths, at, new, max(1, o.interval // unit), rng); left, begin = lengths[path] - period, at[path] + period
        take = np.sort(rng.permutation(len(s))[:o.rollouts * unit]); g = rollouts(simulated, c_(s[take], f32), left[take], begin[take], new, rng); g['path'] = path[take][g['path']] % 2; groups = together(groups, g); t1 = time.time()
        before = value; value, more = value_of_policy(before, groups, pool, rng, 4); text.append(more); v = value.compiled(); n, action, cost = compared(simulated, s, 6, 5, draw(rng)); d = dict(s=s, n=n, action=action, cost=cost); t2 = time.time()
        if o.version == 'theorem2':
            halves = []
            for h in (1, 0):      # the value used on one half of the paths is fitted on the other half and starts from the last iteration
                keep = g['path'] == h; rows = np.repeat(keep, g['n']); part = {k: q[keep] if k in ('n', 'path') else q[rows] for k, q in g.items()}; halves.append(value_of_policy(before, part, pool, rng, 4)[0].compiled())
            which = path % 2; plain, out, periods = theorem2(simulated, halves, which, s, n, action, left, begin, new, pool, rng); own, z = one_period(simulated, s, n, action); ahead = np.where(np.repeat(which, n) == 0, *(next_values(h, n, own, z, pool, 7) for h in halves))
            spread = lambda y: np.sqrt(np.median(np.bincount(np.repeat(np.arange(len(n)), n), weights=centered(y, n) ** 2) / (n - 1))) * UNIT; text.append(f'{periods / len(s):.0f} periods a state, median spread of the costs {spread(plain):.0f} -> {spread(out):.0f}, around V {spread(out - ahead):.0f}'); d['y'] = c_(centered(out, n), f32); d['w'] = c_(np.repeat(state_weights(ahead, n), n), f32); fresh = own_paths(None, PATHS, rng)
            def extra(states, a):      # fresh outcomes: the preferred action depends on the outcomes of the first comparison
                j = rng.integers(PATHS, size=len(states)); f = firsts(data['n'])[:-1][states]; pair = np.stack([data['action'][f], a], 1).reshape(-1); y = theorem2(simulated, (v, v), np.zeros(len(j)), c_(data['s'][states], f32), np.full(len(j), 2, dtype=i64), pair, fresh[1][j], fresh[2][j], fresh[3], pool, rng)[1].reshape(-1, 2); return dict(y=c_(data['y'][f] + y[:, 1] - y[:, 0], f32), w=data['w'][f])
            data = together(data, d)
        else:
            d['own'], d['z'] = one_period(simulated, s, n, action); data = together(data and {k: data[k] for k in d}, d)
            def extra(states, a): own, z = one_period(simulated, c_(data['s'][states], f32), np.ones(len(a), dtype=i64), a); return dict(own=own, z=z)
        def ready():
            if o.version != 'theorem2': data['y'] = next_values(v, data['n'], data['own'], data['z'], pool, draw(rng)); data['w'] = c_(np.repeat(state_weights(data['y'], data['n']), data['n']), f32)
            return data
        later = dict(groups, y=next_values(v, groups['n'], groups['cost'], groups['z'], pool, draw(rng), DRAWS), w=c_(groups['w'] / groups['w'].mean(), f32)) if o.version == 'one' else None; steps = max(500, int(o.epochs * len(data['n']) / BATCH)); t3 = time.time()
        network, more = fit(rejected or policy if o.version == 'two' else value, steps, 3e-3, rng, ready(), later); text.append(more); added = []
        for k in range(ROUNDS): data = {k_: q for k_, q in data.items() if o.version == 'theorem2' or k_ not in ('y', 'w')}; data, share = joined(data, network, extra); added.append(f'{share:.1%}'); network, more = fit(network, steps, 3e-3 if k + 1 < ROUNDS else 1e-3, rng, ready(), later)
        t4 = time.time(); candidate = network.simulated(); costs, ended = costs_of(candidate, *held); change = costs - base; update = change.mean() + half(change) < 0; spent += time.time() - t0
        print(f'iteration {b} ({amount} units): {len(data["n"])} states, {len(data["action"]) / len(data["n"]):.1f} actions, {len(groups["n"])} later periods; paths and rollouts {t1 - t0:.0f} s, V {t2 - t1:.0f} s, advantages {t3 - t2:.0f} s, fit {t4 - t3:.0f} s\n   V: ' + '\n   '.join(text) + f' | joined {" ".join(added)} | {more}\n   held-out {base.mean():,.0f} {change.mean():+,.0f} +- {half(change):,.0f}, period ended early {ended:.2%}; {"update" if update else "no update"}; {spent / 60:.1f} min', flush=True)
        if update: policy, simulated, base, rejected, data, groups, amount = network, candidate, costs, None, None, None, 0
        else: rejected, unit = network, unit + 1
        if o.version == 'one': value = network; value.fresh = False
        policies.append(policy.raw()); same.append(not update); log.append((base.mean(), spent)); W, bias, out, lin, end, end_linear = (np.stack(q) for q in zip(*policies))
        np.savez(results + '.part.npz', W=W, b=bias, out=out, lin=lin, end=end, end_linear=c_(end_linear, f32), same=np.array(same), log=np.array(log), days=DAYS, waiting=waiting.reshape(-1), overtime=overtime_cost[:H], postponing=postponing, regular=env.regular_capacity, overtime_capacity=env.overtime_capacity); os.replace(results + '.part.npz', results + '.npz')
        pickle.dump((policy.parameters, value.parameters, rejected and rejected.parameters, policy.center, policy.spread, value.center, value.spread, unit, b, spent), open(results + '.pkl', 'wb'))
DAYS = np.zeros((A, H), dtype=f32)      # slots by day of every booking
for a in range(A):
    for e in range(entries[a % I]): DAYS[a, a // I + offsets[a % I, e]] += slots[a % I, e] if a // I + offsets[a % I, e] < H else 0
if __name__ == '__main__': o = parser.parse_known_args()[0]; lib.set_threads(o.threads); main(o)
