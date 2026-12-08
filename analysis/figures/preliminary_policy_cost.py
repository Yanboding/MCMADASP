"""Figure fig:preliminary_policy_cost: policy cost estimate in each PPO iteration on the fixed training scenarios,
without and with the control variate, and the ALP policy on the same scenarios.

usage: python -m analysis.figures.preliminary_policy_cost [--results-dir DIR] [--out-dir DIR]
                                                          [--without RUN] [--with RUN]

The results folder holds alp.npz ('path': the policy-path cost of the ALP policy on every scenario) and, for each
of the two runs, <run>.costs.npz ('policy': the policy-path cost of every scenario in every iteration, iterations
by scenarios). The three use the same scenarios in the same order, so a run is compared with the ALP policy
scenario by scenario. Every band and every +- is the 95% confidence interval of the average over the scenarios.
Nothing is written in the results tree. The numbers of the figure are printed.
"""
import argparse
import os

import numpy as np

from analysis.common import DEFAULT_OUT_DIR, RESULTS_ROOT, check_out_dir
from analysis.figures.cs_matched_states import font_name

FILE_STEM = 'preliminary_policy_cost_log'
FORMATS = ('svg', 'pdf')
DEFAULT_RESULTS_DIR = os.path.join(RESULTS_ROOT, 'atomic_ppo_penalty_toy_20261123', 'fixed_scenarios_20261118')
WITHOUT_RUN, WITH_RUN = 'b0x', 's45one'
LABELS = {'without': 'PPO without the control variate', 'with': 'PPO with the control variate', 'alp': 'ALP policy'}

INK, MUTED, GRID, AXIS = '#0b0b0b', '#52514e', '#e1e0d9', '#898781'
COLORS = {'without': '#eb6834', 'with': '#2a78d6'}
Y_TICKS = (20000, 30000, 50000, 100000, 200000, 400000)
LABEL_GAP = 11.0  # smallest distance in points between two labels at the ends of the lines


def half_width(costs):
    """Half-width of the 95% confidence interval of the average over the scenarios (last axis)."""
    costs = np.asarray(costs, dtype=float)
    return 1.959964 * costs.std(axis=-1, ddof=1) / np.sqrt(costs.shape[-1])


def load_costs(results_dir, without_run=WITHOUT_RUN, with_run=WITH_RUN):
    """Return {'alp': costs by scenario, 'without' and 'with': costs by iteration and scenario}."""
    alp = np.asarray(np.load(os.path.join(results_dir, 'alp.npz'))['path'], dtype=float)
    data = {'alp': alp}
    for key, run in (('without', without_run), ('with', with_run)):
        costs = np.asarray(np.load(os.path.join(results_dir, f'{run}.costs.npz'))['policy'], dtype=float)
        if costs.ndim != 2 or costs.shape[1] != alp.shape[0]:
            raise ValueError(f'{run}.costs.npz has costs of shape {costs.shape}, but alp.npz has {alp.shape[0]} scenarios')
        data[key] = costs
    return data


def _holds_from(holds):
    """First iteration, counted from 1, from which `holds` is true in every iteration; None if the last is false."""
    false = np.flatnonzero(~np.asarray(holds, dtype=bool))
    start = 0 if len(false) == 0 else int(false[-1]) + 1
    return None if start >= len(holds) else start + 1


def run_summary(costs, alp):
    """Numbers of one run: its policy cost estimates and their comparison with the ALP policy on the same scenarios."""
    costs, alp = np.asarray(costs, dtype=float), np.asarray(alp, dtype=float)
    averages, halves = costs.mean(axis=1), half_width(costs)
    alp_average, alp_half = alp.mean(), half_width(alp)
    difference = costs[-1] - alp
    rises = np.diff(averages)
    return {
        'iterations': len(averages),
        'first': float(averages[0]),
        'last': float(averages[-1]),
        'last_half_width': float(halves[-1]),
        'minus_alp': float(difference.mean()),
        'minus_alp_half_width': float(half_width(difference)),
        'relative_to_alp': float(difference.mean() / alp_average),
        'below_alp_from': _holds_from(averages < alp_average),
        'interval_below_alp_from': _holds_from(averages + halves < alp_average - alp_half),
        'largest_rise': float(rises.max()) if len(rises) else 0.0,
        'largest_rise_iteration': int(rises.argmax()) + 2 if len(rises) else None,
    }


def summary_lines(data):
    alp = data['alp']
    lines = [f"{LABELS['alp']}: {alp.mean():,.0f} +- {half_width(alp):,.0f}"]
    for key in ('without', 'with'):
        numbers = run_summary(data[key], alp)
        last = numbers['iterations']
        parts = [f"{numbers['first']:,.0f} at iteration 1",
                 f"{numbers['last']:,.0f} +- {numbers['last_half_width']:,.0f} at iteration {last}",
                 f"minus ALP {numbers['minus_alp']:+,.0f} +- {numbers['minus_alp_half_width']:,.0f} "
                 f"({100 * numbers['relative_to_alp']:+.1f}%)"]
        if numbers['below_alp_from'] is None:
            parts.append(f'not below the ALP policy at iteration {last}')
        else:
            parts.append(f"below the ALP policy in every iteration from {numbers['below_alp_from']} on")
            if numbers['interval_below_alp_from'] is not None:
                parts.append(f"interval below that of the ALP policy from {numbers['interval_below_alp_from']} on")
        if numbers['largest_rise_iteration'] is not None:
            parts.append(f"largest rise {numbers['largest_rise']:,.0f} at iteration {numbers['largest_rise_iteration']}")
        lines.append(f'{LABELS[key]}: ' + '; '.join(parts))
    return lines


def _label_shifts(values, bottom, top, height_points):
    """Vertical shifts in points that keep the labels at the ends of the lines at least LABEL_GAP apart."""
    order = np.argsort(values)
    points = np.log10(np.asarray(values, dtype=float)[order] / bottom) / np.log10(top / bottom) * height_points
    shifts = np.zeros(len(values))
    for _ in range(200):  # moving one pair apart can bring the next pair too close
        for lower in range(len(values) - 1):
            gap = points[lower + 1] + shifts[lower + 1] - points[lower] - shifts[lower]
            if gap < LABEL_GAP - 1e-6:
                shifts[lower] -= (LABEL_GAP - gap) / 2
                shifts[lower + 1] += (LABEL_GAP - gap) / 2
    result = np.zeros(len(values))
    result[order] = shifts
    return result


def draw(data, bottom=15000.0, top=450000.0):
    """Return the figure: the two runs and the ALP policy with their confidence bands, policy cost on a log scale."""
    from matplotlib.figure import Figure
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    alp = np.asarray(data['alp'], dtype=float)
    alp_average, alp_half = float(alp.mean()), float(half_width(alp))
    figure = Figure(figsize=(6.5, 3.5))
    ax = figure.subplots()
    ends = []
    for key, zorder in (('without', 3), ('with', 4)):
        costs = np.asarray(data[key], dtype=float)
        averages, halves = costs.mean(axis=1), half_width(costs)
        iterations = np.arange(1, len(averages) + 1)
        ax.fill_between(iterations, averages - halves, averages + halves, color=COLORS[key], alpha=0.20, linewidth=0,
                        zorder=1)
        ax.plot(iterations, averages, color=COLORS[key], linewidth=1.8, solid_capstyle='round', label=LABELS[key],
                zorder=zorder)
        ends.append((float(averages[-1]), float(halves[-1]), len(averages)))
    last = max(end[2] for end in ends)
    ax.axhspan(alp_average - alp_half, alp_average + alp_half, color=INK, alpha=0.10, linewidth=0, zorder=1)
    ax.axhline(alp_average, color=INK, linewidth=1.1, linestyle=(0, (5, 3)), label=LABELS['alp'], zorder=2)
    ends.append((alp_average, alp_half, last))

    left, right, bottom_edge, top_edge = 0.115, 0.845, 0.14, 0.97
    shifts = _label_shifts([end[0] for end in ends], bottom, top, 3.5 * 72 * (top_edge - bottom_edge))
    for (value, half, iteration), shift in zip(ends, shifts):
        ax.annotate(f'{value:,.0f} ± {half:,.0f}', xy=(iteration, value), xytext=(5, shift),
                    textcoords='offset points', va='center', ha='left', fontsize=9.5, color=INK, annotation_clip=False)

    ax.set_xlim(1, last)
    ax.set_yscale('log')
    ax.set_ylim(bottom, top)
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_locator(FixedLocator(Y_TICKS))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:,.0f}'))
    ax.xaxis.set_major_locator(FixedLocator([1] + list(range(10, last + 1, 10))))
    ax.grid(axis='y', color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(colors=MUTED, labelsize=9.5, length=3, width=0.6, color=AXIS)
    ax.set_xlabel('Iteration', color=INK, fontsize=10)
    ax.set_ylabel('Policy cost estimate (log scale)', color=INK, fontsize=10)
    legend = ax.legend(loc='upper right', frameon=False, fontsize=9.5, handlelength=2.2, labelspacing=0.4,
                       borderaxespad=0.2)
    for text in legend.get_texts():
        text.set_color(INK)
    figure.subplots_adjust(left=left, right=right, top=top_edge, bottom=bottom_edge)
    return figure


def plot_figure(data, out_path, dpi=300):
    import matplotlib

    rc = {'font.family': [font_name()], 'mathtext.fontset': 'stix', 'svg.fonttype': 'path',
          'svg.hashsalt': 'preliminary_policy_cost', 'pdf.fonttype': 42, 'font.size': 10, 'axes.unicode_minus': False}
    with matplotlib.rc_context(rc):
        figure = draw(data)
        metadata = {'Date': None} if out_path.endswith('.svg') else None
        figure.savefig(out_path, dpi=dpi, facecolor='white', metadata=metadata)
    return out_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--results-dir', default=DEFAULT_RESULTS_DIR)
    parser.add_argument('--out-dir', default=DEFAULT_OUT_DIR)
    parser.add_argument('--without', dest='without_run', default=WITHOUT_RUN, help='run without the control variate')
    parser.add_argument('--with', dest='with_run', default=WITH_RUN, help='run with the control variate')
    args = parser.parse_args(argv)
    try:
        out_dir = check_out_dir(args.out_dir)
    except ValueError as error:
        parser.error(str(error))

    data = load_costs(args.results_dir, args.without_run, args.with_run)
    os.makedirs(out_dir, exist_ok=True)
    paths = [plot_figure(data, os.path.join(out_dir, f'{FILE_STEM}.{extension}')) for extension in FORMATS]
    print('font:', font_name())
    for line in summary_lines(data):
        print(line)
    for path in paths:
        print('saved', path)


if __name__ == '__main__':
    main()
