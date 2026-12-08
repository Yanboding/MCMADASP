"""Three panels of the all-states figure (cs_all_states) for the slides: the panels that show the two rules of the
key observation of the case study.

usage: python -m analysis.figures.cs_key_observation [--results-dir DIR] [--out-dir DIR] [--refresh] [--source-dat FILE]

Rule 1, spread treatments with few sessions across the booking days within their target: five-day target
treatments when less than 60% of the capacity in the booking window is booked.
Rule 2, let the treatments that need the most slots wait beyond their target: ten-day target treatments and urgent
treatments when at least 69% is booked.
The counts, the cut points and the drawing of a panel are those of cs_all_states and cs_matched_states. Every panel
has its own y axis and, below it, the legend of its types and their numbers of sessions.
"""
import argparse
import os

from analysis.common import CACHE_DIR, DEFAULT_OUT_DIR, DEFAULT_RESULTS_DIR, check_out_dir
from analysis.figures import cs_all_states as allfig
from analysis.figures import cs_matched_states as fig

FILE_NAME = 'cs_key_observation_waiting_time_by_type_sessions.svg'
PANELS = (('five', 'low'), ('ten', 'high'), ('urgent', 'high'))   # (class, group of periods), left to right
TAGS = ('Rule 1.', 'Rule 2.', 'Rule 2.')                           # set in bold before the title of the group
FIGSIZE = (7.3, 2.75)            # inches; the text has the sizes of the nine-panel figure
HEADER_PAD, LEGEND_DROP = 4.0, 28.0   # points from the axes up to the header and down to the legend of the types


def headers(cutoffs, panels, tags):
    """(text, first panel, last panel) for every run of neighbouring panels with the same tag and group."""
    titles = fig.group_titles(cutoffs)
    runs = []
    for k, (_, g) in enumerate(panels):
        text = titles[g] if tags is None else r'$\mathbf{%s}$ %s' % (tags[k].replace(' ', r'\ '), titles[g])
        if runs and runs[-1][0] == text:
            runs[-1][2] = k
        else:
            runs.append([text, k, k])
    return [tuple(run) for run in runs]


def _build(table, spec, cutoffs, panels, tags, figsize):
    """The figure, drawn with the rc parameters that are active."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.transforms import ScaledTranslation

    hm = fig.handler_map()
    figure, axes = plt.subplots(1, len(panels), figsize=figsize, layout='constrained', squeeze=False)
    axes = axes[0]
    figure.get_layout_engine().set(w_pad=2 / 72, h_pad=2 / 72, wspace=0.03)
    for ax, (c, g) in zip(axes, panels):
        fig.draw_panel(ax, table, spec, g, c)
        ax.set_ylabel(fig.CLASS_TITLES[c])
        ax.set_title(' ', pad=HEADER_PAD)          # keeps the room of the header above the axes
        hs, labels = fig.class_handles(spec, c)
        below = ax.transAxes + ScaledTranslation(0, -LEGEND_DROP / 72, figure.dpi_scale_trans)
        ax.legend(hs, labels, loc='upper center', bbox_to_anchor=(0.5, 0.0), bbox_transform=below, ncol=1,
                  handler_map=hm, handlelength=1.5, fontsize=7.8, handletextpad=0.45, labelspacing=0.3,
                  frameon=False, borderaxespad=0.0, borderpad=0.15)
    target = Line2D([], [], color=fig.MUTED, linewidth=0.8, linestyle=(0, (3, 2)))
    figure.legend(fig.policy_handles() + [target],
                  ['ALP policy', 'ALP-based penalized hindsight policy', 'Waiting-time target'],
                  loc='outside upper center', ncol=3, frameon=False, handler_map=hm, handlelength=2.6, columnspacing=2.0)
    figure.draw_without_rendering()
    figure.set_layout_engine('none')               # the axes stay where the layout has put them
    for text, first, last in headers(cutoffs, panels, tags):
        p0, p1 = axes[first].get_position(), axes[last].get_position()
        figure.text((p0.x0 + p1.x1) / 2, p0.y1 + HEADER_PAD / 72 / figsize[1], text, ha='center', va='bottom')
    return figure


def panels_figure(table, spec, cutoffs, panels=PANELS, tags=TAGS, figsize=FIGSIZE):
    """Figure with one panel for each (class, group) of panels, from a table of all_states_table."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with plt.rc_context(fig.rc_params()):
        return _build(table, spec, cutoffs, panels, tags, figsize)


def plot_panels(table, spec, cutoffs, out_path, panels=PANELS, tags=TAGS, figsize=FIGSIZE, dpi=300):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with plt.rc_context(fig.rc_params()):
        figure = _build(table, spec, cutoffs, panels, tags, figsize)
        metadata = {'Date': None} if out_path.endswith('.svg') else None
        figure.savefig(out_path, dpi=dpi, facecolor='white', metadata=metadata)
        plt.close(figure)
    return out_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--results-dir', default=DEFAULT_RESULTS_DIR)
    parser.add_argument('--out-dir', default=DEFAULT_OUT_DIR)
    parser.add_argument('--source-dat', default=allfig.DEFAULT_SOURCE_DAT)
    parser.add_argument('--refresh', action='store_true', help='replay the jsonl records again')
    args = parser.parse_args(argv)
    try:
        out_dir = check_out_dir(args.out_dir)
    except ValueError as error:
        parser.error(str(error))

    from experiments import get_config_by_type
    env = get_config_by_type('ejor').env
    data, source = allfig.load_data(args.results_dir, refresh=args.refresh, source_dat=args.source_dat)
    capacity = env.booking_window_size * (env.regular_capacity + env.overtime_capacity)
    table, _ = allfig.all_states_table(data['counts'], allfig.CUTOFFS, capacity)
    spec = fig.type_spec(env)
    os.makedirs(out_dir, exist_ok=True)
    path = plot_panels(table, spec, allfig.CUTOFFS, os.path.join(out_dir, FILE_NAME))
    print('font:', fig.font_name())
    print('cache:', 'used' if source == 'cache' else 'built', os.path.join(args.results_dir, CACHE_DIR, allfig.CACHE_FILE))
    titles = fig.group_titles(allfig.CUTOFFS)
    for c, g in PANELS:
        bars = {p: fig.shares(table, g, p, spec['classes'][c], fig.BINS[c], spec['level']).sum(1) for _, p in fig.POLICIES}
        print(f'{c}, {titles[g]} |', ' '.join(f'{a:.0f} {b:.0f}' for a, b in zip(bars['ALP'], bars['PH'])))
    print('saved', path)


if __name__ == '__main__':
    main()
