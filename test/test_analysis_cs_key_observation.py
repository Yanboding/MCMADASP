import os
import pickle
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis.figures import cs_all_states as allfig  # noqa: E402
from analysis.figures import cs_key_observation as keyfig  # noqa: E402
from analysis.figures import cs_matched_states as fig  # noqa: E402
from experiments import get_config_by_type  # noqa: E402

CUTOFFS = (60, 69)


@pytest.fixture(scope='module')
def env():
    return get_config_by_type('ejor').env


@pytest.fixture(scope='module')
def spec(env):
    return fig.type_spec(env)


def _empty_table(env):
    return {(g, p, t): {'n_states': 1, 'd': np.zeros(env.booking_window_size), 'left': 0.0}
            for g in fig.GROUPS for _, p in fig.POLICIES for t in range(1, env.num_types + 1)}


@pytest.fixture()
def table(env):
    """Ten waiting five-day target treatments in the low group under each policy; ALP leaves two on the waitlist.
    Every other class and group has one waiting treatment of its first type, booked on booking day 1."""
    t = _empty_table(env)
    for g in fig.GROUPS:
        for _, p in fig.POLICIES:
            for first_type in (1, 4, 7):
                t[(g, p, first_type)]['d'][0] = 1
    for p in ('ALP', 'PH'):
        t[('low', p, 7)]['d'][0] = 0
    t[('low', 'ALP', 7)]['d'][[0, 4]] = 3, 1        # type 7, one session: 3 on booking day 1, 1 on booking day 5
    t[('low', 'ALP', 7)]['left'] = 2.0
    t[('low', 'ALP', 14)]['d'][2] = 4               # type 14, 35 sessions: 4 on booking day 3
    t[('low', 'PH', 9)]['d'][1] = 10                # type 9, 10 sessions: 10 on booking day 2
    return t


def _bar_totals(ax):
    """Height of the stacked bar at each x position, in the order of the positions."""
    totals = {}
    for patch in ax.patches:
        centre = round(patch.get_x() + patch.get_width() / 2, 3)
        totals[centre] = totals.get(centre, 0.0) + patch.get_height()
    return [totals[x] for x in sorted(totals)]


# ---------- parts shared with the nine-panel figure ----------

def test_row_titles_of_the_nine_panel_figure_are_the_class_titles_with_a_letter():
    assert fig.CLASS_TITLES == {'urgent': 'Urgent\ntreatments (%)', 'five': 'Five-day target\ntreatments (%)',
                                'ten': 'Ten-day target\ntreatments (%)'}
    assert fig.ROW_TITLES == {'urgent': '(a) Urgent\ntreatments (%)', 'five': '(b) Five-day target\ntreatments (%)',
                              'ten': '(c) Ten-day target\ntreatments (%)'}


def test_group_titles_come_from_the_cut_points():
    assert fig.group_titles(CUTOFFS) == {'low': 'Less than 60% booked', 'mid': '60% to 69% booked',
                                         'high': 'At least 69% booked'}


def test_draw_panel_draws_the_shares_the_bins_and_the_target_line(table, spec):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure, ax = plt.subplots()
    fig.draw_panel(ax, table, spec, 'low', 'five')
    # ALP and PH bars alternate along the five bins
    np.testing.assert_allclose(_bar_totals(ax), [30, 0, 40, 100, 10, 0, 0, 0, 0, 0], atol=1e-9)
    assert [label.get_text() for label in ax.get_xticklabels()] == ['[0, 1)', '[1, 4)', '[4, 5)', '[5, 10)', '[10, 20)']
    assert ax.get_ylim() == (0, 112)
    (target,) = ax.lines
    assert list(target.get_xdata()) == [2.5, 2.5]     # three bins lie within the five-day target
    plt.close(figure)


# ---------- the three panels ----------

def test_panels_are_the_three_that_show_the_two_rules():
    assert keyfig.PANELS == (('five', 'low'), ('ten', 'high'), ('urgent', 'high'))
    assert keyfig.TAGS == ('Rule 1.', 'Rule 2.', 'Rule 2.')
    assert keyfig.FILE_NAME == 'cs_key_observation_waiting_time_by_type_sessions.svg'
    assert keyfig.FILE_NAME not in (allfig.FILE_NAME, fig.FILE_NAME)


def test_figure_has_one_panel_per_class_and_group_with_its_own_axis_title(table, spec):
    figure = keyfig.panels_figure(table, spec, CUTOFFS)
    assert len(figure.axes) == 3
    assert [ax.get_ylabel() for ax in figure.axes] == ['Five-day target\ntreatments (%)',
                                                       'Ten-day target\ntreatments (%)', 'Urgent\ntreatments (%)']
    assert all(ax.get_xlabel() == 'Waiting time (days)' for ax in figure.axes)
    np.testing.assert_allclose(_bar_totals(figure.axes[0]), [30, 0, 40, 100, 10, 0, 0, 0, 0, 0], atol=1e-9)
    np.testing.assert_allclose(_bar_totals(figure.axes[1]), [100, 100, 0, 0, 0, 0, 0, 0], atol=1e-9)
    np.testing.assert_allclose(_bar_totals(figure.axes[2]), [100, 100, 0, 0, 0, 0, 0, 0], atol=1e-9)


def test_every_panel_has_the_legend_of_its_types_and_sessions(table, spec):
    figure = keyfig.panels_figure(table, spec, CUTOFFS)
    labels = [[text.get_text() for text in ax.get_legend().get_texts()] for ax in figure.axes]
    assert labels == [['Types 7, 8, 10, 12 (1–5 sessions)', 'Types 9, 11, 13 (10–20 sessions)', 'Type 14 (35 sessions)'],
                      ['Types 4–6 (16–20 sessions)', 'Types 15–18 (33–37 sessions)'],
                      ['Types 1–3 (1–5 sessions)']]


def test_figure_legend_names_the_policies_and_the_target_line(table, spec):
    figure = keyfig.panels_figure(table, spec, CUTOFFS)
    (legend,) = figure.legends
    assert [text.get_text() for text in legend.get_texts()] == ['ALP policy', 'ALP-based penalized hindsight policy',
                                                                'Waiting-time target']


def test_headers_give_the_rule_and_the_group_once_per_run_of_panels(table, spec):
    figure = keyfig.panels_figure(table, spec, CUTOFFS)
    headers = sorted(figure.texts, key=lambda text: text.get_position()[0])
    assert [text.get_text() for text in headers] == [r'$\mathbf{Rule\ 1.}$ Less than 60% booked',
                                                     r'$\mathbf{Rule\ 2.}$ At least 69% booked']
    figure.draw_without_rendering()
    boxes = [ax.get_position() for ax in figure.axes]
    assert headers[0].get_position()[0] == pytest.approx((boxes[0].x0 + boxes[0].x1) / 2)
    assert headers[1].get_position()[0] == pytest.approx((boxes[1].x0 + boxes[2].x1) / 2)
    # the three axes have the same size and stand on the same line
    assert [round(b.width, 4) for b in boxes] == [round(boxes[0].width, 4)] * 3
    assert [round(b.y0, 4) for b in boxes] == [round(boxes[0].y0, 4)] * 3
    assert [round(b.y1, 4) for b in boxes] == [round(boxes[0].y1, 4)] * 3


def test_other_panels_and_tags_can_be_drawn(table, spec):
    figure = keyfig.panels_figure(table, spec, CUTOFFS, panels=(('urgent', 'mid'), ('five', 'mid')), tags=None)
    assert [ax.get_ylabel() for ax in figure.axes] == ['Urgent\ntreatments (%)', 'Five-day target\ntreatments (%)']
    assert [text.get_text() for text in figure.texts] == ['60% to 69% booked']


def test_plot_panels_saves_an_svg_with_the_text_as_paths(table, spec, tmp_path):
    path = keyfig.plot_panels(table, spec, CUTOFFS, str(tmp_path / keyfig.FILE_NAME))
    assert os.listdir(tmp_path) == [keyfig.FILE_NAME]
    with open(path) as handle:
        svg = handle.read()
    assert svg.lstrip().startswith('<?xml') and '<text' not in svg


def test_output_directory_inside_the_results_tree_is_refused():
    target = os.path.join(fig.REPO_ROOT, 'experiments', 'results', 'no_such_folder_for_the_figure_test')
    assert not os.path.exists(target)
    with pytest.raises(SystemExit):
        keyfig.main(['--out-dir', target, '--results-dir', os.path.join(fig.REPO_ROOT, 'no_such_results_folder')])
    assert not os.path.exists(target)


# ---------- the real results ----------

def _real_cache_is_current():
    path = os.path.join(fig.DEFAULT_RESULTS_DIR, fig.CACHE_DIR, allfig.CACHE_FILE)
    if not os.path.exists(path):
        return False
    with open(path, 'rb') as handle:
        return pickle.load(handle).get('version') == allfig.CACHE_VERSION


needs_cache = pytest.mark.skipif(not _real_cache_is_current(), reason='results are not in git; needs a current cache')


@needs_cache
def test_the_three_panels_show_the_bars_of_the_nine_panel_figure(env, spec):
    data, source = allfig.load_data(fig.DEFAULT_RESULTS_DIR)
    assert source == 'cache'
    capacity = env.booking_window_size * (env.regular_capacity + env.overtime_capacity)
    real_table, _ = allfig.all_states_table(data['counts'], allfig.CUTOFFS, capacity)
    figure = keyfig.panels_figure(real_table, spec, allfig.CUTOFFS)
    expected = [  # ALP and PH bars alternate along the bins, percentages of the waiting treatments
        [67.8, 34.1, 0.0, 44.1, 32.2, 21.7, 0.0, 0.0, 0.0, 0.0],      # five-day target, less than 60% booked
        [0.2, 0.0, 0.0, 0.0, 79.6, 70.5, 20.2, 29.5],                 # ten-day target, at least 69% booked
        [18.6, 68.0, 24.4, 29.2, 40.9, 2.3, 12.3, 0.5],               # urgent, at least 69% booked
    ]
    for ax, want in zip(figure.axes, expected):
        np.testing.assert_allclose(_bar_totals(ax), want, atol=0.15)
