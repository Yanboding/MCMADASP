import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis.common import RESULTS_ROOT  # noqa: E402
from analysis.figures import preliminary_policy_cost as fig  # noqa: E402


def _costs():
    """ALP costs of four scenarios (average 25) and the costs of a run of five iterations on the same scenarios."""
    alp = np.array([10.0, 20.0, 30.0, 40.0])
    run = np.array([[40.0, 60.0, 80.0, 100.0],    # average 70
                    [10.0, 20.0, 30.0, 36.0],     # 24, below ALP
                    [12.0, 22.0, 32.0, 38.0],     # 26, above ALP again: a rise of 2
                    [9.0, 19.0, 29.0, 39.0],      # 24
                    [8.0, 18.0, 27.0, 35.0]])     # 22
    return alp, run


def _write(folder, alp, without, with_control_variate, names=('b0x', 's45one')):
    np.savez(os.path.join(folder, 'alp.npz'), path=alp)
    np.savez(os.path.join(folder, f'{names[0]}.costs.npz'), policy=without)
    np.savez(os.path.join(folder, f'{names[1]}.costs.npz'), policy=with_control_variate)


# ---------- numbers ----------

def test_half_width_is_that_of_the_95_percent_interval_of_the_average_over_the_scenarios():
    costs = np.array([[1.0, 2.0, 3.0, 4.0], [2.0, 2.0, 2.0, 2.0]])
    expected = 1.959964 * np.std([1.0, 2.0, 3.0, 4.0], ddof=1) / 2.0
    np.testing.assert_allclose(fig.half_width(costs), [expected, 0.0])


def test_summary_compares_a_run_with_alp_scenario_by_scenario():
    alp, run = _costs()
    summary = fig.run_summary(run, alp)
    assert summary['iterations'] == 5
    assert summary['first'] == pytest.approx(70.0)
    assert summary['last'] == pytest.approx(22.0)
    assert summary['last_half_width'] == pytest.approx(fig.half_width(run[-1]))
    assert summary['minus_alp'] == pytest.approx(-3.0)
    assert summary['minus_alp_half_width'] == pytest.approx(fig.half_width(run[-1] - alp))
    assert summary['relative_to_alp'] == pytest.approx(-3.0 / 25.0)
    assert summary['below_alp_from'] == 4          # iteration 2 is below ALP, but iteration 3 is above again
    assert summary['largest_rise'] == pytest.approx(2.0)
    assert summary['largest_rise_iteration'] == 3


def test_interval_below_alp_needs_the_whole_interval_below_that_of_alp():
    alp = np.array([100.0, 102.0, 98.0, 100.0])
    run = np.array([[200.0, 210.0, 190.0, 200.0],
                    [99.0, 101.0, 97.0, 99.0],     # average below ALP, the two intervals overlap
                    [90.0, 91.0, 89.0, 90.0]])     # interval below that of ALP
    summary = fig.run_summary(run, alp)
    assert summary['below_alp_from'] == 2
    assert summary['interval_below_alp_from'] == 3


def test_a_run_that_ends_above_alp_is_never_below():
    alp, run = _costs()
    summary = fig.run_summary(run + 10.0, alp)
    assert summary['below_alp_from'] is None
    assert summary['interval_below_alp_from'] is None


# ---------- reading the results ----------

def test_load_costs_reads_alp_and_the_two_runs(tmp_path):
    alp, run = _costs()
    _write(tmp_path, alp, run + 5.0, run)
    data = fig.load_costs(str(tmp_path))
    np.testing.assert_array_equal(data['alp'], alp)
    np.testing.assert_array_equal(data['without'], run + 5.0)
    np.testing.assert_array_equal(data['with'], run)


def test_load_costs_takes_other_run_names(tmp_path):
    alp, run = _costs()
    _write(tmp_path, alp, run + 5.0, run, names=('plain', 'two_parts'))
    data = fig.load_costs(str(tmp_path), without_run='plain', with_run='two_parts')
    np.testing.assert_array_equal(data['with'], run)


def test_load_costs_refuses_runs_on_another_number_of_scenarios(tmp_path):
    alp, run = _costs()
    _write(tmp_path, alp[:3], run + 5.0, run)
    with pytest.raises(ValueError, match='scenarios'):
        fig.load_costs(str(tmp_path))


# ---------- figure ----------

def test_figure_draws_the_three_lines_on_a_log_scale_with_the_control_variate_labels():
    alp, run = _costs()
    figure = fig.draw({'alp': alp, 'without': run + 5.0, 'with': run})
    ax = figure.axes[0]
    assert ax.get_yscale() == 'log'
    assert [text.get_text() for text in ax.get_legend().get_texts()] == [
        'PPO without the control variate', 'PPO with the control variate', 'ALP policy']
    lines = {line.get_label(): line for line in ax.get_lines()}
    np.testing.assert_allclose(lines['PPO with the control variate'].get_xdata(), [1, 2, 3, 4, 5])
    np.testing.assert_allclose(lines['PPO with the control variate'].get_ydata(), run.mean(axis=1))
    np.testing.assert_allclose(lines['PPO without the control variate'].get_ydata(), (run + 5.0).mean(axis=1))
    np.testing.assert_allclose(lines['ALP policy'].get_ydata(), [25.0, 25.0])


def test_figure_labels_the_end_of_each_line_with_its_value_and_half_width():
    alp, run = _costs()
    figure = fig.draw({'alp': alp, 'without': run + 5.0, 'with': run})
    labels = {text.get_text() for text in figure.axes[0].texts}
    assert labels == {f'22 ± {fig.half_width(run[-1]):,.0f}', f'27 ± {fig.half_width(run[-1]):,.0f}',
                      f'25 ± {fig.half_width(alp):,.0f}'}


def test_plot_figure_writes_the_file(tmp_path):
    alp, run = _costs()
    path = fig.plot_figure({'alp': alp, 'without': run + 5.0, 'with': run}, str(tmp_path / 'figure.svg'))
    assert path == str(tmp_path / 'figure.svg')
    with open(path) as handle:
        assert '<svg' in handle.read()


# ---------- command line ----------

def test_main_writes_svg_and_pdf_and_prints_the_numbers(tmp_path, capsys):
    alp, run = _costs()
    results, out = tmp_path / 'results', tmp_path / 'out'
    results.mkdir()
    _write(results, alp, run + 5.0, run)
    fig.main(['--results-dir', str(results), '--out-dir', str(out)])
    assert (out / 'preliminary_policy_cost_log.svg').stat().st_size > 0
    assert (out / 'preliminary_policy_cost_log.pdf').stat().st_size > 0
    printed = capsys.readouterr().out
    assert 'ALP policy: 25 +- ' in printed
    assert 'PPO with the control variate: 70 at iteration 1; 22 +- ' in printed
    assert 'below the ALP policy in every iteration from 4 on' in printed
    assert 'PPO without the control variate: 75 at iteration 1; 27 +- ' in printed
    assert 'not below the ALP policy at iteration 5' in printed


def test_main_refuses_an_output_folder_inside_the_results_tree():
    with pytest.raises(SystemExit):
        fig.main(['--out-dir', os.path.join(RESULTS_ROOT, 'anything')])


# ---------- the runs of November 2026 (the results are not in git) ----------

needs_results = pytest.mark.skipif(
    not os.path.exists(os.path.join(fig.DEFAULT_RESULTS_DIR, f'{fig.WITH_RUN}.costs.npz')),
    reason='results are not in git; needs fixed_scenarios_20261118')


@needs_results
def test_numbers_of_the_runs_on_the_fixed_scenarios_of_november_2026():
    data = fig.load_costs(fig.DEFAULT_RESULTS_DIR)
    assert data['alp'].shape == (1024,)
    assert data['without'].shape == data['with'].shape == (100, 1024)
    assert (round(data['alp'].mean()), round(float(fig.half_width(data['alp'])))) == (22858, 1031)
    without = fig.run_summary(data['without'], data['alp'])
    with_control_variate = fig.run_summary(data['with'], data['alp'])
    assert (round(without['first']), round(with_control_variate['first'])) == (386665, 386665)
    assert (round(without['last']), round(without['last_half_width'])) == (27305, 1504)
    assert (round(with_control_variate['last']), round(with_control_variate['last_half_width'])) == (18874, 860)
    assert (round(with_control_variate['minus_alp']), round(with_control_variate['minus_alp_half_width'])) == (-3984, 214)
    assert round(100 * with_control_variate['relative_to_alp'], 1) == -17.4
    assert without['below_alp_from'] is None
    assert (with_control_variate['below_alp_from'], with_control_variate['interval_below_alp_from']) == (32, 44)
    assert (round(without['largest_rise']), round(with_control_variate['largest_rise'])) == (7607, 61)
