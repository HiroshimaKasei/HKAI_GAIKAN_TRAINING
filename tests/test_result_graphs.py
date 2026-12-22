"""Result graphs: the numbers behind them and the widgets that draw them."""

from __future__ import annotations

import math
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPoint, QSize
from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QApplication, QLabel

from app.core.result_charts import (
    area_under_curve,
    format_number,
    nice_ticks,
    outcome_counts,
    roc_points,
    score_histogram,
)
from app.models.prediction_result import PredictionResult
from app.models.training_run import TrainingRun
from app.ui.charts import BarComparisonChart, BarRow, OutcomeTiles, RocChart, ScoreHistogramChart
from app.ui.pages.results_page import ResultsPage
from app.ui.styles import DARK_THEME, LIGHT_THEME, theme_colors
from app.ui.window_chrome import THEME_PROPERTY


def _prediction(score: float, truth: str, threshold: float = 0.5, name: str = "") -> PredictionResult:
    return PredictionResult(
        source_path=name or f"C:/images/{truth}_{score}.png",
        predicted_label="NG" if score >= threshold else "OK",
        ground_truth_label=truth,
        anomaly_score=score,
        threshold=threshold,
    )


def _mixed_predictions() -> list[PredictionResult]:
    good = [_prediction(score, "OK") for score in (0.05, 0.10, 0.12, 0.20, 0.31, 0.62)]
    defect = [_prediction(score, "NG") for score in (0.41, 0.66, 0.70, 0.83, 0.95)]
    return good + defect


@pytest.fixture()
def application():
    app = QApplication.instance() or QApplication([])
    # Charts take their colours from the theme property, so no style sheet is applied here:
    # restyling the whole application would also restyle every window other tests left behind.
    previous = app.property(THEME_PROPERTY)
    app.setProperty(THEME_PROPERTY, DARK_THEME)
    yield app
    app.setProperty(THEME_PROPERTY, previous)


# --------------------------------------------------------------------- numbers


def test_outcome_counts_follow_ground_truth_and_decision() -> None:
    counts = outcome_counts(_mixed_predictions())

    assert (counts.good_passed, counts.false_alarms) == (5, 1)
    assert (counts.defects_detected, counts.defects_missed) == (4, 1)
    assert (counts.good_total, counts.defect_total, counts.total) == (6, 5, 11)
    assert outcome_counts([]).total == 0


def test_histogram_keeps_the_threshold_on_a_bin_edge_and_counts_every_image() -> None:
    predictions = _mixed_predictions()

    histogram = score_histogram(predictions, 0.5)

    assert histogram is not None
    assert any(math.isclose(edge, 0.5, abs_tol=1e-9) for edge in histogram.edges)
    assert len(histogram.edges) == histogram.bin_count + 1
    assert sum(histogram.good) == 6 and sum(histogram.defect) == 5
    edge_index = min(range(len(histogram.edges)), key=lambda index: abs(histogram.edges[index] - 0.5))
    # Left of the threshold are the images judged OK; right of it those judged NG.
    assert sum(histogram.good[:edge_index]) == 5 and sum(histogram.good[edge_index:]) == 1
    assert sum(histogram.defect[:edge_index]) == 1 and sum(histogram.defect[edge_index:]) == 4
    assert histogram.highest_count == max(*histogram.good, *histogram.defect)


def test_histogram_handles_identical_scores_missing_threshold_and_no_data() -> None:
    same = score_histogram([_prediction(0.3, "OK"), _prediction(0.3, "OK")], None)

    assert same is not None and sum(same.good) == 2 and same.threshold is None
    assert score_histogram([], 0.5) is None
    assert score_histogram([_prediction(float("nan"), "OK")], 0.5) is None
    far = score_histogram([_prediction(0.1, "OK"), _prediction(0.2, "OK")], 5.0)
    assert far is not None and far.edges[-1] >= 5.0 and sum(far.good) == 2


def test_roc_curve_matches_a_hand_computed_example() -> None:
    predictions = [
        _prediction(0.9, "NG"),
        _prediction(0.8, "NG"),
        _prediction(0.7, "OK"),
        _prediction(0.6, "NG"),
        _prediction(0.2, "OK"),
    ]

    points = roc_points(predictions)

    assert points == [(0.0, 0.0), (0.0, 1 / 3), (0.0, 2 / 3), (0.5, 2 / 3), (0.5, 1.0), (1.0, 1.0)]
    assert area_under_curve(points) == pytest.approx(5 / 6)
    # Tied scores move together, so the order of the stored predictions cannot change the curve.
    tied = [_prediction(0.5, "NG"), _prediction(0.5, "OK")]
    assert roc_points(tied) == roc_points(list(reversed(tied))) == [(0.0, 0.0), (1.0, 1.0)]
    assert area_under_curve(roc_points(tied)) == pytest.approx(0.5)


def test_roc_curve_is_not_drawn_without_both_classes() -> None:
    assert roc_points([_prediction(0.1, "OK"), _prediction(0.2, "OK")]) is None
    assert roc_points([_prediction(0.9, "NG")]) is None
    assert roc_points([]) is None


def test_axis_ticks_are_round_numbers_inside_the_range() -> None:
    assert nice_ticks(0, 10, 5) == [0, 2, 4, 6, 8, 10]
    ticks = nice_ticks(0.137, 0.861, 5)
    assert all(0.137 <= tick <= 0.861 for tick in ticks) and len(ticks) >= 3
    assert nice_ticks(3, 3) == [3]
    assert format_number(0.138051) == "0.1381"
    assert format_number(12.0) == "12"


# --------------------------------------------------------------------- widgets


def _render(widget, size: QSize = QSize(640, 360)) -> QImage:
    widget.resize(size)
    image = QImage(size, QImage.Format.Format_ARGB32)
    image.fill(QColor(theme_colors(DARK_THEME)["surface"]))
    widget.render(image, QPoint(0, 0))
    return image


def _has_color(image: QImage, color: str) -> bool:
    wanted = QColor(color).rgb()
    return any(image.pixel(x, y) == wanted for y in range(0, image.height(), 2) for x in range(0, image.width(), 2))


def test_histogram_chart_draws_both_series_and_explains_each_bar(application) -> None:
    chart = ScoreHistogramChart()
    chart.set_histogram(score_histogram(_mixed_predictions(), 0.5))
    colors = theme_colors(DARK_THEME)

    image = _render(chart)

    assert _has_color(image, colors["series_good"])
    assert _has_color(image, colors["series_ng"])
    plot = chart._plot_rect()
    first, last = chart.bin_at(plot.left() + 1), chart.bin_at(plot.right() - 1)
    assert first == 0 and last == chart.histogram().bin_count - 1
    assert chart.bin_at(plot.left() - 5) == -1
    tooltip = chart.tooltip_for_bin(first)
    assert "Anomaly score" in tooltip and "Good images" in tooltip and "Defect images" in tooltip
    chart.set_translator(lambda text: {"Good images": "正常画像"}.get(text, text))
    assert "正常画像" in chart.tooltip_for_bin(first)


def test_charts_follow_the_light_theme(application) -> None:
    chart = ScoreHistogramChart()
    chart.set_histogram(score_histogram(_mixed_predictions(), 0.5))
    application.setProperty(THEME_PROPERTY, LIGHT_THEME)
    light = theme_colors(LIGHT_THEME)

    image = _render(chart)

    assert _has_color(image, light["series_good"])
    assert not _has_color(image, theme_colors(DARK_THEME)["series_good"])


def test_empty_charts_say_why_instead_of_drawing_axes(application) -> None:
    histogram, roc, bars = ScoreHistogramChart(), RocChart(), BarComparisonChart()

    for chart in (histogram, roc, bars):
        assert chart.empty_message()
        _render(chart, QSize(400, 240))  # must not raise without data
    roc.set_curve(None, (0.1, 0.9))
    assert roc.points() == [] and roc.operating_point() is None


def test_bar_comparison_keeps_unmeasured_rows_visible(application) -> None:
    chart = BarComparisonChart()
    chart.set_rows(
        [BarRow("PaDiM", 0.9, "90%"), BarRow("PatchCore", None, "Not measured"), BarRow("SuperADD", 1.0, "100%")],
        maximum=1.0,
    )

    image = _render(chart, QSize(520, chart.height()))

    assert chart.height() == 3 * BarComparisonChart.ROW_HEIGHT + 8
    assert [row.label for row in chart.rows()] == ["PaDiM", "PatchCore", "SuperADD"]
    assert _has_color(image, theme_colors(DARK_THEME)["series_good"])


def test_outcome_tiles_mark_only_real_problems(application) -> None:
    tiles = OutcomeTiles()

    tiles.set_counts(outcome_counts(_mixed_predictions()))

    assert tiles.value_labels["good_passed"].text() == "5 / 6"
    assert tiles.value_labels["false_alarms"].text() == "1 / 6"
    assert tiles.value_labels["defects_detected"].text() == "4 / 5"
    assert tiles.value_labels["defects_missed"].text() == "1 / 5"
    assert all(tiles.symbol_labels[key].text() == "✕" for key in tiles.symbol_labels)

    clean = [_prediction(0.1, "OK"), _prediction(0.9, "NG")]
    tiles.set_counts(outcome_counts(clean))
    assert all(tiles.symbol_labels[key].text() == "✓" for key in tiles.symbol_labels)
    assert tiles.tiles["false_alarms"].property("state") == "ok"

    # Without defect images the defect tiles are empty, never "0 missed".
    only_good = outcome_counts([_prediction(0.1, "OK")])
    tiles.set_counts(only_good, defects_measured=False)
    assert tiles.value_labels["defects_missed"].text() == "-"
    assert tiles.symbol_labels["defects_missed"].text() == ""
    assert tiles.value_labels["good_passed"].text() == "1 / 1"


# ---------------------------------------------------------------- results page


def _run(predictions: list[PredictionResult], status: str = "PASS") -> TrainingRun:
    return TrainingRun(
        run_name="2026-01-01_00-00-00_padim",
        run_dir="C:/missing/run",
        model_name="padim",
        device="cpu",
        quality_status=status,
        metrics={"NG Tested": 5, "NG Detected": 4, "OK Tested": 6, "OK Correct": 5},
        predictions=predictions,
    )


def test_results_page_opens_on_graphs_built_from_the_stored_predictions(application) -> None:
    page = ResultsPage()

    assert page.result_tabs.tabText(0) == "Graphs"
    assert page.result_tabs.currentIndex() == 0
    assert page.score_chart.histogram() is None

    page.set_training_run(_run(_mixed_predictions()))

    histogram = page.score_chart.histogram()
    assert histogram is not None and histogram.threshold == 0.5
    assert sum(histogram.good) == 6 and sum(histogram.defect) == 5
    assert page.outcome_tiles.value_labels["defects_detected"].text() == "4 / 5"
    assert page.roc_chart.points()[0] == (0.0, 0.0) and page.roc_chart.points()[-1] == (1.0, 1.0)
    assert page.roc_chart.operating_point() == (pytest.approx(1 / 6), pytest.approx(4 / 5))
    assert page.roc_summary_label.text().startswith("AUROC 0.9")
    assert page.outcome_note_label.isHidden()

    page.clear_results()
    assert page.score_chart.histogram() is None and page.roc_chart.points() == []
    assert page.outcome_tiles.value_labels["good_passed"].text() == "-"


def test_results_graphs_do_not_invent_defect_evidence(application) -> None:
    page = ResultsPage()

    page.set_training_run(_run([_prediction(0.1, "OK"), _prediction(0.2, "OK")], status="NOT VERIFIED"))

    assert page.roc_chart.points() == []
    assert page.roc_summary_label.text() == ""
    assert not page.outcome_note_label.isHidden()
    assert "not measured" in page.outcome_note_label.text()
    assert page.outcome_tiles.value_labels["defects_detected"].text() == "-"
    assert sum(page.score_chart.histogram().defect) == 0


def test_tab_area_is_as_tall_as_the_shown_tab_only(application) -> None:
    """A long hidden tab must not stretch the Graphs tab (Overview pushed the axis out of view in Japanese)."""
    page = ResultsPage()
    page.resize(1600, 900)
    page.show()
    application.processEvents()
    tabs = page.result_tabs
    titles = [tabs.tabText(index) for index in range(tabs.count())]
    assert titles[:2] == ["Graphs", "Speed Test"]
    graphs, overview = tabs.widget(0), tabs.widget(titles.index("Overview"))
    # A list much longer than any real Overview, so the effect cannot be missed.
    filler = QLabel("filler")
    filler.setFixedHeight(1500)
    overview.layout().addRow(filler)
    application.processEvents()
    assert overview.minimumSizeHint().height() >= 1500

    on_graphs = tabs.sizeHint().height()
    assert tabs.currentWidget() is graphs
    assert tabs.minimumSizeHint().height() < 1500
    assert on_graphs < 1500
    # Only the tab bar and frame (their size depends on the style) are added to the Graphs tab's own height.
    assert on_graphs <= max(graphs.sizeHint().height(), graphs.minimumHeight()) + 200
    assert not tabs.hasHeightForWidth() or tabs.heightForWidth(1200) < 1500

    tabs.setCurrentIndex(titles.index("Overview"))
    application.processEvents()
    # The Overview tab gets the room it needs once it is the one shown.
    assert tabs.minimumSizeHint().height() >= 1500
    assert tabs.sizeHint().height() >= 1500

    tabs.setCurrentIndex(0)
    application.processEvents()
    assert tabs.sizeHint().height() == on_graphs
    page.close()
