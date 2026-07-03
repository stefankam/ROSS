import pytest

pytest.importorskip("matplotlib")

import visualizations


def test_visualization_style_and_figure_count():
    assert visualizations.TITLE_FONT_SIZE == 28
    assert visualizations.LABEL_FONT_SIZE == 22
    assert visualizations.TICK_FONT_SIZE == 18
    assert visualizations.LEGEND_FONT_SIZE == 18
    assert visualizations.LINE_WIDTH == 3
    assert visualizations.MARKER_SIZE == 10
    assert len(visualizations.FIGURE_SPECS) >= 30


def test_visualization_smoke_generates_png_and_pdf(tmp_path):
    generated = visualizations.generate_all(tmp_path / "results", tmp_path / "plots")
    assert len(generated) >= 60
    assert (tmp_path / "plots" / "ross_accuracy.png").exists()
    assert (tmp_path / "plots" / "ross_accuracy.pdf").exists()
