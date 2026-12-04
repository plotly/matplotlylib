import matplotlib.pyplot as plt
import pytest

from matplotlylib import mpl_to_plotly


def test_annotations():
    fig, ax = plt.subplots()
    ax.plot([1, 2, 3], "b-")
    ax.plot([3, 2, 1], "b-")
    ax.text(0.001, 0.999, "top-left", transform=ax.transAxes, va="top", ha="left")
    ax.text(
        0.001, 0.001, "bottom-left", transform=ax.transAxes, va="baseline", ha="left"
    )
    ax.text(0.999, 0.999, "top-right", transform=ax.transAxes, va="top", ha="right")
    ax.text(
        0.999, 0.001, "bottom-right", transform=ax.transAxes, va="baseline", ha="right"
    )

    plotly_fig = mpl_to_plotly(fig)

    annotations = {a.text: a for a in plotly_fig.layout.annotations}
    assert sorted(annotations) == [
        "bottom-left",
        "bottom-right",
        "top-left",
        "top-right",
    ]
    expected = {
        "top-left": (0.001, 0.999, "left", "top"),
        "bottom-left": (0.001, 0.001, "left", "bottom"),
        "top-right": (0.999, 0.999, "right", "top"),
        "bottom-right": (0.999, 0.001, "right", "bottom"),
    }
    for text, (x, y, xanchor, yanchor) in expected.items():
        annotation = annotations[text]
        assert annotation.xref == "paper"
        assert annotation.yref == "paper"
        assert annotation.showarrow is False
        assert annotation.xanchor == xanchor
        assert annotation.yanchor == yanchor
        assert annotation.align == xanchor
        # The plotly plot area is not exactly the size of the matplotlib axes
        # (497 vs 496 pixels wide here), so paper coordinates can be off by a
        # pixel or two
        assert annotation.x == pytest.approx(x, abs=0.005)
        assert annotation.y == pytest.approx(y, abs=0.005)
