import matplotlib.pyplot as plt
import pytest

from matplotlylib import mpl_to_plotly


def test_even_linear_scale():
    fig, ax = plt.subplots()
    ax.plot([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], [10, 3, 100, 6, 45, 4, 80, 45, 3, 59])
    # Minor ticks beyond the data widen the view limits
    ax.set_xticks(list(range(0, 20, 3)), minor=True)
    ax.set_yticks(list(range(0, 200, 13)), minor=True)

    plotly_fig = mpl_to_plotly(fig)

    xaxis, yaxis = plotly_fig.layout.xaxis, plotly_fig.layout.yaxis
    assert xaxis.type == "linear"
    assert yaxis.type == "linear"
    assert list(xaxis.range) == pytest.approx([0, 18])
    assert list(yaxis.range) == pytest.approx([-1.85, 195])
    # The major ticks come from matplotlib's automatic locator, so plotly gets
    # their number (10 on each axis over the widened limits) rather than
    # explicit tick values
    assert xaxis.nticks == 10
    assert yaxis.nticks == 10
    assert xaxis.tickvals is None
    assert yaxis.tickvals is None
    assert xaxis.dtick is None
    assert yaxis.dtick is None
