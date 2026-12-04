import matplotlib.pyplot as plt
import pytest

from matplotlylib import mpl_to_plotly


def test_vertical_bar():
    fig, ax = plt.subplots()
    ax.bar(x=[0, 1, 2, 3, 4, 5], height=[10, 20, 50, 80, 100, 200])

    plotly_fig = mpl_to_plotly(fig)

    assert len(plotly_fig.data) == 1
    bar = plotly_fig.data[0]
    assert bar.type == "bar"
    assert bar.orientation == "v"
    assert list(bar.x) == [0, 1, 2, 3, 4, 5]
    assert list(bar.y) == [10, 20, 50, 80, 100, 200]
    assert bar.marker.color == "#1F77B4"
    assert bar.opacity == 1
    # Default bar width 0.8 at spacing 1
    assert plotly_fig.layout.bargap == pytest.approx(0.2)


def test_horizontal_bar():
    fig, ax = plt.subplots()
    ax.barh(y=[0, 1, 2, 3, 4, 5, 6], width=[1, 4, 8, 16, 32, 64, 128])

    plotly_fig = mpl_to_plotly(fig)

    assert len(plotly_fig.data) == 1
    bar = plotly_fig.data[0]
    assert bar.type == "bar"
    assert bar.orientation == "h"
    assert list(bar.x) == [1, 4, 8, 16, 32, 64, 128]
    assert list(bar.y) == [0, 1, 2, 3, 4, 5, 6]
    assert bar.marker.color == "#1F77B4"
    assert bar.opacity == 1
    # Default bar height 0.8 at spacing 1
    assert plotly_fig.layout.bargap == pytest.approx(0.2)


def test_h_and_v_bars():
    fig, ax = plt.subplots()
    ax.bar(
        x=[0, 10, 20, 30, 40, 50],
        height=[1, 4, 8, 16, 32, 64],
        width=10,
        color="green",
        alpha=0.5,
    )
    ax.barh(
        y=[15, 30, 45, 60, 75, 90],
        width=[30, 60, 20, 50, 60, 30],
        height=14,
        color="red",
        alpha=0.5,
    )

    plotly_fig = mpl_to_plotly(fig)

    assert len(plotly_fig.data) == 2
    vertical, horizontal = plotly_fig.data
    assert vertical.type == "bar"
    assert vertical.orientation == "v"
    assert list(vertical.x) == [0, 10, 20, 30, 40, 50]
    assert list(vertical.y) == [1, 4, 8, 16, 32, 64]
    assert vertical.marker.color == "rgba(0, 128, 0, 0.5)"
    assert vertical.opacity == 0.5

    assert horizontal.type == "bar"
    assert horizontal.orientation == "h"
    assert list(horizontal.x) == [30, 60, 20, 50, 60, 30]
    assert list(horizontal.y) == [15, 30, 45, 60, 75, 90]
    assert horizontal.marker.color == "rgba(255, 0, 0, 0.5)"
    assert horizontal.opacity == 0.5

    # Plotly has one bargap per figure, and the bars drawn last set it: the
    # horizontal bars are 14 high at spacing 15, a gap of 1/15
    assert plotly_fig.layout.bargap == pytest.approx(1 / 15)
