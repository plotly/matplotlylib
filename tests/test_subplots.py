import matplotlib.pyplot as plt
import pytest
from matplotlib.gridspec import GridSpec

from matplotlylib import mpl_to_plotly

# The axes below fill columns 1-5 and rows 0-3 of a 4x6 GridSpec whose gaps
# are 0.6 of a cell. Plotly's paper spans just those cells, so it is
# 5 cells + 4 gaps = 7.4 cells wide and 4 cells + 3 gaps = 5.8 cells high.
CELL_AND_GAP = 1.6
PAPER_WIDTH = 7.4
PAPER_HEIGHT = 5.8


def x_domain(first_col, last_col):
    start = (first_col - 1) * CELL_AND_GAP
    end = (last_col - 1) * CELL_AND_GAP + 1
    return [start / PAPER_WIDTH, end / PAPER_WIDTH]


def y_domain(first_row, last_row):
    # Rows count from the top, plotly's domains from the bottom
    top = first_row * CELL_AND_GAP
    bottom = last_row * CELL_AND_GAP + 1
    return [1 - bottom / PAPER_HEIGHT, 1 - top / PAPER_HEIGHT]


def test_blank_subplots():
    fig = plt.figure()
    gs = GridSpec(4, 6)
    ax1 = fig.add_subplot(gs[0, 1])
    ax1.plot([0, 1], [1, 2])
    fig.add_subplot(gs[1, 1])
    fig.add_subplot(gs[2:, 1])
    fig.add_subplot(gs[0, 2:])
    fig.add_subplot(gs[1:3, 2:4])
    fig.add_subplot(gs[3, 2:5])
    fig.add_subplot(gs[1:3, 4:])
    fig.add_subplot(gs[3, 5])
    gs.update(hspace=0.6, wspace=0.6)

    plotly_fig = mpl_to_plotly(fig)

    # (first column, last column, first row, last row) of each subplot
    cells = [
        (1, 1, 0, 0),
        (1, 1, 1, 1),
        (1, 1, 2, 3),
        (2, 5, 0, 0),
        (2, 3, 1, 2),
        (2, 4, 3, 3),
        (4, 5, 1, 2),
        (5, 5, 3, 3),
    ]
    layout_keys = plotly_fig.layout.to_plotly_json()
    assert len([k for k in layout_keys if k.startswith("xaxis")]) == len(cells)
    assert len([k for k in layout_keys if k.startswith("yaxis")]) == len(cells)
    for n, (first_col, last_col, first_row, last_row) in enumerate(cells, start=1):
        xaxis = plotly_fig.layout[f"xaxis{n}"]
        yaxis = plotly_fig.layout[f"yaxis{n}"]
        assert list(xaxis.domain) == pytest.approx(x_domain(first_col, last_col))
        assert list(yaxis.domain) == pytest.approx(y_domain(first_row, last_row))
        suffix = "" if n == 1 else str(n)
        assert xaxis.anchor == f"y{suffix}"
        assert yaxis.anchor == f"x{suffix}"

    # The only line is on the first subplot
    assert len(plotly_fig.data) == 1
    trace = plotly_fig.data[0]
    assert (trace.xaxis, trace.yaxis) == ("x", "y")
    assert list(trace.x) == [0, 1]
    assert list(trace.y) == [1, 2]
