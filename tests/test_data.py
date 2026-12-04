import matplotlib.pyplot as plt

from matplotlylib import mpl_to_plotly

X1 = [0, 1, 2, 3, 4, 5]
Y1 = [10, 20, 50, 80, 100, 200]
X2 = [0, 1, 2, 3, 4, 5, 6]
Y2 = [1, 4, 8, 16, 32, 64, 128]


def test_line_data():
    fig, ax = plt.subplots()
    ax.plot(X1, Y1)

    plotly_fig = mpl_to_plotly(fig)

    assert len(plotly_fig.data) == 1
    assert list(plotly_fig.data[0].x) == X1
    assert list(plotly_fig.data[0].y) == Y1


def test_lines_data():
    fig, ax = plt.subplots()
    ax.plot(X1, Y1)
    ax.plot(X2, Y2)

    plotly_fig = mpl_to_plotly(fig)

    assert len(plotly_fig.data) == 2
    assert list(plotly_fig.data[0].x) == X1
    assert list(plotly_fig.data[0].y) == Y1
    assert list(plotly_fig.data[1].x) == X2
    assert list(plotly_fig.data[1].y) == Y2


def test_bar_data():
    fig, ax = plt.subplots()
    ax.bar(X1, Y1)

    plotly_fig = mpl_to_plotly(fig)

    assert len(plotly_fig.data) == 1
    assert list(plotly_fig.data[0].x) == X1
    assert list(plotly_fig.data[0].y) == Y1


def test_bars_data():
    fig, ax = plt.subplots()
    ax.bar(X1, Y1, color="r")
    ax.barh(X2, Y2, color="b")

    plotly_fig = mpl_to_plotly(fig)

    assert len(plotly_fig.data) == 2
    # Vertical bars: positions on x, heights on y
    assert list(plotly_fig.data[0].x) == X1
    assert list(plotly_fig.data[0].y) == Y1
    # Horizontal bars: widths on x, positions on y
    assert list(plotly_fig.data[1].x) == Y2
    assert list(plotly_fig.data[1].y) == X2
