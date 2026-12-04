import matplotlib.pyplot as plt

from matplotlylib import mpl_to_plotly

X1 = [0, 1, 2, 3, 4, 5]
Y1 = [10, 20, 50, 80, 100, 200]
X2 = [0, 1, 2, 3, 4, 5, 6]
Y2 = [1, 4, 8, 16, 32, 64, 128]


def test_simple_line():
    fig, ax = plt.subplots()
    ax.plot(X1, Y1, label="simple")

    plotly_fig = mpl_to_plotly(fig)

    assert len(plotly_fig.data) == 1
    trace = plotly_fig.data[0]
    assert trace.type == "scatter"
    assert trace.mode == "lines"
    assert trace.name == "simple"
    assert list(trace.x) == X1
    assert list(trace.y) == Y1
    assert trace.line.color == "rgba(31, 119, 180, 1)"
    assert trace.line.dash == "solid"
    assert trace.line.width == 1.5


def test_complicated_line():
    fig, ax = plt.subplots()
    ax.plot(X1, Y1, "ro", markersize=10, alpha=0.5, label="one")
    ax.plot(X1, Y1, "-b", linewidth=2, alpha=0.7, label="two")
    ax.plot(X2, Y2, "b+", markeredgewidth=2, markersize=10, alpha=0.6, label="three")
    ax.plot(X2, Y2, "--r", linewidth=2, alpha=0.8, label="four")

    plotly_fig = mpl_to_plotly(fig)

    assert len(plotly_fig.data) == 4
    red_circles, blue_line, blue_crosses, red_dashes = plotly_fig.data

    assert red_circles.mode == "markers"
    assert red_circles.name == "one"
    assert list(red_circles.x) == X1
    assert list(red_circles.y) == Y1
    assert red_circles.marker.symbol == "circle"
    assert red_circles.marker.size == 10
    assert red_circles.marker.color == "#FF0000"
    assert red_circles.marker.opacity == 0.5

    assert blue_line.mode == "lines"
    assert blue_line.name == "two"
    assert list(blue_line.x) == X1
    assert list(blue_line.y) == Y1
    assert blue_line.line.color == "rgba(0, 0, 255, 0.7)"
    assert blue_line.line.dash == "solid"
    assert blue_line.line.width == 2

    assert blue_crosses.mode == "markers"
    assert blue_crosses.name == "three"
    assert list(blue_crosses.x) == X2
    assert list(blue_crosses.y) == Y2
    assert blue_crosses.marker.symbol == "cross"
    assert blue_crosses.marker.size == 10
    assert blue_crosses.marker.color == "#0000FF"
    assert blue_crosses.marker.opacity == 0.6
    assert blue_crosses.marker.line.width == 2

    assert red_dashes.mode == "lines"
    assert red_dashes.name == "four"
    assert list(red_dashes.x) == X2
    assert list(red_dashes.y) == Y2
    assert red_dashes.line.color == "rgba(255, 0, 0, 0.8)"
    assert red_dashes.line.dash == "dash"
    assert red_dashes.line.width == 2
