import matplotlib.pyplot as plt

from matplotlylib import mpl_to_plotly

X1 = [1, 2, 2, 4, 5, 6, 1, 7, 8, 5, 3]
Y1 = [5, 3, 7, 2, 9, 7, 8, 4, 5, 9, 2]
X2 = [-1, 1, -0.3, -0.6, 0.4, 0.8, -0.1, 0.7]
Y2 = [-0.5, 0.4, 0.7, -0.6, 0.3, -1, 0, 0.3]


def test_simple_scatter():
    fig, ax = plt.subplots()
    ax.scatter(X1, Y1)

    plotly_fig = mpl_to_plotly(fig)

    assert len(plotly_fig.data) == 1
    trace = plotly_fig.data[0]
    assert trace.type == "scatter"
    assert trace.mode == "markers"
    assert list(trace.x) == X1
    assert list(trace.y) == Y1
    assert trace.marker.symbol == "circle"
    # matplotlib's s is the marker area in points^2, 36 by default
    assert trace.marker.size == 6
    assert trace.marker.color == "rgba(31,119,180,1.0)"


def test_double_scatter():
    fig, ax = plt.subplots()
    ax.scatter(X1, Y1, color="red", s=121, marker="^", alpha=0.5)
    ax.scatter(X2, Y2, color="purple", s=64, marker="s", alpha=0.5)

    plotly_fig = mpl_to_plotly(fig)

    assert len(plotly_fig.data) == 2
    triangles, squares = plotly_fig.data
    assert triangles.mode == "markers"
    assert list(triangles.x) == X1
    assert list(triangles.y) == Y1
    assert triangles.marker.symbol == "triangle-up"
    assert triangles.marker.size == 11
    assert triangles.marker.color == "rgba(255,0,0,0.5)"

    assert squares.mode == "markers"
    assert list(squares.x) == X2
    assert list(squares.y) == Y2
    assert squares.marker.symbol == "square"
    assert squares.marker.size == 8
    assert squares.marker.color == "rgba(128,0,128,0.5)"
