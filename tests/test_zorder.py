import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from matplotlylib import mpl_to_plotly


def test_line_renders_above_fill_between():
    """Default zorder puts fill_between (1) below plot lines (2)."""
    fig, ax = plt.subplots()
    ax.plot([0, 1, 2], [0.5, 0.5, 0.5], color="red")
    ax.fill_between([0, 1, 2], [0, 1, 0])

    plotly_fig = mpl_to_plotly(fig)

    assert [t.fill for t in plotly_fig.data] == ["toself", None]


def test_explicit_zorder_places_fill_between_above_line():
    """Explicit higher zorder on fill_between puts the fill trace after the line."""
    fig, ax = plt.subplots()
    ax.plot([0, 1, 2], [0.5, 0.5, 0.5], color="red", zorder=2)
    ax.fill_between([0, 1, 2], [0, 1, 0], zorder=5)

    plotly_fig = mpl_to_plotly(fig)

    assert [t.fill for t in plotly_fig.data] == [None, "toself"]


def test_explicit_lower_zorder_places_line_below_fill_between():
    """Explicit lower zorder on a line puts it before fill_between."""
    fig, ax = plt.subplots()
    ax.fill_between([0, 1, 2], [0, 1, 0], zorder=2)
    ax.plot([0, 1, 2], [0.5, 0.5, 0.5], color="red", zorder=1)

    plotly_fig = mpl_to_plotly(fig)

    assert [t.fill for t in plotly_fig.data] == [None, "toself"]


def test_patch_and_line_zorder():
    """Patches default to zorder=1 (below lines at 2) and obey explicit overrides."""
    fig, ax = plt.subplots()
    ax.plot([0, 2], [1, 1], color="red")
    ax.add_patch(mpatches.Rectangle((0.2, 0.2), 1.6, 1.6, facecolor="blue"))

    plotly_fig = mpl_to_plotly(fig)
    assert [t.fill for t in plotly_fig.data] == ["toself", None]

    fig2, ax2 = plt.subplots()
    ax2.plot([0, 2], [1, 1], color="red", zorder=2)
    ax2.add_patch(mpatches.Rectangle((0.2, 0.2), 1.6, 1.6, facecolor="blue", zorder=5))

    plotly_fig2 = mpl_to_plotly(fig2)
    assert [t.fill for t in plotly_fig2.data] == [None, "toself"]


def test_line_renders_above_contourf():
    """A line drawn before contourf still appears after all contourf bands."""
    x = np.linspace(-2, 2, 15)
    X, Y = np.meshgrid(x, x)
    fig, ax = plt.subplots()
    ax.plot([-2, 2], [0, 0], color="red")
    ax.contourf(X, Y, X**2 + Y**2, levels=4)

    plotly_fig = mpl_to_plotly(fig)

    assert len(plotly_fig.data) >= 2
    assert all(t.fill == "toself" for t in plotly_fig.data[:-1])
    assert plotly_fig.data[-1].fill is None


def test_contour_lines_render_above_contourf():
    """Contour lines (zorder=2) follow contourf bands (zorder=1) regardless of order."""
    x = np.linspace(-2, 2, 15)
    X, Y = np.meshgrid(x, x)
    fig, ax = plt.subplots()
    ax.contour(X, Y, X**2 + Y**2, levels=3)
    ax.contourf(X, Y, X**2 + Y**2, levels=3)

    plotly_fig = mpl_to_plotly(fig)

    fills = [t.fill for t in plotly_fig.data]
    first_line = fills.index(None)
    assert first_line > 0
    assert all(f == "toself" for f in fills[:first_line])
    assert all(f is None for f in fills[first_line:])


def test_scatter_and_line_zorder():
    """Scatter collections default to zorder=1 (below lines) and obey overrides."""
    fig, ax = plt.subplots()
    ax.plot([0, 1, 2], [0, 1, 2], color="red")
    ax.scatter([0, 1, 2], [0, 1, 2], color="blue")

    plotly_fig = mpl_to_plotly(fig)
    assert [t.mode for t in plotly_fig.data] == ["markers", "lines"]

    fig2, ax2 = plt.subplots()
    ax2.plot([0, 1, 2], [0, 1, 2], color="red", zorder=2)
    ax2.scatter([0, 1, 2], [0, 1, 2], color="blue", zorder=5)

    plotly_fig2 = mpl_to_plotly(fig2)
    assert [t.mode for t in plotly_fig2.data] == ["lines", "markers"]


def test_lines_sorted_by_int_float_and_negative_zorder():
    """Same-type artists sort by ascending integer, float, and negative zorder."""
    fig, ax = plt.subplots()
    ax.plot([0, 1], [1, 1], color="red", zorder=5, label="z5")
    ax.plot([0, 1], [2, 2], color="green", zorder=1.5, label="z1.5")
    ax.plot([0, 1], [3, 3], color="blue", zorder=-1, label="z-1")
    ax.plot([0, 1], [4, 4], color="black", zorder=1.2, label="z1.2")

    plotly_fig = mpl_to_plotly(fig)

    assert [t.name for t in plotly_fig.data] == ["z-1", "z1.2", "z1.5", "z5"]


def test_equal_zorder_preserves_insertion_order():
    """Tied zorders across lines, patches, and collections keep insertion order."""
    fig, ax = plt.subplots()
    ax.add_patch(mpatches.Rectangle((0, 0), 2, 2, facecolor="blue", zorder=2))
    ax.plot([0, 2], [1, 1], color="red", zorder=2, label="first-line")
    ax.fill_between([0, 2], [0.2, 0.2], [1.8, 1.8], color="green", zorder=2)
    ax.plot([0, 2], [0.5, 1.5], color="black", zorder=2, label="second-line")

    plotly_fig = mpl_to_plotly(fig)

    assert len(plotly_fig.data) == 4
    assert plotly_fig.data[0].fill == "toself"
    assert plotly_fig.data[0].fillcolor == "#0000FF"
    assert plotly_fig.data[1].name == "first-line"
    assert plotly_fig.data[2].fill == "toself"
    assert plotly_fig.data[2].fillcolor == "rgba(0,128,0,1.0)"
    assert plotly_fig.data[3].name == "second-line"


def test_bar_and_line_zorder():
    """Bar containers flush in zorder order relative to lines."""
    fig, ax = plt.subplots()
    ax.plot([0, 1, 2], [0.5, 1.5, 0.5], color="red")
    ax.bar([0, 1, 2], [1, 2, 1], color="blue")

    plotly_fig = mpl_to_plotly(fig)
    assert [t.type for t in plotly_fig.data] == ["bar", "scatter"]

    fig2, ax2 = plt.subplots()
    ax2.plot([0, 1, 2], [0.5, 1.5, 0.5], color="red", zorder=2)
    ax2.bar([0, 1, 2], [1, 2, 1], color="blue", zorder=5)

    plotly_fig2 = mpl_to_plotly(fig2)
    assert [t.type for t in plotly_fig2.data] == ["scatter", "bar"]


def test_multiple_bar_containers_sorted_by_zorder():
    """Multiple bar containers emit in ascending zorder order."""
    fig, ax = plt.subplots()
    ax.bar([0, 1, 2], [2, 2, 2], color="red", zorder=5)
    ax.barh([0, 1, 2], [2, 2, 2], color="blue", zorder=1)

    plotly_fig = mpl_to_plotly(fig)

    assert [t.orientation for t in plotly_fig.data] == ["h", "v"]
    assert [t.marker.color for t in plotly_fig.data] == ["#0000FF", "#FF0000"]


def test_polar_line_and_fill_zorder():
    """Polar scatterpolar traces follow matplotlib zorder."""
    theta = np.linspace(0, 2 * np.pi, 30)
    fig, ax = plt.subplots(subplot_kw={"projection": "polar"})
    ax.plot(theta, np.full_like(theta, 0.5), color="red")
    ax.fill(theta, np.ones_like(theta), color="blue")

    plotly_fig = mpl_to_plotly(fig)
    assert [t.fill for t in plotly_fig.data] == ["toself", None]

    fig2, ax2 = plt.subplots(subplot_kw={"projection": "polar"})
    ax2.plot(theta, np.full_like(theta, 0.5), color="red", zorder=2)
    ax2.fill(theta, np.ones_like(theta), color="blue", zorder=5)

    plotly_fig2 = mpl_to_plotly(fig2)
    assert [t.fill for t in plotly_fig2.data] == [None, "toself"]


def test_errorbar_and_fill_between_zorder():
    """fill_between (1) precedes errorbar stems (2) and data line (2.1)."""
    fig, ax = plt.subplots()
    ax.errorbar([0, 1, 2], [1, 2, 1], yerr=0.3)
    ax.fill_between([0, 1, 2], [0, 0, 0], [3, 3, 3], alpha=0.3)

    plotly_fig = mpl_to_plotly(fig)

    assert len(plotly_fig.data) == 3
    assert plotly_fig.data[0].fill == "toself"
    assert plotly_fig.data[1].fill is None
    assert None in plotly_fig.data[1].x
    assert plotly_fig.data[2].fill is None
    assert list(plotly_fig.data[2].x) == [0.0, 1.0, 2.0]
    assert list(plotly_fig.data[2].y) == [1.0, 2.0, 1.0]


def test_step_patch_and_line_zorder():
    """StepPatch (stairs) follows matplotlib zorder relative to lines."""
    fig, ax = plt.subplots()
    ax.plot([0, 1, 2, 3], [1, 1, 1, 1], color="red")
    ax.stairs([1, 2, 1], [0, 1, 2, 3], fill=True)

    plotly_fig = mpl_to_plotly(fig)
    assert [t.fill for t in plotly_fig.data] == ["toself", None]

    fig2, ax2 = plt.subplots()
    ax2.plot([0, 1, 2, 3], [1, 1, 1, 1], color="red", zorder=2)
    ax2.stairs([1, 2, 1], [0, 1, 2, 3], fill=True, zorder=5)

    plotly_fig2 = mpl_to_plotly(fig2)
    assert [t.fill for t in plotly_fig2.data] == [None, "toself"]


def test_reference_line_zorder_layer_and_shape_order():
    """Reference lines with zorder < 2 go below traces; higher zorder sorts last."""
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0.5, 0.5], color="red")
    ax.axhline(0.5, color="green", zorder=5)
    ax.axhline(0.5, color="blue", zorder=1)
    ax.axhline(0.5, color="black")  # default zorder=2

    plotly_fig = mpl_to_plotly(fig)

    shapes = plotly_fig.layout.shapes
    assert len(shapes) == 3
    assert [s.line.color for s in shapes] == [
        "rgba(0, 0, 255, 1)",
        "rgba(0, 0, 0, 1)",
        "rgba(0, 128, 0, 1)",
    ]
    assert [s.layer for s in shapes] == ["below", "above", "above"]
