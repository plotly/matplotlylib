import datetime
import pytest

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from packaging.version import Version
from matplotlib import transforms
from matplotlylib import mpl_to_plotly


def test_native_legend_enabled_when_matplotlib_legend_present():
    """Test that when matplotlib legend is present, Plotly uses native legend."""
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label="Line 1")
    ax.plot([0, 1], [1, 0], label="Line 2")
    ax.legend()

    plotly_fig = mpl_to_plotly(fig)

    # Should enable native legend
    assert plotly_fig.layout.showlegend == True
    # Should have 2 traces with names
    assert len(plotly_fig.data) == 2
    assert plotly_fig.data[0].name == "Line 1"
    assert plotly_fig.data[1].name == "Line 2"


def test_lines_markers_legend_plot():
    x = [0, 1]
    y = [0, 1]
    label = "label"
    plt.figure()
    plt.plot(x, y, "o-", label=label)
    plt.legend()

    plotly_fig = mpl_to_plotly(plt.gcf())

    assert plotly_fig.data[0].mode == "lines+markers"
    assert plotly_fig.data[0].x == tuple(x)
    assert plotly_fig.data[0].y == tuple(y)
    assert plotly_fig.data[0].name == "label"


def test_no_fake_legend_shapes_with_native_legend():
    """Test that fake legend shapes are not created when using native legend."""
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], "o-", label="Data with markers")
    ax.legend()

    plotly_fig = mpl_to_plotly(fig)

    # Should use native legend
    assert plotly_fig.layout.showlegend == True
    # Should not create fake legend elements
    assert len(plotly_fig.layout.shapes) == 0
    assert len(plotly_fig.layout.annotations) == 0


def test_drawstyle_maps_to_line_shape():
    cases = {
        "steps-pre": "vh",
        "steps": "vh",
        "steps-post": "hv",
        "steps-mid": "hvh",
    }
    for drawstyle, shape in cases.items():
        fig, ax = plt.subplots()
        ax.plot([0, 1, 2], [0, 1, 0], drawstyle=drawstyle)

        plotly_fig = mpl_to_plotly(fig)

        assert plotly_fig.data[0].line.shape == shape


def test_legend_disabled_when_no_matplotlib_legend():
    """Test that legend is not enabled when no matplotlib legend is present."""
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label="Line 1")  # Has label but no legend() call

    plotly_fig = mpl_to_plotly(fig)

    # Should not have showlegend explicitly set to True
    # (Plotly's default behavior when no legend elements exist)
    assert (
        not hasattr(plotly_fig.layout, "showlegend")
        or plotly_fig.layout.showlegend != True
    )


def test_legend_disabled_when_matplotlib_legend_not_visible():
    """Test that legend is not enabled when no matplotlib legend is not visible."""
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label="Line 1")
    legend = ax.legend()
    legend.set_visible(False)  # Hide the legend

    plotly_fig = mpl_to_plotly(fig)

    # Should not enable legend when matplotlib legend is hidden
    assert (
        not hasattr(plotly_fig.layout, "showlegend")
        or plotly_fig.layout.showlegend != True
    )


def test_multiple_traces_native_legend():
    """Test native legend works with multiple traces of different types."""
    fig, ax = plt.subplots()
    ax.plot([0, 1, 2], [0, 1, 0], "-", label="Line")
    ax.plot([0, 1, 2], [1, 0, 1], "o", label="Markers")
    ax.plot([0, 1, 2], [0.5, 0.5, 0.5], "s-", label="Line+Markers")
    ax.legend()

    plotly_fig = mpl_to_plotly(fig)

    assert plotly_fig.layout.showlegend == True
    assert len(plotly_fig.data) == 3
    assert plotly_fig.data[0].name == "Line"
    assert plotly_fig.data[1].name == "Markers"
    assert plotly_fig.data[2].name == "Line+Markers"
    # Verify modes are correct
    assert plotly_fig.data[0].mode == "lines"
    assert plotly_fig.data[1].mode == "markers"
    assert plotly_fig.data[2].mode == "lines+markers"


def test_axis_mirror_with_spines_and_ticks():
    """Test that mirror=True when both spines and ticks are visible on both sides."""
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])

    # Show all spines
    ax.spines["top"].set_visible(True)
    ax.spines["bottom"].set_visible(True)
    ax.spines["left"].set_visible(True)
    ax.spines["right"].set_visible(True)

    # Show ticks on all sides
    ax.tick_params(top=True, bottom=True, left=True, right=True)

    plotly_fig = mpl_to_plotly(fig)

    assert plotly_fig.layout.xaxis.mirror == "ticks"
    assert plotly_fig.layout.yaxis.mirror == "ticks"


def test_axis_mirror_with_ticks_only():
    """Test that mirror=False when spines are not visible on both sides."""
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])

    # Hide opposite spines
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Show ticks on all sides
    ax.tick_params(top=True, bottom=True, left=True, right=True)

    plotly_fig = mpl_to_plotly(fig)

    assert plotly_fig.layout.xaxis.mirror == False
    assert plotly_fig.layout.yaxis.mirror == False


def test_axis_mirror_false_with_one_sided_ticks():
    """Test that mirror=True when ticks are only on one side but spines are
    visible on both sides."""
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])

    # Default matplotlib behavior - ticks only on bottom and left
    ax.tick_params(top=False, bottom=True, left=True, right=False)

    plotly_fig = mpl_to_plotly(fig)

    assert plotly_fig.layout.xaxis.mirror == True
    assert plotly_fig.layout.yaxis.mirror == True


def test_axis_mirror_mixed_configurations():
    """Test different configurations for x and y axes."""
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])

    # X-axis: spines and ticks on both sides (mirror="ticks")
    ax.spines["top"].set_visible(True)
    ax.spines["bottom"].set_visible(True)
    ax.tick_params(top=True, bottom=True)

    # Y-axis: spine only on one side (mirror=False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(True)
    ax.tick_params(left=True, right=True)

    plotly_fig = mpl_to_plotly(fig)

    assert plotly_fig.layout.xaxis.mirror == "ticks"
    assert plotly_fig.layout.yaxis.mirror == False


def test_axis_showline_tied_to_main_spine():
    """Test that showline follows the main-side spine (bottom for x, left for y)."""
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])

    # Hide the mirror-side spines only
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plotly_fig = mpl_to_plotly(fig)

    assert plotly_fig.layout.xaxis.showline == True
    assert plotly_fig.layout.yaxis.showline == True


def test_axis_showline_hidden_when_main_spine_hidden():
    """Test that showline is False when the main-side spine is hidden."""
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])

    # Hide the main-side spines but keep the mirror-side ones
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_visible(False)

    plotly_fig = mpl_to_plotly(fig)

    assert plotly_fig.layout.xaxis.showline == False
    assert plotly_fig.layout.yaxis.showline == False


def test_ticks_hidden_when_mpl_main_ticks_hidden():
    """Test that tick markers are hidden when the mpl main-side ticks are hidden."""
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])

    ax.tick_params(top=False, bottom=False, left=False, right=False)

    plotly_fig = mpl_to_plotly(fig)

    assert plotly_fig.layout.xaxis.ticks == ""
    assert plotly_fig.layout.yaxis.ticks == ""


def test_twinx_axis_position_and_ticks():
    """Test that twinx secondary y-axis is on the right with visible ticks and title."""
    fig, ax1 = plt.subplots()
    ax1.plot([0, 1, 2], [0, 1, 4])
    ax1.set_ylabel("left axis")
    ax2 = ax1.twinx()
    ax2.plot([0, 1, 2], [10, 5, 2])
    ax2.set_ylabel("right axis")

    plotly_fig = mpl_to_plotly(fig)

    assert plotly_fig.layout.yaxis.side == "left"
    assert plotly_fig.layout.yaxis.title.text == "left axis"
    assert plotly_fig.layout.yaxis.ticks == "inside"

    assert plotly_fig.layout.yaxis2.side == "right"
    assert plotly_fig.layout.yaxis2.title.text == "right axis"
    assert plotly_fig.layout.yaxis2.ticks == "inside"
    assert plotly_fig.layout.yaxis2.overlaying == "y"
    assert plotly_fig.layout.xaxis2.overlaying == "x"
    assert plotly_fig.layout.xaxis2.visible is False
    assert len(plotly_fig.data) == 2


def test_twiny_axis_position_and_ticks():
    """Test that twiny secondary x-axis is on the top with visible ticks and title."""
    fig, ax1 = plt.subplots()
    ax1.plot([0, 1, 2], [0, 1, 4])
    ax1.set_xlabel("bottom axis")
    ax2 = ax1.twiny()
    ax2.plot([10, 5, 2], [0, 1, 4])
    ax2.set_xlabel("top axis")

    plotly_fig = mpl_to_plotly(fig)

    assert plotly_fig.layout.xaxis.side == "bottom"
    assert plotly_fig.layout.xaxis.title.text == "bottom axis"
    assert plotly_fig.layout.xaxis.ticks == "inside"

    assert plotly_fig.layout.xaxis2.side == "top"
    assert plotly_fig.layout.xaxis2.title.text == "top axis"
    assert plotly_fig.layout.xaxis2.ticks == "inside"
    assert plotly_fig.layout.xaxis2.overlaying == "x"
    assert plotly_fig.layout.yaxis2.overlaying == "y"
    assert plotly_fig.layout.yaxis2.visible is False
    assert len(plotly_fig.data) == 2


def test_right_axis_ticks_hidden_when_mpl_right_ticks_hidden():
    """Test that ticks are hidden on a right-side axis when right ticks are hidden in matplotlib."""
    fig, ax1 = plt.subplots()
    ax2 = ax1.twinx()
    ax2.tick_params(right=False)

    plotly_fig = mpl_to_plotly(fig)

    assert plotly_fig.layout.yaxis2.side == "right"
    assert plotly_fig.layout.yaxis2.ticks == ""


def test_sharex_stacked_lines_in_correct_subplots():
    """Test that vertically stacked subplots with sharex=True place lines in separate subplots."""
    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True)
    ax1.plot([1, 2, 3], [4, 5, 6])
    ax2.plot([1, 2, 3], [10, 20, 30])

    plotly_fig = mpl_to_plotly(fig)

    assert len(plotly_fig.data) == 2
    # First line belongs to the top subplot
    assert plotly_fig.data[0].yaxis in (None, "y", "y1")
    # Second line belongs to the bottom subplot
    assert plotly_fig.data[1].yaxis == "y2"

    # Distinct non-overlapping vertical domains (top above bottom)
    assert plotly_fig.layout.yaxis.domain[0] > plotly_fig.layout.yaxis2.domain[1]

    # The bottom subplot must not overlay the top subplot
    assert plotly_fig.layout.yaxis2.overlaying is None
    assert plotly_fig.layout.xaxis2.overlaying is None


def test_violinplot_bodies_are_filled_polygons():
    fig, ax = plt.subplots()
    ax.violinplot(np.random.randn(100, 3))
    plotly_fig = mpl_to_plotly(fig)
    bodies = [t for t in plotly_fig.data if t.fill == "toself" and len(t.x) > 100]
    assert len(bodies) >= 3


def test_pcolor_rectangles_render():
    x = np.linspace(-3, 3, 10)
    X, Y = np.meshgrid(x, x)
    fig, ax = plt.subplots()
    ax.pcolor(X, Y, np.sin(X) * np.cos(Y))
    plotly_fig = mpl_to_plotly(fig)
    assert len(plotly_fig.data) == 100
    assert all(len(t.x) >= 4 for t in plotly_fig.data)


def test_boxplot_converts_with_none_marker_facecolor():
    """Boxplot outlier markers use facecolor 'none', which plotly rejects."""
    fig, ax = plt.subplots()
    ax.boxplot(np.random.randn(100, 4))

    plotly_fig = mpl_to_plotly(fig)

    assert len(plotly_fig.data) > 0


def test_line_with_none_color_converts():
    """Lines with color='none' use the string 'none' for the line color,
    which plotly rejects; it must be exported as a transparent line."""
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], color="none")

    plotly_fig = mpl_to_plotly(fig)

    assert len(plotly_fig.data) == 1
    assert plotly_fig.data[0].line.color == "rgba(0,0,0,0)"


def test_line_with_rgba_color_converts():
    """Line colors that carry their own alpha (rgba tuple or 8-digit hex)
    export as rgba strings."""
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], color=(1.0, 0.0, 0.0, 0.5))
    ax.plot([0, 1], [1, 0], color="#0000FF80")

    plotly_fig = mpl_to_plotly(fig)

    assert plotly_fig.data[0].line.color == "rgba(255, 0, 0, 0.5)"
    assert plotly_fig.data[1].line.color == "rgba(0, 0, 255, 0.5019607843137255)"


def test_line_rgba_color_with_separate_alpha_converts():
    """An explicit alpha overrides the alpha carried by the line color."""
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], color=(1.0, 0.0, 0.0, 0.2), alpha=0.5)

    plotly_fig = mpl_to_plotly(fig)

    assert plotly_fig.data[0].line.color == "rgba(255, 0, 0, 0.5)"


def test_transparent_text_colors_export():
    """Text, title, and axis labels with color 'none' export transparent
    fonts."""
    fig, ax = plt.subplots()
    ax.text(0.5, 0.5, "text", color="none")
    ax.set_title("title", color="none")
    ax.set_xlabel("xlabel", color="none")
    ax.set_ylabel("ylabel", color="none")

    plotly_fig = mpl_to_plotly(fig)

    assert plotly_fig.layout.annotations[0].font.color == "rgba(0,0,0,0)"
    assert plotly_fig.layout.title.font.color == "rgba(0,0,0,0)"
    assert plotly_fig.layout.xaxis.title.font.color == "rgba(0,0,0,0)"
    assert plotly_fig.layout.yaxis.title.font.color == "rgba(0,0,0,0)"


def test_export_color_maps_colors():
    """_export_color maps matplotlib color strings to plotly colors, keeping
    or overriding the alpha as requested."""
    from matplotlylib.mpltools import _export_color

    expected_mappings = {
        (None, None): None,
        ("none", None): "rgba(0,0,0,0)",
        ("#FF0000", None): "#FF0000",
        ("#FF0000", 1): "rgba(255, 0, 0, 1)",
        ("#FF0000", 0.5): "rgba(255, 0, 0, 0.5)",
        ("rgba(255, 0, 0, 0.2)", None): "rgba(255, 0, 0, 0.2)",
        ("rgba(255, 0, 0, 0.2)", 1): "rgba(255, 0, 0, 0.2)",
        ("rgba(255, 0, 0, 0.2)", 0.5): "rgba(255, 0, 0, 0.5)",
        ("rgb(255, 0, 0)", None): "rgb(255, 0, 0)",
        ("rgb(255, 0, 0)", 0.5): "rgba(255, 0, 0, 0.5)",
        ((1.0, 0.0, 0.0, 0.5), None): "rgba(255, 0, 0, 0.5)",
        ((0.0, 1.0, 0.0, 1.0), None): "#00FF00",
    }
    for (color, opacity), expected in expected_mappings.items():
        result = _export_color(color, opacity)
        assert result == expected, (
            f"Input {color!r} with opacity {opacity!r} produced {result!r}, "
            f"expected {expected!r}"
        )

    assert _export_color(["#FF0000", "none"]) == ["#FF0000", "rgba(0,0,0,0)"]
    assert _export_color(["rgba(255, 0, 0, 0.2)"], 0.5) == ["rgba(255, 0, 0, 0.5)"]


def test_scatter_with_multiple_colors_converts():
    """Scatter markers with per-point colors export a list of marker colors."""
    fig, ax = plt.subplots()
    ax.scatter([0, 1, 2], [0, 1, 2], c=["red", "green", "blue"])

    plotly_fig = mpl_to_plotly(fig)

    assert plotly_fig.data[0].mode == "markers"
    assert plotly_fig.data[0].marker.color == (
        "rgba(255,0,0,1.0)",
        "rgba(0,128,0,1.0)",
        "rgba(0,0,255,1.0)",
    )


def test_eventplot_segments_render():
    fig, ax = plt.subplots()
    ax.eventplot([np.random.randn(20) for _ in range(5)])
    plotly_fig = mpl_to_plotly(fig)
    # Each of the 5 event rows is a line collection whose 20 segments are grouped
    assert len(plotly_fig.data) == 5
    assert all(t.x.count(None) == 19 for t in plotly_fig.data)


def test_stackplot_areas_render():
    x = np.arange(10)
    fig, ax = plt.subplots()
    ax.stackplot(x, np.random.rand(10), np.random.rand(10), np.random.rand(10))
    plotly_fig = mpl_to_plotly(fig)
    assert len(plotly_fig.data) >= 3


def test_fill_between_renders():
    x = np.linspace(0, 2 * np.pi, 50)
    fig, ax = plt.subplots()
    ax.fill_between(x, np.sin(x), np.cos(x))
    plotly_fig = mpl_to_plotly(fig)
    assert len(plotly_fig.data) >= 1


def test_collection_alpha():
    """Collection alpha is baked into the facecolor rgba by matplotlib. if
    fillcolor has an alpha channel, the opacity field should not be set."""
    x = np.linspace(0, 2 * np.pi, 50)
    fig, ax = plt.subplots()
    ax.fill_between(x, np.sin(x), np.cos(x), color="red", alpha=0.4)
    plotly_fig = mpl_to_plotly(fig)
    trace = plotly_fig.data[0]
    assert trace.fillcolor == "rgba(255,0,0,0.4)"
    assert trace.opacity is None


def test_violin_body_default_alpha():
    """Violin bodies default to alpha=0.3 in matplotlib, which is
    embedded in their facecolor rgba. If the alpha channel in fillcolor
    is set, the opacity field should not be set."""
    fig, ax = plt.subplots()
    ax.violinplot(np.random.randn(100, 3))
    plotly_fig = mpl_to_plotly(fig)
    bodies = [
        t
        for t in plotly_fig.data
        if t.fill == "toself" and t.fillcolor == "rgba(31,119,180,0.3)"
    ]
    assert len(bodies) >= 3
    assert all(t.opacity is None for t in bodies)


def test_stem_plot_renders():
    x = np.linspace(0, 2 * np.pi, 20)
    fig, ax = plt.subplots()
    ax.stem(x, np.sin(x))
    plotly_fig = mpl_to_plotly(fig)
    # The 20 vertical stem lines are grouped into a single line trace with 19 None separators
    stem_lines = [
        t for t in plotly_fig.data if t.mode == "lines" and t.x.count(None) == 19
    ]
    assert len(stem_lines) == 1


def test_contour_lines_convert():
    """Contour lines must render as lines, not filled polygons."""
    x = np.linspace(-3, 3, 30)
    X, Y = np.meshgrid(x, x)
    fig, ax = plt.subplots()
    ax.contour(X, Y, np.sin(X) * np.cos(Y), 10)
    plotly_fig = mpl_to_plotly(fig)
    assert len(plotly_fig.data) > 0
    assert all(t.fill is None for t in plotly_fig.data)
    assert all(t.mode == "lines" for t in plotly_fig.data)


def test_contourf_bands_render():
    """Contourf bands (multi-subpath collections) must render as fills with
    None separating disjoint subpaths."""
    x = np.linspace(-3, 3, 30)
    X, Y = np.meshgrid(x, x)
    fig, ax = plt.subplots()
    ax.contourf(X, Y, np.sin(X) * np.cos(Y), 10)
    plotly_fig = mpl_to_plotly(fig)
    filled = [t for t in plotly_fig.data if t.fill == "toself"]
    assert len(filled) > 0
    assert any(None in t.x for t in filled)
    assert any(None in t.y for t in filled)


def test_contourf_bands_date_xaxis():
    """Contourf bands on a date x-axis export date strings, with None
    separating disjoint subpaths."""
    dates = [
        datetime.datetime(2023, 1, 1) + datetime.timedelta(days=i) for i in range(30)
    ]
    y = np.linspace(-3, 3, 30)
    X, Y = np.meshgrid(np.linspace(-3, 3, 30), y)
    fig, ax = plt.subplots()
    ax.contourf(dates, y, np.sin(X) * np.cos(Y), 10)
    plotly_fig = mpl_to_plotly(fig)
    filled = [t for t in plotly_fig.data if t.fill == "toself"]
    split = [t for t in filled if None in t.x]
    assert len(split) > 0
    for t in split:
        assert [v is None for v in t.x] == [v is None for v in t.y]
        assert all(isinstance(v, str) for v in t.x if v is not None)


def test_contourf_bands_date_yaxis():
    """Contourf bands on a date y-axis export date strings and a date y-axis,
    with None separating disjoint subpaths."""
    dates = [
        datetime.datetime(2023, 1, 1) + datetime.timedelta(days=i) for i in range(30)
    ]
    x = np.linspace(-3, 3, 30)
    X, Y = np.meshgrid(x, np.linspace(-3, 3, 30))
    fig, ax = plt.subplots()
    ax.contourf(x, dates, np.sin(X) * np.cos(Y), 10)

    plotly_fig = mpl_to_plotly(fig)

    assert plotly_fig.layout.yaxis.type == "date"
    assert list(plotly_fig.layout.yaxis.range) == [
        "2023-01-01 00:00:00",
        "2023-01-30 00:00:00",
    ]
    filled = [t for t in plotly_fig.data if t.fill == "toself"]
    split = [t for t in filled if None in t.y]
    assert len(split) > 0
    for t in split:
        assert [v is None for v in t.x] == [v is None for v in t.y]
        assert all(isinstance(v, str) for v in t.y if v is not None)


def test_line_plot_date_yaxis():
    """Line plots on a date y-axis export date strings on y and a date y-axis."""
    dates = [
        datetime.datetime(2023, 1, 1),
        datetime.datetime(2023, 1, 2),
        datetime.datetime(2023, 1, 3),
    ]
    fig, ax = plt.subplots()
    ax.plot([1, 2, 3], dates)

    plotly_fig = mpl_to_plotly(fig)

    assert plotly_fig.layout.yaxis.type == "date"
    assert list(plotly_fig.data[0].y) == [
        "2023-01-01 00:00:00",
        "2023-01-02 00:00:00",
        "2023-01-03 00:00:00",
    ]


def test_data_text_on_date_xaxis():
    """Data-coordinate text inside a date x-axis exports a date-string x."""
    dates = [
        datetime.datetime(2023, 1, 1) + datetime.timedelta(days=i) for i in range(5)
    ]
    fig, ax = plt.subplots()
    ax.plot(dates, range(5))
    ax.text(dates[2], 2, "midpoint")

    plotly_fig = mpl_to_plotly(fig)

    (annotation,) = plotly_fig.layout.annotations
    assert annotation.text == "midpoint"
    assert annotation.xref == "x"
    assert annotation.yref == "y"
    assert annotation.x == "2023-01-03 00:00:00"
    assert annotation.y == pytest.approx(2.0)


def test_data_text_on_date_yaxis():
    """Data-coordinate text inside a date y-axis exports a date-string y."""
    dates = [
        datetime.datetime(2023, 1, 1) + datetime.timedelta(days=i) for i in range(5)
    ]
    fig, ax = plt.subplots()
    ax.plot(range(5), dates)
    ax.text(2, dates[2], "midpoint")

    plotly_fig = mpl_to_plotly(fig)

    (annotation,) = plotly_fig.layout.annotations
    assert annotation.text == "midpoint"
    assert annotation.xref == "x"
    assert annotation.yref == "y"
    assert annotation.x == pytest.approx(2.0)
    assert annotation.y == "2023-01-03 00:00:00"


def test_contour_clabel_on_date_yaxis():
    """Contour labels (clabel) on a date y-axis convert without crashing and
    export date-string y coordinates."""
    dates = [
        datetime.datetime(2023, 1, 1) + datetime.timedelta(days=i) for i in range(20)
    ]
    v = np.linspace(-2, 2, 20)
    X, Y = np.meshgrid(v, v)
    Z = np.sin(X) * np.cos(Y)
    fig, ax = plt.subplots()
    ax.contourf(v, dates, Z, levels=5)
    cs = ax.contour(v, dates, Z, levels=5, colors="k")
    ax.clabel(cs)

    plotly_fig = mpl_to_plotly(fig)

    annotations = plotly_fig.layout.annotations
    assert len(annotations) > 0
    assert all(a.yref == "y" and isinstance(a.y, str) for a in annotations)


def test_outside_data_text_on_date_yaxis_uses_paper_ref():
    """Data-coordinate text outside a date y-axis range falls back to paper
    coordinates without crashing."""
    dates = [
        datetime.datetime(2023, 1, 1) + datetime.timedelta(days=i) for i in range(5)
    ]
    fig, ax = plt.subplots()
    ax.plot(range(5), dates)
    ax.text(2, datetime.datetime(2023, 1, 10), "outside")

    plotly_fig = mpl_to_plotly(fig)

    (annotation,) = plotly_fig.layout.annotations
    assert annotation.text == "outside"
    assert annotation.xref == "paper"
    assert annotation.yref == "paper"


@pytest.mark.parametrize(
    "xscale, yscale",
    [
        ("log", "linear"),
        ("linear", "log"),
        ("log", "log"),
    ],
)
def test_data_text_on_log_axes_uses_log10_coordinates(xscale, yscale):
    """Data-coordinate annotations on log axes export log10 coordinates as
    required by Plotly layout annotations."""
    fig, ax = plt.subplots()
    ax.plot([1, 10, 100], [1, 10, 100])
    ax.set_xscale(xscale)
    ax.set_yscale(yscale)
    ax.text(10, 10, "center")

    plotly_fig = mpl_to_plotly(fig)

    (annotation,) = plotly_fig.layout.annotations
    assert annotation.text == "center"
    assert annotation.xref == "x"
    assert annotation.yref == "y"
    assert annotation.x == pytest.approx(1.0 if xscale == "log" else 10.0)
    assert annotation.y == pytest.approx(1.0 if yscale == "log" else 10.0)


def test_contour_clabel_on_log_axes_uses_log10_coordinates():
    """Contour labels (clabel) on log-scale axes land inside the log10 axis
    ranges rather than using linear data coordinates."""
    lx = np.geomspace(1, 100, 20)
    LX, LY = np.meshgrid(lx, lx)
    ZL = np.sin(3 * np.log10(LX)) * np.cos(3 * np.log10(LY))
    fig, ax = plt.subplots()
    ax.contourf(LX, LY, ZL, levels=5)
    cs = ax.contour(LX, LY, ZL, levels=5, colors="k")
    ax.clabel(cs)
    ax.set_xscale("log")
    ax.set_yscale("log")

    plotly_fig = mpl_to_plotly(fig)

    annotations = plotly_fig.layout.annotations
    assert len(annotations) > 0
    x0, x1 = plotly_fig.layout.xaxis.range
    y0, y1 = plotly_fig.layout.yaxis.range
    for a in annotations:
        assert a.xref == "x"
        assert a.yref == "y"
        assert x0 < a.x < x1
        assert y0 < a.y < y1


@pytest.mark.parametrize(
    "xscale, yscale",
    [
        ("log", "linear"),
        ("linear", "log"),
        ("log", "log"),
    ],
)
def test_contourf_bands_log_scale(xscale, yscale):
    """Contourf bands on log-scale axes render as filled traces in data units,
    with None separating disjoint subpaths."""
    x = np.geomspace(1, 100, 30) if xscale == "log" else np.linspace(-3, 3, 30)
    y = np.geomspace(1, 100, 30) if yscale == "log" else np.linspace(-3, 3, 30)
    X, Y = np.meshgrid(x, y)
    sx = np.log10(X) * 3 if xscale == "log" else X
    sy = np.log10(Y) * 3 if yscale == "log" else Y
    fig, ax = plt.subplots()
    ax.contourf(X, Y, np.sin(sx) * np.cos(sy), levels=6)
    ax.set_xscale(xscale)
    ax.set_yscale(yscale)

    plotly_fig = mpl_to_plotly(fig)

    assert plotly_fig.layout.xaxis.type == xscale
    assert plotly_fig.layout.yaxis.type == yscale
    filled = [t for t in plotly_fig.data if t.fill == "toself"]
    assert len(filled) > 0
    assert any(None in t.x for t in filled)
    for t in filled:
        assert [v is None for v in t.x] == [v is None for v in t.y]
    all_x = [v for t in filled for v in t.x if v is not None]
    all_y = [v for t in filled for v in t.y if v is not None]
    assert min(all_x) == pytest.approx(x[0])
    assert max(all_x) == pytest.approx(x[-1])
    assert min(all_y) == pytest.approx(y[0])
    assert max(all_y) == pytest.approx(y[-1])


def test_contourf_bands_date_xaxis_log_yaxis():
    """Contourf bands on a date x-axis and log y-axis keep date strings on x
    and data units on y."""
    dates = [
        datetime.datetime(2023, 1, 1) + datetime.timedelta(days=i) for i in range(20)
    ]
    y = np.geomspace(1, 100, 20)
    X, Y = np.meshgrid(np.linspace(-3, 3, 20), np.log10(y) * 3)
    fig, ax = plt.subplots()
    ax.contourf(dates, y, np.sin(X) * np.cos(Y), levels=6)
    ax.set_yscale("log")

    plotly_fig = mpl_to_plotly(fig)

    assert plotly_fig.layout.xaxis.type == "date"
    assert plotly_fig.layout.yaxis.type == "log"
    filled = [t for t in plotly_fig.data if t.fill == "toself"]
    assert len(filled) > 0
    assert any(None in t.x for t in filled)
    for t in filled:
        assert [v is None for v in t.x] == [v is None for v in t.y]
        assert all(isinstance(v, str) for v in t.x if v is not None)
    all_y = [v for t in filled for v in t.y if v is not None]
    assert min(all_y) == pytest.approx(1.0)
    assert max(all_y) == pytest.approx(100.0)


@pytest.mark.parametrize("orientation", ["vertical", "horizontal"])
def test_contourf_with_colorbar(orientation):
    """Contourf plots with a vertical or horizontal colorbar convert without
    failing on the colorbar's function axis scale, exporting both the contourf
    bands and the colorbar bands with matching colors and axis metadata."""
    x = np.linspace(-2, 2, 30)
    X, Y = np.meshgrid(x, x)
    Z = np.sin(3 * np.sqrt(X**2 + Y**2))
    fig, ax = plt.subplots()
    cs = ax.contourf(X, Y, Z, levels=5)
    fig.colorbar(cs, ax=ax, orientation=orientation, label="Amplitude")

    plotly_fig = mpl_to_plotly(fig)

    main_bands = [t for t in plotly_fig.data if t.xaxis == "x" and t.fill == "toself"]
    cb_bands = [t for t in plotly_fig.data if t.xaxis == "x2" and t.fill == "toself"]
    assert len(main_bands) == len(cs.levels) - 1
    assert len(cb_bands) == len(cs.levels) - 1
    assert [t.fillcolor for t in cb_bands] == [t.fillcolor for t in main_bands]

    cb_axis = (
        plotly_fig.layout.yaxis2
        if orientation == "vertical"
        else plotly_fig.layout.xaxis2
    )
    assert cb_axis.type == "linear"
    assert list(cb_axis.range) == pytest.approx([cs.levels[0], cs.levels[-1]])
    assert cb_axis.title.text == "Amplitude"


def test_contourf_with_nonuniform_levels_colorbar():
    """Contourf plots with non-uniform levels and a colorbar export the
    colorbar bands and explicit level tick values."""
    x = np.linspace(-2, 2, 30)
    X, Y = np.meshgrid(x, x)
    Z = np.sin(3 * np.sqrt(X**2 + Y**2))
    levels = [-1.0, -0.2, 0.0, 0.2, 1.0]
    fig, ax = plt.subplots()
    cs = ax.contourf(X, Y, Z, levels=levels)
    fig.colorbar(cs, ax=ax)

    plotly_fig = mpl_to_plotly(fig)

    main_bands = [t for t in plotly_fig.data if t.xaxis == "x" and t.fill == "toself"]
    cb_bands = [t for t in plotly_fig.data if t.xaxis == "x2" and t.fill == "toself"]
    assert len(cb_bands) == len(main_bands) == len(levels) - 1
    assert [t.fillcolor for t in cb_bands] == [t.fillcolor for t in main_bands]
    assert plotly_fig.layout.yaxis2.type == "linear"
    assert list(plotly_fig.layout.yaxis2.tickvals) == pytest.approx(levels)


def test_hatched_contourf_colorbar_exports_fillpatterns():
    """Colorbar swatches for hatched contourf plots export their hatch
    patterns alongside their band colors."""
    x = np.linspace(-2, 2, 20)
    X, Y = np.meshgrid(x, x)
    Z = np.sin(X) * np.cos(Y)
    hatches = ["/", "\\", "|", "-"]
    fig, ax = plt.subplots()
    cs = ax.contourf(X, Y, Z, levels=4, hatches=hatches)
    fig.colorbar(cs, ax=ax)

    plotly_fig = mpl_to_plotly(fig)

    cb_bands = [t for t in plotly_fig.data if t.xaxis == "x2" and t.fill == "toself"]
    assert len(cb_bands) == len(cs.levels) - 1
    assert [t.fillpattern.shape for t in cb_bands] == [
        hatches[i % len(hatches)] for i in range(len(cb_bands))
    ]
    for t in cb_bands:
        assert t.fillpattern.bgcolor == t.fillcolor
        assert t.fillpattern.fgcolor == "#000000"


def test_hatched_contourf_colors_none_colorbar_exports_patterns():
    """Transparent hatched colorbar patches (colors='none') still export
    their hatch fillpatterns."""
    x = np.linspace(-2, 2, 20)
    X, Y = np.meshgrid(x, x)
    Z = np.sin(X) * np.cos(Y)
    fig, ax = plt.subplots()
    cs = ax.contourf(X, Y, Z, levels=4, colors="none", hatches=["/", "\\"])
    fig.colorbar(cs, ax=ax)

    plotly_fig = mpl_to_plotly(fig)

    cb_bands = [t for t in plotly_fig.data if t.xaxis == "x2" and t.fill == "toself"]
    assert len(cb_bands) == len(cs.levels) - 1
    assert [t.fillpattern.shape for t in cb_bands] == ["/", "\\", "/", "\\", "/", "\\"]
    assert all(t.fillpattern.bgcolor == "rgba(0,0,0,0)" for t in cb_bands)


@pytest.mark.parametrize("orientation", ["vertical", "horizontal"])
def test_contourf_extend_both_colorbar_exports_endcap_shapes(orientation):
    """Colorbar extend='both' triangular endcaps export as path shapes in
    colorbar axes domain coordinates with the under/over band colors."""
    x = np.linspace(-2, 2, 20)
    X, Y = np.meshgrid(x, x)
    Z = np.sin(X) * np.cos(Y)
    fig, ax = plt.subplots()
    cs = ax.contourf(X, Y, Z, levels=[-0.6, -0.2, 0.2, 0.6], extend="both")
    fig.colorbar(cs, ax=ax, orientation=orientation)

    plotly_fig = mpl_to_plotly(fig)

    shapes = plotly_fig.layout.shapes
    assert len(shapes) == 2
    assert all(
        s.type == "path" and s.xref == "x2 domain" and s.yref == "y2 domain"
        for s in shapes
    )
    assert "-0.05" in shapes[0].path
    assert "1.05" in shapes[1].path
    assert shapes[0].fillcolor == "#440154"
    assert shapes[1].fillcolor == "#FDE724"


def test_contourf_bands_not_in_legend():
    """Unlabeled contourf bands have showlegend=False so they do not appear
    as auto-named 'trace N' entries when a figure has a legend."""
    x = np.linspace(-2, 2, 30)
    X, Y = np.meshgrid(x, x)
    Z = np.sin(X) * np.cos(Y)
    fig, ax = plt.subplots()
    ax.contourf(X, Y, Z, levels=5)
    ax.plot([-2, 2], [-2, 2], color="red", label="threshold")
    ax.legend()

    plotly_fig = mpl_to_plotly(fig)

    assert plotly_fig.layout.showlegend is True
    filled = [t for t in plotly_fig.data if t.fill == "toself"]
    assert len(filled) > 0
    assert all(t.name is None and t.showlegend is False for t in filled)
    lines = [t for t in plotly_fig.data if t.fill is None]
    assert len(lines) == 1
    assert lines[0].name == "threshold"
    assert lines[0].showlegend is not False


def test_filled_path_collection_preserves_label_once():
    """A labeled filled path collection keeps its label and produces a single
    legend entry even across multiple paths, while unlabeled ones stay hidden."""
    x = np.linspace(0, 4 * np.pi, 100)
    fig, ax = plt.subplots()
    ax.fill_between(x, np.sin(x), 0, where=np.sin(x) > 0, label="positive")
    ax.fill_between(x, np.sin(x), 0, where=np.sin(x) < 0)
    ax.legend()

    plotly_fig = mpl_to_plotly(fig)

    assert plotly_fig.layout.showlegend is True
    labeled = [t for t in plotly_fig.data if t.name == "positive"]
    unlabeled = [t for t in plotly_fig.data if t.name is None]
    assert len(labeled) == 2
    assert sum(t.showlegend is not False for t in labeled) == 1
    assert len(unlabeled) == 2
    assert all(t.showlegend is False for t in unlabeled)


def test_contourf_hatches_keep_band_colors_and_patterns():
    """Hatched contourf bands keep their distinct colormap colors (instead of
    collapsing to the last band's color) and export their hatch patterns."""
    x = np.linspace(-2, 2, 20)
    X, Y = np.meshgrid(x, x)
    Z = np.sin(X) * np.cos(Y)

    fig_ref, ax_ref = plt.subplots()
    ax_ref.contourf(X, Y, Z, levels=4)
    ref_colors = [t.fillcolor for t in mpl_to_plotly(fig_ref).data]

    hatches = ["/", "\\", "|", "-"]
    fig, ax = plt.subplots()
    ax.contourf(X, Y, Z, levels=4, hatches=hatches)
    plotly_fig = mpl_to_plotly(fig)

    filled = [t for t in plotly_fig.data if t.fill == "toself"]
    assert [t.fillcolor for t in filled] == ref_colors
    assert len(set(t.fillcolor for t in filled)) == len(ref_colors)
    assert [t.fillpattern.shape for t in filled] == [
        hatches[i % len(hatches)] for i in range(len(filled))
    ]
    for t in filled:
        assert t.fillpattern.bgcolor == t.fillcolor
        assert t.fillpattern.fgcolor == "rgba(0,0,0,1.0)"


def test_contourf_hatches_with_none_entries_and_explicit_colors():
    """Hatched contourf with explicit colors and None/repeated hatch entries
    preserves every band color and leaves unhatched bands without a pattern."""
    x = np.linspace(-2, 2, 20)
    X, Y = np.meshgrid(x, x)
    Z = np.sin(X) * np.cos(Y)

    fig, ax = plt.subplots()
    ax.contourf(
        X,
        Y,
        Z,
        levels=4,
        colors=["red", "green", "blue", "yellow"],
        hatches=[None, "/", "xx", "+"],
    )
    plotly_fig = mpl_to_plotly(fig)

    filled = [t for t in plotly_fig.data if t.fill == "toself"]
    assert [t.fillcolor for t in filled] == [
        "rgba(255,0,0,1.0)",
        "rgba(0,128,0,1.0)",
        "rgba(0,0,255,1.0)",
        "rgba(255,255,0,1.0)",
        "rgba(255,0,0,1.0)",
        "rgba(0,128,0,1.0)",
    ]
    assert [t.fillpattern.shape for t in filled] == [None, "/", "x", "+", None, "/"]


def test_polar_contourf_converts_with_split_subpaths():
    """Filled contour plots on polar axes convert to filled scatterpolar
    traces with theta in degrees and None separating disjoint subpaths."""
    theta = np.linspace(0, 2 * np.pi, 60)
    r = np.linspace(0, 1, 25)
    T, R = np.meshgrid(theta, r)
    fig, ax = plt.subplots(subplot_kw={"projection": "polar"})
    cs = ax.contourf(T, R, R * np.sin(3 * T), levels=6)

    plotly_fig = mpl_to_plotly(fig)

    filled = [
        t for t in plotly_fig.data if t.type == "scatterpolar" and t.fill == "toself"
    ]
    assert len(filled) == len(cs.levels) - 1
    assert all(t.subplot == "polar" for t in filled)
    assert all(t.showlegend is False for t in filled)
    assert any(None in t.theta for t in filled)
    for t in filled:
        assert [v is None for v in t.theta] == [v is None for v in t.r]
    all_theta = [v for t in filled for v in t.theta if v is not None]
    all_r = [v for t in filled for v in t.r if v is not None]
    assert min(all_theta) == pytest.approx(0.0, abs=1e-6)
    assert max(all_theta) == pytest.approx(360.0, abs=1e-6)
    assert min(all_r) == pytest.approx(0.0, abs=1e-6)
    assert max(all_r) == pytest.approx(1.0, abs=1e-6)


def test_polar_filled_path_collection_compound_path():
    """Compound filled path collections on polar axes separate disjoint
    subpaths with None and close Z subpaths at their start vertex."""
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path

    p1 = Path(
        [(0, 0.5), (np.pi / 2, 0.5), (np.pi / 2, 1.0), (0, 0)],
        [Path.MOVETO, Path.LINETO, Path.LINETO, Path.CLOSEPOLY],
    )
    p2 = Path(
        [(np.pi, 0.5), (3 * np.pi / 2, 0.5), (3 * np.pi / 2, 1.0), (0, 0)],
        [Path.MOVETO, Path.LINETO, Path.LINETO, Path.CLOSEPOLY],
    )
    fig, ax = plt.subplots(subplot_kw={"projection": "polar"})
    ax.add_collection(
        PatchCollection([PathPatch(Path.make_compound_path(p1, p2))], facecolor="teal")
    )

    plotly_fig = mpl_to_plotly(fig)

    (trace,) = [t for t in plotly_fig.data if t.type == "scatterpolar"]
    assert trace.fill == "toself"
    split = list(trace.theta).index(None)
    assert list(trace.theta[:split]) == pytest.approx([0.0, 90.0, 90.0, 0.0])
    assert list(trace.r[:split]) == pytest.approx([0.5, 0.5, 1.0, 0.5])
    assert list(trace.theta[split + 1 :]) == pytest.approx([180.0, 270.0, 270.0, 180.0])
    assert list(trace.r[split + 1 :]) == pytest.approx([0.5, 0.5, 1.0, 0.5])


def test_filled_path_collection_exports_edge_linestyle():
    """Filled path collections export per-path edge dash styles."""
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Rectangle

    fig, ax = plt.subplots()
    pc = PatchCollection(
        [Rectangle((0, 0), 1, 1), Rectangle((2, 0), 1, 1)],
        facecolor="lightblue",
        edgecolor="crimson",
        linewidth=2,
        linestyle=["--", ":"],
    )
    ax.add_collection(pc)
    ax.set_xlim(-1, 4)
    ax.set_ylim(-1, 2)

    plotly_fig = mpl_to_plotly(fig)

    assert [t.line.dash for t in plotly_fig.data] == ["7.4px,3.2px", "2px,3.3px"]


def test_polar_filled_path_collection_exports_edge_linestyle():
    """Filled path collections on polar axes export edge dash styles."""
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Rectangle

    fig, ax = plt.subplots(subplot_kw={"projection": "polar"})
    pc = PatchCollection(
        [Rectangle((0, 0.2), np.pi / 2, 0.6)],
        facecolor="teal",
        edgecolor="black",
        linewidth=2,
        linestyle="--",
    )
    ax.add_collection(pc)

    plotly_fig = mpl_to_plotly(fig)

    assert plotly_fig.data[0].line.dash == "7.4px,3.2px"


def test_hidden_path_collections_are_skipped():
    """Path collections with visible=False (such as hidden contourf, contour,
    or scatter collections) are not exported as traces."""
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Rectangle

    x = np.linspace(-2, 2, 20)
    X, Y = np.meshgrid(x, x)
    Z = np.sin(X) * np.cos(Y)

    fig, ax = plt.subplots()
    cs_fill = ax.contourf(X, Y, Z, levels=4)
    cs_fill.set_visible(False)
    cs_lines = ax.contour(X, Y, Z, levels=4)
    cs_lines.set_visible(False)
    sc = ax.scatter([0, 1], [0, 1])
    sc.set_visible(False)
    ax.add_collection(
        PatchCollection([Rectangle((-1, -1), 1, 1)], facecolor="lightblue")
    )

    plotly_fig = mpl_to_plotly(fig)

    assert len(plotly_fig.data) == 1
    assert plotly_fig.data[0].fill == "toself"
    assert plotly_fig.data[0].fillcolor == "rgba(173,216,230,1.0)"


def test_filled_path_collection_curve_codes():
    """Filled paths with Bezier curve codes export every vertex of each
    subpath, so the curved outline spans its full extent and the following
    subpath keeps its own vertices."""
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path

    circle = Path.circle(center=(1, 1), radius=0.5)
    square = Path(
        [(2, 0.5), (3, 0.5), (3, 1.5), (2, 1.5), (2, 0.5)],
        [Path.MOVETO, Path.LINETO, Path.LINETO, Path.LINETO, Path.CLOSEPOLY],
    )
    fig, ax = plt.subplots()
    ax.add_collection(
        PatchCollection([PathPatch(Path.make_compound_path(circle, square))])
    )
    ax.set_xlim(0, 4)
    ax.set_ylim(0, 2)
    plotly_fig = mpl_to_plotly(fig)
    (trace,) = [t for t in plotly_fig.data if t.fill == "toself"]
    split = list(trace.x).index(None)
    circle_x = trace.x[:split]
    circle_y = trace.y[:split]
    assert min(circle_x) == pytest.approx(0.5, abs=0.02)
    assert max(circle_x) == pytest.approx(1.5, abs=0.02)
    assert min(circle_y) == pytest.approx(0.5, abs=0.02)
    assert max(circle_y) == pytest.approx(1.5, abs=0.02)
    assert list(zip(trace.x[split + 1 :], trace.y[split + 1 :])) == [
        (2, 0.5),
        (3, 0.5),
        (3, 1.5),
        (2, 1.5),
        (2, 0.5),
    ]


def test_axis_linecolor_defaults_to_black():
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])

    plotly_fig = mpl_to_plotly(fig)

    assert plotly_fig.layout.xaxis.linecolor == "#000000"
    assert plotly_fig.layout.yaxis.linecolor == "#000000"


def test_custom_axis_linecolors_are_preserved():
    fig, ax = plt.subplots()
    ax.spines["bottom"].set_color("red")
    ax.spines["left"].set_color("green")
    ax.plot([0, 1], [0, 1])

    plotly_fig = mpl_to_plotly(fig)

    assert plotly_fig.layout.xaxis.linecolor == "#FF0000"
    assert plotly_fig.layout.yaxis.linecolor == "#008000"


def test_axis_linecolor_follows_right_axis_side():
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    ax2 = ax.twinx()
    ax2.plot([0, 1], [1, 0])
    ax2.spines["right"].set_color("red")

    plotly_fig = mpl_to_plotly(fig)

    assert plotly_fig.layout.yaxis2.side == "right"
    assert plotly_fig.layout.yaxis2.linecolor == "#FF0000"


def test_axis_linecolor_follows_top_axis_side():
    fig, ax = plt.subplots()
    ax.spines["bottom"].set_visible(False)
    ax.spines["top"].set_color("red")
    ax.xaxis.set_ticks_position("top")
    ax.plot([0, 1], [0, 1])

    plotly_fig = mpl_to_plotly(fig)

    assert plotly_fig.layout.xaxis.side == "top"
    assert plotly_fig.layout.xaxis.linecolor == "#FF0000"


def test_filled_path_collection_date_xaxis():
    """Filled path collections with date x-values must export date strings,
    not raw matplotlib date numbers."""
    dates = [
        datetime.datetime(2023, 1, 1) + datetime.timedelta(days=i) for i in range(10)
    ]
    fig, ax = plt.subplots()
    ax.fill_between(dates, np.sin(np.arange(10)), np.cos(np.arange(10)))
    plotly_fig = mpl_to_plotly(fig)
    filled = [t for t in plotly_fig.data if t.fill == "toself"]
    assert len(filled) >= 1
    assert all(isinstance(x, str) for x in filled[0].x)


def test_background_colors_from_matplotlib_defaults():
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])

    plotly_fig = mpl_to_plotly(fig)

    assert plotly_fig.layout.plot_bgcolor == "#FFFFFF"
    assert plotly_fig.layout.paper_bgcolor == "#FFFFFF"


def test_stairs_converts_to_step_line():
    fig, ax = plt.subplots()
    ax.stairs([0.0, 1.0, 0.0], [0.0, 1.0, 2.0, 3.0])
    plotly_fig = mpl_to_plotly(fig)
    assert len(plotly_fig.data) == 1
    trace = plotly_fig.data[0]
    assert trace.mode == "lines"
    assert tuple(trace.x) == (0.0, 1.0, 1.0, 2.0, 2.0, 3.0)
    assert tuple(trace.y) == (0.0, 0.0, 1.0, 1.0, 0.0, 0.0)


def test_stairs_date_xaxis():
    """Stairs with date x-values must export date strings."""
    dates = [
        datetime.datetime(2023, 1, 1) + datetime.timedelta(days=i) for i in range(4)
    ]
    fig, ax = plt.subplots()
    ax.stairs([0.0, 1.0, 0.0], dates)

    plotly_fig = mpl_to_plotly(fig)

    assert plotly_fig.layout.xaxis.type == "date"
    trace = plotly_fig.data[0]
    assert all(isinstance(x, str) for x in trace.x)


def test_stairs_fill_converts_to_filled_area():
    """Filled stairs must export the patch facecolor as a filled area."""
    fig, ax = plt.subplots()
    ax.stairs([0.0, 1.0, 0.0], [0.0, 1.0, 2.0, 3.0], fill=True)

    plotly_fig = mpl_to_plotly(fig)

    trace = plotly_fig.data[0]
    assert trace.fill == "toself"
    assert trace.fillcolor == "#1F77B4"
    assert tuple(trace.x) == (0.0, 1.0, 1.0, 2.0, 2.0, 3.0)
    assert tuple(trace.y) == (0.0, 0.0, 1.0, 1.0, 0.0, 0.0)


def test_stairs_nan_values_split_into_disjoint_steps():
    """NaN values split stairs into separate step regions."""
    fig, ax = plt.subplots()
    ax.stairs([1.0, np.nan, 0.5], [0.0, 1.0, 2.0, 3.0], baseline=0.2)

    plotly_fig = mpl_to_plotly(fig)

    trace = plotly_fig.data[0]
    assert tuple(trace.x) == (0.0, 0.0, 1.0, 1.0, None, 2.0, 2.0, 3.0, 3.0)
    assert tuple(trace.y) == (0.2, 1.0, 1.0, 0.2, None, 0.2, 0.5, 0.5, 0.2)


def test_stairs_date_xaxis_with_nan_values():
    """NaN-separated stairs on a date axis must export date strings."""
    dates = [
        datetime.datetime(2023, 1, 1) + datetime.timedelta(days=i) for i in range(4)
    ]
    fig, ax = plt.subplots()
    ax.stairs([1.0, np.nan, 0.5], dates)

    plotly_fig = mpl_to_plotly(fig)

    trace = plotly_fig.data[0]
    assert None in trace.x
    assert all(isinstance(x, str) or x is None for x in trace.x)


def test_stairs_label_used_in_legend():
    """A labeled stairs patch must become a named legend entry."""
    fig, ax = plt.subplots()
    ax.stairs([0.0, 1.0, 0.0], [0.0, 1.0, 2.0, 3.0], label="my stairs")
    ax.legend()

    plotly_fig = mpl_to_plotly(fig)

    assert plotly_fig.layout.showlegend is True
    assert plotly_fig.data[0].name == "my stairs"
    assert plotly_fig.data[0].showlegend is not False


def test_stairs_without_label_hidden_from_legend():
    """An unlabeled stairs patch must not appear in the plotly legend."""
    fig, ax = plt.subplots()
    ax.stairs([0.0, 1.0, 0.0], [0.0, 1.0, 2.0, 3.0])
    ax.plot([0, 1], [2, 2], label="Labeled line")
    ax.legend()

    plotly_fig = mpl_to_plotly(fig)

    assert plotly_fig.layout.showlegend is True
    stairs = [trace for trace in plotly_fig.data if trace.name is None]
    assert len(stairs) == 1
    assert stairs[0].showlegend is False


def test_custom_background_colors_are_preserved():
    fig, ax = plt.subplots()
    fig.patch.set_facecolor("lightyellow")
    ax.set_facecolor("lightgray")
    ax.plot([0, 1], [0, 1])

    plotly_fig = mpl_to_plotly(fig)

    assert plotly_fig.layout.plot_bgcolor == "#D3D3D3"
    assert plotly_fig.layout.paper_bgcolor == "#FFFFE0"


def test_semitransparent_axes_background_preserved():
    """Axes backgrounds with alpha export as mpl-style rgba strings, which
    must be passed through as-is, not re-parsed by export_color."""
    fig, ax = plt.subplots()
    ax.set_facecolor((0.1, 0.2, 0.3, 0.4))
    ax.plot([0, 1], [0, 1])

    plotly_fig = mpl_to_plotly(fig)

    assert plotly_fig.layout.plot_bgcolor == "rgba(26, 51, 76, 0.4)"


def test_histogram_converts():
    """Histograms must convert without error and keep bargap in plotly's
    valid [0, 1] range; get_bar_gap can return a gap with floating point
    noise for touching bars, which plotly rejects."""
    # Seed 0 makes the first gap slightly negative (-4.4e-16)
    rng = np.random.RandomState(0)
    fig, ax = plt.subplots()
    ax.hist(rng.randn(10000), 30)

    plotly_fig = mpl_to_plotly(fig)

    assert len(plotly_fig.data) == 1
    assert plotly_fig.layout.bargap == 0


def test_line_color_is_valid_plotly_color():
    """Converted line colors are valid plotly color strings: plotly rejects
    a space between 'rgba' and the opening parenthesis."""
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], color="red")

    plotly_fig = mpl_to_plotly(fig)

    assert plotly_fig.data[0].line.color == "rgba(255, 0, 0, 1)"


def test_non_arithmetic_progression_xtickvals():
    xticks = [0.01, 0.53, 0.75]
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    ax.set_xticks(xticks)

    plotly_fig = mpl_to_plotly(fig)

    assert plotly_fig.layout.xaxis.tickvals == tuple(xticks)


def test_non_arithmetic_progression_yticks():
    yticks = [0.01, 0.53, 0.75]
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    ax.set_yticks(yticks)

    plotly_fig = mpl_to_plotly(fig)

    assert plotly_fig.layout.yaxis.tickvals == tuple(yticks)


def test_non_arithmetic_progression_xticktext():
    xtickvals = [0.01, 0.53, 0.75]
    xticktext = ["Baseline", "param = 1", "param = 2"]
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    ax.set_xticks(xtickvals, xticktext)

    plotly_fig = mpl_to_plotly(fig)

    assert plotly_fig.layout.xaxis.tickvals == tuple(xtickvals)
    assert plotly_fig.layout.xaxis.ticktext == tuple(xticktext)


def test_fixed_formatter_ticktext():
    import matplotlib.ticker as ticker

    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    ax.xaxis.set_major_locator(ticker.FixedLocator([0.01, 0.53, 0.75]))
    ax.xaxis.set_major_formatter(
        ticker.FixedFormatter(["Baseline", "param = 1", "param = 2"])
    )

    plotly_fig = mpl_to_plotly(fig)

    assert plotly_fig.layout.xaxis.tickvals == (0.01, 0.53, 0.75)
    assert plotly_fig.layout.xaxis.ticktext == ("Baseline", "param = 1", "param = 2")


def test_no_legend_entries_for_internal_mpl_labels():
    """mpl internal labels (_nolegend_, _childN) must not become legend entries."""
    fig, ax = plt.subplots()
    ax.plot([0, 1, 2, 3], [0, 1, 0, 1], "b", [0, 1, 2, 3], [1, 0, 1, 0], "r--")

    plotly_fig = mpl_to_plotly(fig)

    assert plotly_fig.layout.showlegend == False
    assert all(t.name is None for t in plotly_fig.data)


def test_unlabeled_traces_hidden_from_legend_when_figure_has_legend():
    """Traces without labels must have showlegend=False when a figure has a legend."""
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label="Labeled line")
    ax.plot([0, 1], [1, 0])  # Unlabeled line
    ax.legend()

    plotly_fig = mpl_to_plotly(fig)

    assert plotly_fig.layout.showlegend == True
    assert len(plotly_fig.data) == 2
    assert plotly_fig.data[0].name == "Labeled line"
    assert plotly_fig.data[0].showlegend is not False
    assert plotly_fig.data[1].name is None
    assert plotly_fig.data[1].showlegend is False


def test_custom_date_xtickvals_are_converted():
    """Custom tick values on a date axis must be converted to date strings,
    not left as raw matplotlib date numbers or datetime objects."""
    dates = [datetime.datetime(2023, 1, i) for i in range(1, 11)]
    fig, ax = plt.subplots()
    ax.plot(dates, np.random.rand(10))
    ax.set_xticks(dates[::3])

    plotly_fig = mpl_to_plotly(fig)

    assert plotly_fig.layout.xaxis.tickvals == (
        "2023-01-01 00:00:00",
        "2023-01-04 00:00:00",
        "2023-01-07 00:00:00",
        "2023-01-10 00:00:00",
    )


def test_axhline_converts():
    """axhline converts to a layout shape spanning the axes width using x domain."""
    fig, ax = plt.subplots()
    ax.axhline(0.5)

    plotly_fig = mpl_to_plotly(fig)

    assert len(plotly_fig.data) == 0
    assert len(plotly_fig.layout.shapes) == 1
    shape = plotly_fig.layout.shapes[0]
    assert shape.type == "line"
    assert shape.x0 == 0
    assert shape.x1 == 1
    assert abs(shape.y0 - 0.5) < 1e-9
    assert abs(shape.y1 - 0.5) < 1e-9
    assert shape.xref == "x domain"
    assert shape.yref == "y"
    assert shape.line.color == "rgba(31, 119, 180, 1)"


def test_axvline_converts():
    """axvline converts to a layout shape spanning the axes height using y domain."""
    fig, ax = plt.subplots()
    ax.axvline(0.5)

    plotly_fig = mpl_to_plotly(fig)

    assert len(plotly_fig.data) == 0
    assert len(plotly_fig.layout.shapes) == 1
    shape = plotly_fig.layout.shapes[0]
    assert shape.type == "line"
    assert abs(shape.x0 - 0.5) < 1e-9
    assert abs(shape.x1 - 0.5) < 1e-9
    assert shape.y0 == 0
    assert shape.y1 == 1
    assert shape.xref == "x"
    assert shape.yref == "y domain"


def test_axline_horizontal_and_vertical():
    """Horizontal and vertical axline use domain coordinates on the spanned axis."""
    fig, ax = plt.subplots()
    ax.axline((0, 5), slope=0)
    ax.axline((3, 0), (3, 10))

    plotly_fig = mpl_to_plotly(fig)
    shapes = plotly_fig.layout.shapes
    assert len(shapes) == 2

    # Horizontal axline: xref is domain, y is data
    assert shapes[0].xref == "x domain"
    assert shapes[0].yref == "y"
    assert abs(shapes[0].x0 - 0.0) < 1e-9
    assert abs(shapes[0].x1 - 1.0) < 1e-9
    assert abs(shapes[0].y0 - 5.0) < 1e-9
    assert abs(shapes[0].y1 - 5.0) < 1e-9

    # Vertical axline: xref is data, yref is domain
    assert shapes[1].xref == "x"
    assert shapes[1].yref == "y domain"
    assert abs(shapes[1].x0 - 3.0) < 1e-9
    assert abs(shapes[1].x1 - 3.0) < 1e-9
    assert abs(shapes[1].y0 - 0.0) < 1e-9
    assert abs(shapes[1].y1 - 1.0) < 1e-9


def test_diagonal_axline_warns_and_is_skipped():
    """Diagonal axline emits a UserWarning for non-data Line2D coordinates."""
    fig, ax = plt.subplots()
    ax.axline((0.5, 0.5), slope=1)

    with pytest.warns(UserWarning, match="Line2D objects from matplotlib"):
        plotly_fig = mpl_to_plotly(fig)

    assert len(plotly_fig.data) == 0
    assert len(plotly_fig.layout.shapes) == 0


def test_axes_coordinate_segments_keep_their_endpoints():
    """Two-point lines in axes coordinates convert to shapes in axes domain
    coordinates with their exact endpoints."""
    fig, ax = plt.subplots()
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.plot([0.2, 0.4], [0.5, 0.5], transform=ax.transAxes)
    ax.plot([0.2, 0.4], [0.2, 0.6], transform=ax.transAxes)

    plotly_fig = mpl_to_plotly(fig)
    shapes = plotly_fig.layout.shapes
    assert len(shapes) == 2

    expected = [((0.2, 0.5), (0.4, 0.5)), ((0.2, 0.2), (0.4, 0.6))]
    for shape, ((x0, y0), (x1, y1)) in zip(shapes, expected):
        assert shape.type == "line"
        assert shape.xref == "x domain"
        assert shape.yref == "y domain"
        assert abs(shape.x0 - x0) < 1e-9
        assert abs(shape.y0 - y0) < 1e-9
        assert abs(shape.x1 - x1) < 1e-9
        assert abs(shape.y1 - y1) < 1e-9


def test_axes_coordinate_segment_on_subplot_uses_subplot_domain():
    """Axes-coordinate segments on a second subplot reference that subplot's domain."""
    fig, (ax1, ax2) = plt.subplots(1, 2)
    ax2.plot([0.1, 0.3], [0.7, 0.9], transform=ax2.transAxes)

    plotly_fig = mpl_to_plotly(fig)
    shapes = plotly_fig.layout.shapes
    assert len(shapes) == 1
    assert shapes[0].xref == "x2 domain"
    assert shapes[0].yref == "y2 domain"
    assert abs(shapes[0].x0 - 0.1) < 1e-9
    assert abs(shapes[0].y0 - 0.7) < 1e-9
    assert abs(shapes[0].x1 - 0.3) < 1e-9
    assert abs(shapes[0].y1 - 0.9) < 1e-9


def test_axvline_and_axhline_on_date_xaxis():
    """axvline and axhline on a date x-axis use proper domain and data coordinate references."""
    dates = [datetime.datetime(2023, 1, i) for i in range(1, 10)]
    fig, ax = plt.subplots()
    ax.plot(dates, range(len(dates)))
    ax.axvline(dates[4])
    ax.axhline(4)

    plotly_fig = mpl_to_plotly(fig)
    shapes = plotly_fig.layout.shapes
    assert len(shapes) == 2

    vline_shape = shapes[0]
    assert isinstance(vline_shape.x0, str)
    assert isinstance(vline_shape.x1, str)
    assert vline_shape.x0.startswith("2023-01-05")
    assert vline_shape.x1.startswith("2023-01-05")
    assert vline_shape.y0 == 0
    assert vline_shape.y1 == 1
    assert vline_shape.xref == "x"
    assert vline_shape.yref == "y domain"

    hline_shape = shapes[1]
    assert hline_shape.x0 == 0
    assert hline_shape.x1 == 1
    assert hline_shape.y0 == 4
    assert hline_shape.y1 == 4
    assert hline_shape.xref == "x domain"
    assert hline_shape.yref == "y"


def test_axhline_on_date_yaxis():
    """axhline with a datetime on a date y-axis exports date string coordinates."""
    dates = [datetime.datetime(2023, 1, i) for i in range(1, 10)]
    fig, ax = plt.subplots()
    ax.plot(range(len(dates)), dates)
    ax.axhline(dates[3])

    plotly_fig = mpl_to_plotly(fig)
    shapes = plotly_fig.layout.shapes
    assert len(shapes) == 1
    shape = shapes[0]
    assert shape.type == "line"
    assert shape.xref == "x domain"
    assert shape.yref == "y"
    assert abs(shape.x0 - 0.0) < 1e-9
    assert abs(shape.x1 - 1.0) < 1e-9
    assert isinstance(shape.y0, str)
    assert isinstance(shape.y1, str)
    assert shape.y0.startswith("2023-01-04")
    assert shape.y1.startswith("2023-01-04")


def test_reference_lines_custom_limits_and_subplots():
    """axhline and axvline respect custom domain limits and subplot axis references."""
    fig, (ax1, ax2) = plt.subplots(1, 2)
    ax1.axhline(0.5, xmin=0.2, xmax=0.8)
    ax2.axvline(3.0, ymin=0.1, ymax=0.9)

    plotly_fig = mpl_to_plotly(fig)
    shapes = plotly_fig.layout.shapes
    assert len(shapes) == 2

    # First subplot
    assert shapes[0].xref == "x domain"
    assert shapes[0].yref == "y"
    assert abs(shapes[0].x0 - 0.2) < 1e-9
    assert abs(shapes[0].x1 - 0.8) < 1e-9
    assert abs(shapes[0].y0 - 0.5) < 1e-9
    assert abs(shapes[0].y1 - 0.5) < 1e-9

    # Second subplot
    assert shapes[1].xref == "x2"
    assert shapes[1].yref == "y2 domain"
    assert abs(shapes[1].x0 - 3.0) < 1e-9
    assert abs(shapes[1].x1 - 3.0) < 1e-9
    assert abs(shapes[1].y0 - 0.1) < 1e-9
    assert abs(shapes[1].y1 - 0.9) < 1e-9


def test_axes_line_with_more_than_two_points_does_not_crash():
    """Axes-coordinate line with != 2 points does not crash and is ignored with a warning."""
    fig, ax = plt.subplots()
    ax.plot([0.1, 0.5, 0.9], [0.1, 0.5, 0.9], transform=ax.transAxes)

    with pytest.warns(UserWarning, match="Line2D objects from matplotlib"):
        plotly_fig = mpl_to_plotly(fig)
    assert len(plotly_fig.layout.shapes) == 0


def test_axes_line_two_points_markers_only_does_not_crash():
    """Axes-coordinate line with exactly two points but markers only (linestyle is None) does not crash."""
    fig, ax = plt.subplots()
    # Exactly two points, marker-only (linestyle=None)
    lines = ax.plot([0.1, 0.9], [0.1, 0.9], "o", transform=ax.transAxes)
    assert len(lines[0].get_xydata()) == 2
    assert lines[0].get_linestyle() == "None"

    with pytest.warns(UserWarning, match="Line2D objects from matplotlib"):
        plotly_fig = mpl_to_plotly(fig)
    assert len(plotly_fig.layout.shapes) == 0


def test_blended_transform_line_invalid_does_not_crash():
    """Blended transform line with != 2 points or marker only does not crash."""
    fig, ax = plt.subplots()
    trans = transforms.blended_transform_factory(ax.transData, ax.transAxes)
    line1 = matplotlib.lines.Line2D([0.1, 0.5, 0.9], [0.1, 0.5, 0.9], transform=trans)
    line2 = matplotlib.lines.Line2D(
        [0.1, 0.9], [0.1, 0.9], linestyle="None", marker="o", transform=trans
    )
    ax.add_line(line1)
    ax.add_line(line2)

    with pytest.warns(UserWarning, match="Line2D objects from matplotlib"):
        plotly_fig = mpl_to_plotly(fig)
    assert len(plotly_fig.layout.shapes) == 0


def test_dotted_line_dash_converts_to_dot():
    """Dotted lines (linestyle=':') convert to dash='dot'."""
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], linestyle=":")
    ax.axhline(0.5, linestyle=":")

    plotly_fig = mpl_to_plotly(fig)
    assert plotly_fig.data[0].line.dash == "dot"
    assert plotly_fig.layout.shapes[0].line.dash == "dot"


def test_convert_dash_returns_valid_plotly_dash_styles():
    """convert_dash maps standard styles to Plotly names and custom patterns to px lists."""
    import plotly.graph_objs as go
    from matplotlylib.mpltools import convert_dash

    expected_mappings = {
        "10,0": "solid",
        "6,6": "dash",
        "2,2": "dot",
        "4,4,2,4": "dashdot",
        "none": "solid",
        "7.4,3.2": "dash",
        "2.0,3.3": "dot",
        "12.8,3.2,2.0,3.2": "dashdot",
        "5,5": "5px,5px",
        "12,3,2,3": "12px,3px,2px,3px",
        "dashed": "dash",
        "dotted": "dot",
        "--": "dash",
        ":": "dot",
        "": "solid",
        None: "solid",
    }
    for inp, expected in expected_mappings.items():
        res = convert_dash(inp)
        assert res == expected, f"Input {inp!r} produced {res!r}, expected {expected!r}"
        # Confirm Plotly layout shape line and scatter line accept the converted dash
        shape_line = go.layout.shape.Line(dash=res)
        scatter_line = go.scatter.Line(dash=res)
        assert shape_line.dash == res
        assert scatter_line.dash == res


def test_uneven_custom_date_xtickvals_are_converted():
    """Unevenly spaced custom date ticks must be converted to date strings."""
    dates = [datetime.datetime(2023, 1, i) for i in range(1, 11)]
    ticks = [datetime.datetime(2023, 1, i) for i in [1, 3, 6, 10]]
    fig, ax = plt.subplots()
    ax.plot(dates, np.random.rand(10))
    ax.set_xticks(ticks)

    plotly_fig = mpl_to_plotly(fig)

    assert plotly_fig.layout.xaxis.tickvals == (
        "2023-01-01 00:00:00",
        "2023-01-03 00:00:00",
        "2023-01-06 00:00:00",
        "2023-01-10 00:00:00",
    )


def test_polar_plot_converts():
    """Polar plots convert to scatterpolar traces on a plotly polar layout,
    with theta converted from radians to degrees."""
    t = np.linspace(0, 2 * np.pi, 200)
    fig, ax = plt.subplots(subplot_kw={"projection": "polar"})
    ax.plot(t, 1 + 0.5 * np.sin(3 * t))

    plotly_fig = mpl_to_plotly(fig)

    trace = plotly_fig.data[0]
    assert trace.type == "scatterpolar"
    assert trace.subplot == "polar"
    assert np.allclose(trace.theta[0], 0)
    assert np.allclose(trace.r[0], 1)
    assert np.allclose(trace.theta[-1], 360)
    polar = plotly_fig.layout.polar
    assert polar.angularaxis.direction == "counterclockwise"
    assert polar.angularaxis.rotation == 0
    assert polar.angularaxis.ticktext[0] == "0°"
    assert polar.radialaxis.range == tuple(float(v) for v in ax.get_ylim())
    assert polar.bgcolor == "#FFFFFF"
    assert polar.angularaxis.gridcolor == "#B0B0B0"
    assert polar.radialaxis.gridcolor == "#B0B0B0"
    assert polar.angularaxis.linecolor == "#000000"
    assert polar.angularaxis.linewidth == 0.8
    assert polar.radialaxis.showline is False


def test_polar_grid_with_tuple_color():
    """Polar axes with tuple grid colors convert successfully."""
    fig, ax = plt.subplots(subplot_kw={"projection": "polar"})
    ax.grid(color=(0.5, 0.5, 0.5))
    plotly_fig = mpl_to_plotly(fig)

    assert plotly_fig.layout.polar.angularaxis.gridcolor == "#7F7F7F"
    assert plotly_fig.layout.polar.radialaxis.gridcolor == "#7F7F7F"


def test_cartesian_grid_with_tuple_color():
    """Cartesian axes with tuple grid colors convert successfully."""
    fig, ax = plt.subplots()
    ax.grid(color=(0.5, 0.5, 0.5))
    ax.plot([0, 1], [0, 1])
    plotly_fig = mpl_to_plotly(fig)

    assert plotly_fig.layout.xaxis.showgrid is True
    assert plotly_fig.layout.yaxis.showgrid is True


def test_custom_date_xtickvals_given_as_numbers_are_converted():
    """Custom date ticks given as matplotlib date numbers must be converted
    to date strings."""
    import matplotlib.dates as mdates

    dates = [datetime.datetime(2023, 1, i) for i in range(1, 11)]
    fig, ax = plt.subplots()
    ax.plot(dates, np.random.rand(10))
    ax.set_xticks([mdates.date2num(d) for d in dates[::3]])

    plotly_fig = mpl_to_plotly(fig)

    assert plotly_fig.layout.xaxis.tickvals == (
        "2023-01-01 00:00:00",
        "2023-01-04 00:00:00",
        "2023-01-07 00:00:00",
        "2023-01-10 00:00:00",
    )


def test_fill_converts():
    """plt.fill polygons convert to filled scatter traces."""
    x = np.linspace(0, 2 * np.pi, 50)
    fig, ax = plt.subplots()
    ax.fill(x, np.sin(x), "g")

    plotly_fig = mpl_to_plotly(fig)

    assert len(plotly_fig.data) == 1
    trace = plotly_fig.data[0]
    assert trace.type == "scatter"
    assert trace.fill == "toself"
    assert np.allclose(trace.x, np.append(x, x[0]))
    assert np.allclose(trace.y, np.append(np.sin(x), np.sin(x[0])))
    assert trace.fillcolor == "#007F00"
    assert trace.line.color == "rgba(0,0,0,0)"


def test_fill_with_legend_label():
    """plt.fill polygons with labels export their name and show in legend."""
    fig, ax = plt.subplots()
    ax.fill([0, 1, 2], [0, 2, 0], "b", label="Shaded Area")
    ax.fill([0, 1, 2], [0, 1, 0], "g")
    ax.plot([0, 1, 2], [1, 1, 1], "r-", label="Threshold")
    ax.legend()

    plotly_fig = mpl_to_plotly(fig)

    assert plotly_fig.layout.showlegend is True
    assert len(plotly_fig.data) == 3

    labeled_fill = next(
        t for t in plotly_fig.data if t.fill == "toself" and t.name == "Shaded Area"
    )
    assert labeled_fill.showlegend is not False

    unlabeled_fill = next(
        t for t in plotly_fig.data if t.fill == "toself" and t.name is None
    )
    assert unlabeled_fill.showlegend is False


@pytest.mark.parametrize(
    "linestyle, dash",
    [("-", "solid"), ("--", "dash"), (":", "dot"), ("-.", "dashdot")],
)
def test_fill_outline_exports_line_style(linestyle, dash):
    """plt.fill polygon outlines export their matplotlib line style as dash."""
    fig, ax = plt.subplots()
    ax.fill([0, 1, 1], [0, 0, 1], edgecolor="k", linewidth=3, linestyle=linestyle)

    plotly_fig = mpl_to_plotly(fig)

    assert plotly_fig.data[0].line.dash == dash


def test_fill_outline_returns_to_first_vertex():
    """plt.fill polygon outlines end at their first vertex, so plotly draws
    the closing edge."""
    fig, ax = plt.subplots()
    ax.fill([0, 1, 1], [0, 0, 1], edgecolor="k")

    plotly_fig = mpl_to_plotly(fig)

    assert plotly_fig.data[0].x == (0, 1, 1, 0)
    assert plotly_fig.data[0].y == (0, 0, 1, 0)


def test_open_polygon_outline_ends_at_last_vertex():
    """Polygons with closed=False export their vertices as given."""
    fig, ax = plt.subplots()
    ax.add_patch(
        matplotlib.patches.Polygon(
            [[0, 0], [1, 0], [1, 1]], closed=False, fill=False, edgecolor="k"
        )
    )
    ax.set_xlim(-1, 2)
    ax.set_ylim(-1, 2)

    plotly_fig = mpl_to_plotly(fig)

    assert plotly_fig.data[0].x == (0, 1, 1)
    assert plotly_fig.data[0].y == (0, 0, 1)


def test_fill_between_outline_ends_at_first_vertex_once():
    """fill_between paths, which end at their first vertex, export each
    vertex once."""
    fig, ax = plt.subplots()
    ax.fill_between([0, 1, 2], [0, 1, 0], [1, 2, 1], edgecolor="k")

    plotly_fig = mpl_to_plotly(fig)

    assert plotly_fig.data[0].x == (0, 0, 1, 2, 2, 2, 1, 0)
    assert plotly_fig.data[0].y == (1, 0, 1, 0, 1, 1, 2, 1)


def test_unfilled_polygons_export_outline_only():
    """Polygons without a face (step histograms, fill=False, facecolor
    "none") export as outline-only traces, with no fill color."""
    fig, ax = plt.subplots()
    ax.hist([1, 2, 2, 3], bins=3, histtype="step")
    ax.add_patch(
        matplotlib.patches.Polygon(
            [[1, 0.5], [2, 2.5], [3, 0.5]], fill=False, edgecolor="g"
        )
    )
    ax.fill([0, 1, 1], [0, 0, 1], facecolor="none", edgecolor="k")

    plotly_fig = mpl_to_plotly(fig)

    assert len(plotly_fig.data) == 3
    assert [t.fill for t in plotly_fig.data] == [None, None, None]
    assert [t.fillcolor for t in plotly_fig.data] == [None, None, None]


def test_only_visible_fill_polygons_export():
    """Only visible plt.fill polygons export as traces."""
    fig, ax = plt.subplots()
    ax.fill([0, 1, 1], [0, 0, 1], "b")
    hidden = ax.fill([0, 0, 1], [0, 1, 1], "r")
    hidden[0].set_visible(False)

    plotly_fig = mpl_to_plotly(fig)

    assert len(plotly_fig.data) == 1
    assert plotly_fig.data[0].fillcolor == "#0000FF"


@pytest.mark.parametrize(
    "make_patch",
    [
        lambda: matplotlib.patches.Circle((0.5, 0.5), 0.3, color="r"),
        lambda: matplotlib.patches.Ellipse((0.5, 0.5), 0.6, 0.3, angle=30, color="r"),
        lambda: matplotlib.patches.Wedge((0.5, 0.5), 0.4, 30, 270, color="r"),
        lambda: matplotlib.patches.PathPatch(
            matplotlib.path.Path(
                [(0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.5, 0.6), (0.2, 0.2)],
                [
                    matplotlib.path.Path.MOVETO,
                    matplotlib.path.Path.LINETO,
                    matplotlib.path.Path.LINETO,
                    matplotlib.path.Path.LINETO,
                    matplotlib.path.Path.CLOSEPOLY,
                ],
            ),
            color="r",
        ),
        lambda: matplotlib.patches.Rectangle((0.2, 0.3), 0.5, 0.4, color="r"),
    ],
    ids=["circle", "ellipse", "wedge", "pathpatch", "rectangle"],
)
def test_data_patches_export_as_filled_traces(make_patch):
    """Patches in data coordinates export as filled scatter traces."""
    fig, ax = plt.subplots()
    ax.add_patch(make_patch())

    plotly_fig = mpl_to_plotly(fig)

    assert len(plotly_fig.data) == 1
    assert plotly_fig.data[0].fill == "toself"
    assert plotly_fig.data[0].fillcolor == "#FF0000"


def test_circle_outline_points_lie_on_the_circle():
    """Circle outlines export points on the circle: the Bezier curves of the
    circle path are sampled along each curve."""
    fig, ax = plt.subplots()
    ax.add_patch(matplotlib.patches.Circle((0.5, 0.5), 0.3))

    plotly_fig = mpl_to_plotly(fig)

    x = np.array(plotly_fig.data[0].x)
    y = np.array(plotly_fig.data[0].y)
    assert len(x) > 25
    assert np.allclose(np.hypot(x - 0.5, y - 0.5), 0.3, atol=1e-3)


def test_patch_subpaths_export_separated_by_none():
    """Each subpath of a patch exports as its own closed outline, with None
    between subpaths."""
    M, L, Z = (
        matplotlib.path.Path.MOVETO,
        matplotlib.path.Path.LINETO,
        matplotlib.path.Path.CLOSEPOLY,
    )
    path = matplotlib.path.Path(
        [(0, 0), (1, 0), (1, 1), (0, 1), (0, 0)]
        + [(2, 2), (3, 2), (3, 3), (2, 3), (2, 2)],
        [M, L, L, L, Z] * 2,
    )
    fig, ax = plt.subplots()
    ax.add_patch(matplotlib.patches.PathPatch(path, edgecolor="k", facecolor="c"))

    plotly_fig = mpl_to_plotly(fig)

    assert plotly_fig.data[0].x == (0, 1, 1, 0, 0, None, 2, 3, 3, 2, 2)
    assert plotly_fig.data[0].y == (0, 0, 1, 1, 0, None, 2, 2, 3, 3, 2)


def test_tick_label_color_exports():
    """Tick label colors are exported to the plotly tickfont."""
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])

    plotly_fig = mpl_to_plotly(fig)

    assert plotly_fig.layout.xaxis.tickfont.color == "#000000"


def test_dark_tick_label_color_exports():
    """Dark-background tick label colors are exported to the plotly
    tickfont."""
    with plt.style.context("dark_background"):
        fig, ax = plt.subplots()
        ax.plot([0, 1], [0, 1])

        plotly_fig = mpl_to_plotly(fig)

    assert plotly_fig.layout.xaxis.tickfont.color == "#FFFFFF"


def test_transparent_tick_label_color_exports():
    """Transparent tick label colors ('none') export as transparent rgba."""
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    ax.tick_params(labelcolor="none")

    plotly_fig = mpl_to_plotly(fig)

    assert plotly_fig.layout.xaxis.tickfont.color == "rgba(0,0,0,0)"
    assert plotly_fig.layout.yaxis.tickfont.color == "rgba(0,0,0,0)"


def test_contour_rings_are_closed():
    """Closed contour loops (Z codes) must close in plotly, not leave a gap."""
    x = np.linspace(-3, 3, 50)
    X, Y = np.meshgrid(x, x)
    fig, ax = plt.subplots()
    ax.contour(X, Y, X**2 + Y**2, levels=[1, 4])
    plotly_fig = mpl_to_plotly(fig)

    assert len(plotly_fig.data) == 2
    assert plotly_fig.data[0].x[0] == plotly_fig.data[0].x[-1]
    assert plotly_fig.data[0].y[0] == plotly_fig.data[0].y[-1]
    assert plotly_fig.data[1].x[0] == plotly_fig.data[1].x[-1]
    assert plotly_fig.data[1].y[0] == plotly_fig.data[1].y[-1]


def test_disjoint_contour_subpaths_are_separated_by_none():
    """Disjoint subpaths of one contour level are drawn in a single trace,
    separated by None so plotly does not connect them."""
    x = np.linspace(-3, 3, 61)
    X, Y = np.meshgrid(x, x)
    # two separate bumps: the 0.5 level is two disjoint rings in one path
    Z = np.exp(-((X + 1.5) ** 2 + Y**2)) + np.exp(-((X - 1.5) ** 2 + Y**2))
    fig, ax = plt.subplots()
    ax.contour(X, Y, Z, levels=[0.5])
    plotly_fig = mpl_to_plotly(fig)

    assert len(plotly_fig.data) == 1
    xs = list(plotly_fig.data[0].x)
    ys = list(plotly_fig.data[0].y)
    x_gaps = [i for i, v in enumerate(xs) if v is None]
    y_gaps = [i for i, v in enumerate(ys) if v is None]
    assert len(x_gaps) == 1
    assert x_gaps == y_gaps

    gap = x_gaps[0]
    rings = [(xs[:gap], ys[:gap]), (xs[gap + 1 :], ys[gap + 1 :])]
    for ring_x, ring_y in rings:
        assert len(ring_x) > 2
        # each ring is closed
        assert ring_x[0] == ring_x[-1]
        assert ring_y[0] == ring_y[-1]
    # one ring around each bump, so no segment bridges the two
    left, right = sorted(rings, key=lambda ring: ring[0][0])
    assert max(left[0]) < 0
    assert min(right[0]) > 0


def test_line_collection_date_xaxis():
    """Line collections with date x-values must export date strings,
    not raw matplotlib date numbers."""
    dates = [
        datetime.datetime(2023, 1, 1) + datetime.timedelta(days=i) for i in range(10)
    ]
    y = np.linspace(0, 10, 10)
    X, Y = np.meshgrid(mdates.date2num(dates), y)
    fig, ax = plt.subplots()
    ax.xaxis_date()
    ax.contour(X, Y, np.sin(X) * np.cos(Y), 5)
    plotly_fig = mpl_to_plotly(fig)
    lines = [t for t in plotly_fig.data if t.mode == "lines"]
    assert len(lines) >= 1
    assert any(isinstance(x, str) for t in lines for x in t.x)
    assert all(x is None or isinstance(x, str) for t in lines for x in t.x)


def test_contour_line_dash_styles():
    """Each contour level keeps its matplotlib dash pattern, exported as a
    px dash list (matplotlib's pattern is already scaled by line width)."""
    x = np.linspace(-3, 3, 30)
    X, Y = np.meshgrid(x, x)
    fig, ax = plt.subplots()
    ax.contour(
        X,
        Y,
        np.sin(X) * np.cos(Y),
        levels=[-0.5, -0.25, 0.25, 0.5],
        colors="k",
        linewidths=1.5,
        linestyles=["dashed", "solid", "dotted", (0, (5, 2, 1, 2))],
    )
    plotly_fig = mpl_to_plotly(fig)

    assert [t.line.dash for t in plotly_fig.data] == [
        "5.55px,2.4px",
        "solid",
        "1.5px,2.475px",
        "7.5px,3px,1.5px,3px",
    ]


def test_contour_line_dash_scales_with_linewidth():
    """matplotlib scales dash patterns by line width; the export follows."""
    x = np.linspace(-3, 3, 30)
    X, Y = np.meshgrid(x, x)
    fig, ax = plt.subplots()
    ax.contour(
        X, Y, np.sin(X) * np.cos(Y), levels=[0.5], linewidths=3, linestyles="dashed"
    )
    plotly_fig = mpl_to_plotly(fig)

    assert len(plotly_fig.data) == 1
    assert plotly_fig.data[0].line.width == 3
    assert plotly_fig.data[0].line.dash == "11.1px,4.8px"


def test_contour_lines_showlegend_false():
    """Contour line traces have showlegend=False so they do not produce legend entries."""
    x = np.linspace(-3, 3, 30)
    X, Y = np.meshgrid(x, x)
    fig, ax = plt.subplots()
    ax.contour(X, Y, np.sin(X) * np.cos(Y), levels=[-0.5, 0.5])
    plotly_fig = mpl_to_plotly(fig)

    assert len(plotly_fig.data) >= 1
    assert all(t.showlegend is False for t in plotly_fig.data)


def test_contour_lines_not_in_legend():
    """Contour lines do not appear in the legend even when a figure legend is present."""
    x = np.linspace(-3, 3, 30)
    X, Y = np.meshgrid(x, x)
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label="Line")
    ax.contour(X, Y, np.sin(X) * np.cos(Y), levels=[-0.5, 0.5])
    ax.legend()
    plotly_fig = mpl_to_plotly(fig)

    contour_traces = [t for t in plotly_fig.data if t.name != "Line"]
    assert len(contour_traces) >= 1
    assert all(t.showlegend is False for t in contour_traces)


def test_consecutive_same_style_lines_grouped_into_one_trace():
    """Contour levels with identical styles share one trace on matplotlib 3.8
    and newer, which hands all levels over as a single collection."""
    x = np.linspace(-3, 3, 30)
    X, Y = np.meshgrid(x, x)
    fig, ax = plt.subplots()
    # 4 contour levels, all black, solid, width 1.5
    ax.contour(
        X,
        Y,
        X**2 + Y**2,
        levels=[1, 2, 3, 4],
        colors="k",
        linestyles="solid",
        linewidths=1.5,
    )
    plotly_fig = mpl_to_plotly(fig)

    # All 4 levels share the same style
    assert (
        len({(t.line.color, t.line.width, t.line.dash) for t in plotly_fig.data}) == 1
    )
    if Version(matplotlib.__version__) >= Version("3.8"):
        # matplotlib >= 3.8 hands the levels over as one collection, so they
        # are grouped into 1 trace with the distinct levels separated by None
        assert len(plotly_fig.data) == 1
        assert plotly_fig.data[0].x.count(None) >= 3
    else:
        # older matplotlib emits one collection per level
        assert len(plotly_fig.data) == 4


def test_mixed_style_lines_group_consecutive_matches():
    """Consecutive paths with matching styles share a trace and differing
    styles start a new one on matplotlib 3.8 and newer."""
    x = np.linspace(-3, 3, 30)
    X, Y = np.meshgrid(x, x)
    fig, ax = plt.subplots()
    # 4 levels: 2 negative (dashed by default in mpl), 2 positive (solid by default)
    ax.contour(
        X,
        Y,
        np.sin(X) * np.cos(Y),
        levels=[-0.5, -0.25, 0.25, 0.5],
        colors="k",
        linewidths=1.5,
    )
    plotly_fig = mpl_to_plotly(fig)

    dashes = [t.line.dash for t in plotly_fig.data]
    if Version(matplotlib.__version__) >= Version("3.8"):
        # 2 dashed levels grouped into 1 trace, 2 solid levels grouped into 1 trace
        assert dashes == ["5.55px,2.4px", "solid"]
    else:
        # older matplotlib emits one collection per level
        assert dashes == ["5.55px,2.4px"] * 2 + ["solid"] * 2


def test_multiple_polar_subplots_domain():
    """Multiple polar subplots have distinct, non-overlapping domains."""
    fig, (ax1, ax2) = plt.subplots(1, 2, subplot_kw={"projection": "polar"})
    ax1.plot([0, 1], [0, 1])
    ax2.plot([0, 1], [0, 2])

    plotly_fig = mpl_to_plotly(fig)

    assert plotly_fig.layout.polar.domain.x is not None
    assert plotly_fig.layout.polar2.domain.x is not None
    assert plotly_fig.layout.polar.domain.x[1] <= plotly_fig.layout.polar2.domain.x[0]


def test_mixed_cartesian_and_polar_subplots_domain():
    """Figures with both cartesian and polar subplots assign non-overlapping domains."""
    fig = plt.figure()
    ax1 = fig.add_subplot(121)
    ax2 = fig.add_subplot(122, projection="polar")
    ax1.plot([0, 1], [0, 1])
    ax2.plot([0, 1], [0, 2])

    plotly_fig = mpl_to_plotly(fig)

    assert plotly_fig.layout.xaxis.domain is not None
    assert plotly_fig.layout.polar.domain.x is not None
    assert plotly_fig.layout.xaxis.domain[1] <= plotly_fig.layout.polar.domain.x[0]


def _polar_axes(mixed):
    """Return a figure and its polar axes, after a cartesian line plot if mixed."""
    if mixed:
        fig = plt.figure(figsize=(9, 4))
        fig.add_subplot(1, 2, 1).plot([0, 1], [0, 1])
        return fig, fig.add_subplot(1, 2, 2, projection="polar")
    fig = plt.figure()
    return fig, fig.add_subplot(projection="polar")


_SKIPPED_POLAR_ARTISTS = {
    "bar": (lambda ax: ax.bar([0.5, 1.5], [1, 2], width=0.5), "Bars on polar"),
    "hist": (lambda ax: ax.hist([0.5, 1.5, 1.6], bins=3), "Bars on polar"),
    "stairs": (lambda ax: ax.stairs([1, 2], [0, 1, 2]), "Step paths on polar"),
    "xlabel": (lambda ax: ax.set_xlabel("angle"), "Axis labels on polar"),
    "ylabel": (lambda ax: ax.set_ylabel("radius"), "Axis labels on polar"),
}


@pytest.mark.parametrize("mixed", [False, True], ids=["polar", "mixed"])
@pytest.mark.parametrize("name", list(_SKIPPED_POLAR_ARTISTS))
def test_polar_bars_steps_and_labels_warn_and_are_skipped(name, mixed):
    """Bars, step paths, and axis labels on polar axes are skipped with a
    warning; the cartesian subplot of a mixed figure keeps only its own line
    and has no axis titles."""
    draw, message = _SKIPPED_POLAR_ARTISTS[name]
    fig, ax = _polar_axes(mixed)
    draw(ax)

    with pytest.warns(UserWarning, match=message):
        plotly_fig = mpl_to_plotly(fig)

    assert [trace.type for trace in plotly_fig.data] == (["scatter"] if mixed else [])
    assert plotly_fig.layout.xaxis.title.text is None
    assert plotly_fig.layout.yaxis.title.text is None


@pytest.mark.parametrize("mixed", [False, True], ids=["polar", "mixed"])
def test_polar_data_text_is_a_paper_annotation(mixed):
    """Text in data coordinates on polar axes is a paper-referenced annotation
    at its position within the polar subplot domain, to within 0.002 paper
    units."""
    fig, ax = _polar_axes(mixed)
    ax.set_rlim(0, 1)
    text = ax.text(0.5, 0.5, "polar text")
    fx, fy = ax.transAxes.inverted().transform(
        text.get_transform().transform(text.get_position())
    )

    plotly_fig = mpl_to_plotly(fig)

    (annotation,) = plotly_fig.layout.annotations
    domain = plotly_fig.layout.polar.domain
    assert (annotation.xref, annotation.yref) == ("paper", "paper")
    assert annotation.x == pytest.approx(
        domain.x[0] + fx * (domain.x[1] - domain.x[0]), abs=2e-3
    )
    assert annotation.y == pytest.approx(
        domain.y[0] + fy * (domain.y[1] - domain.y[0]), abs=2e-3
    )


def test_polar_scatter_converts():
    """Scatter markers on polar axes convert to scatterpolar marker traces."""
    theta = np.random.rand(50) * 2 * np.pi
    r = np.random.rand(50)
    fig, ax = plt.subplots(subplot_kw={"projection": "polar"})
    ax.scatter(theta, r)

    plotly_fig = mpl_to_plotly(fig)

    trace = plotly_fig.data[0]
    assert trace.type == "scatterpolar"
    assert trace.mode == "markers"
    assert np.allclose(trace.theta, np.degrees(theta))
    assert np.allclose(trace.r, r)


def _polar_marker_traces(plotly_fig):
    return [
        t for t in plotly_fig.data if t.type == "scatterpolar" and t.mode == "markers"
    ]


def test_polar_scatter_with_line_collection():
    """Line collections on polar axes leave the scatter as the only marker trace."""
    fig, ax = plt.subplots(subplot_kw={"projection": "polar"})
    ax.vlines([0.5, 1.0], 0.2, 1.0)
    ax.scatter([np.pi / 2], [0.5])

    plotly_fig = mpl_to_plotly(fig)

    markers = _polar_marker_traces(plotly_fig)
    assert len(markers) == 1
    assert np.allclose(markers[0].theta, [90])
    assert np.allclose(markers[0].r, [0.5])


def test_polar_scatter_legend_handle_stays_in_legend():
    """A polar scatter with a legend converts to one marker trace."""
    fig, ax = plt.subplots(subplot_kw={"projection": "polar"})
    ax.scatter([np.pi / 2, np.pi], [0.5, 1.0], label="points")
    ax.legend()

    plotly_fig = mpl_to_plotly(fig)

    markers = _polar_marker_traces(plotly_fig)
    assert len(markers) == 1
    assert np.allclose(markers[0].theta, [90, 180])


def test_polar_scatter_offsets_in_axes_coordinates():
    """Polar scatter offsets in axes coordinates stay out of the data traces."""
    fig, ax = plt.subplots(subplot_kw={"projection": "polar"})
    ax.scatter([0.1, 0.9], [0.1, 0.9], transform=ax.transAxes)
    ax.scatter([np.pi / 2], [0.5])

    plotly_fig = mpl_to_plotly(fig)

    markers = _polar_marker_traces(plotly_fig)
    assert len(markers) == 1
    assert np.allclose(markers[0].r, [0.5])


def test_polar_fill_converts():
    """Filled polygons on polar axes convert to filled scatterpolar traces
    with the polygon colors and width, and with the polygon vertices in
    degrees, ending at the first vertex so the outline is closed."""
    theta = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    r = np.arange(1, 9)
    fig, ax = plt.subplots(subplot_kw={"projection": "polar"})
    ax.fill(theta, r, facecolor="teal", edgecolor="crimson", alpha=0.5, linewidth=2)

    plotly_fig = mpl_to_plotly(fig)

    (trace,) = plotly_fig.data
    assert trace.type == "scatterpolar"
    assert trace.subplot == "polar"
    assert trace.fill == "toself"
    assert np.allclose(trace.theta, np.degrees(np.append(theta, theta[0])))
    assert np.allclose(trace.r, np.append(r, r[0]))
    assert trace.fillcolor == "rgba(0, 128, 128, 0.5)"
    assert trace.line.color == "rgba(220, 20, 60, 0.5)"
    assert trace.line.width == 2


@pytest.mark.parametrize(
    "zero_location, direction, thetamin, thetamax, sector",
    [
        ("E", 1, 0, 90, (0, 90)),
        ("E", 1, 45, 180, (45, 180)),
        ("N", 1, 0, 90, (90, 180)),
        ("E", -1, 0, 90, (-90, 0)),
        ("N", -1, 0, 90, (0, 90)),
        ("W", 1, 30, 300, (-150, 120)),
        ("S", -1, -45, 45, (-135, -45)),
    ],
)
def test_polar_theta_limits_set_sector(
    zero_location, direction, thetamin, thetamax, sector
):
    """The theta limits of polar axes set the plotly polar sector, in screen
    degrees counterclockwise from the right after the matplotlib theta zero
    location and direction, measured from the plotly angular axis rotation,
    which plotly keeps in [-180, 180)."""
    fig, ax = plt.subplots(subplot_kw={"projection": "polar"})
    ax.plot(np.radians([thetamin, thetamax]), [1, 2])
    ax.set_theta_zero_location(zero_location)
    ax.set_theta_direction(direction)
    ax.set_thetamin(thetamin)
    ax.set_thetamax(thetamax)

    plotly_fig = mpl_to_plotly(fig)

    assert plotly_fig.layout.polar.sector == pytest.approx(sector)


def test_polar_full_circle_keeps_default_sector():
    """Polar axes spanning the full circle leave the plotly sector unset."""
    fig, ax = plt.subplots(subplot_kw={"projection": "polar"})
    ax.plot([0, 1], [1, 2])

    plotly_fig = mpl_to_plotly(fig)

    assert plotly_fig.layout.polar.sector is None


def test_polar_log_rscale_sets_log_radial_axis():
    """A log radial scale sets a log plotly radial axis with the range in
    log10 units and the matplotlib tick labels as superscript powers."""
    theta = np.linspace(0, 2 * np.pi, 50)
    fig, ax = plt.subplots(subplot_kw={"projection": "polar"})
    ax.plot(theta, 10 ** np.linspace(-1, 3, 50))
    ax.set_rscale("log")

    plotly_fig = mpl_to_plotly(fig)

    radialaxis = plotly_fig.layout.polar.radialaxis
    assert radialaxis.type == "log"
    assert radialaxis.range == pytest.approx(np.log10(ax.get_ylim()))
    exponents = np.round(np.log10(radialaxis.tickvals)).astype(int)
    labels = dict(zip(exponents.tolist(), radialaxis.ticktext))
    assert labels[-1] == "10<sup>−1</sup>"
    assert labels[0] == "10<sup>0</sup>"
    assert labels[2] == "10<sup>2</sup>"


def test_polar_linear_rscale_keeps_linear_radial_axis():
    """A linear radial scale keeps the plotly radial axis type and range in
    data units."""
    fig, ax = plt.subplots(subplot_kw={"projection": "polar"})
    ax.plot([0, 1], [1, 2])

    plotly_fig = mpl_to_plotly(fig)

    radialaxis = plotly_fig.layout.polar.radialaxis
    assert radialaxis.type is None
    assert radialaxis.range == pytest.approx(ax.get_ylim())


@pytest.mark.parametrize(
    "scale, rlim, rorigin, hole",
    [
        ("linear", (0, 8), -3, 3 / 11),
        ("linear", (2, 10), 0, 2 / 10),
        ("log", (1, 100), 0.1, 1 / 3),
    ],
)
def test_polar_rorigin_below_rmin_sets_hole(scale, rlim, rorigin, hole):
    """A radial origin below the radial minimum sets the plotly polar hole to
    the fraction of the radius between the origin and the minimum, in the
    radial scale, and keeps the radial range at the radial limits."""
    fig, ax = plt.subplots(subplot_kw={"projection": "polar"})
    ax.plot([0, 1], [rlim[0] * 2, rlim[1] / 2])
    ax.set_rscale(scale)
    ax.set_rlim(*rlim)
    ax.set_rorigin(rorigin)

    plotly_fig = mpl_to_plotly(fig)

    polar = plotly_fig.layout.polar
    assert polar.hole == pytest.approx(hole)
    expected_range = np.log10(rlim) if scale == "log" else rlim
    assert polar.radialaxis.range == pytest.approx(expected_range)


@pytest.mark.parametrize("rmin", [0, 2])
def test_polar_rorigin_at_rmin_keeps_no_hole(rmin):
    """Polar axes whose radial origin is the radial minimum have no hole."""
    fig, ax = plt.subplots(subplot_kw={"projection": "polar"})
    ax.plot([0, 1], [3, 8])
    ax.set_rmin(rmin)

    plotly_fig = mpl_to_plotly(fig)

    assert plotly_fig.layout.polar.hole is None
