import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.gridspec import GridSpec
from mpl_toolkits.axes_grid1 import AxesGrid, ImageGrid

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


def test_subfigures_1x2_have_separate_non_overlapping_domains():
    """Subplots in side-by-side SubFigures get distinct, non-overlapping
    domains and margins in root-Figure coordinates, not overlaid on [0, 1]."""
    fig = plt.figure(figsize=(8, 4))
    for i, sf in enumerate(fig.subfigures(1, 2)):
        ax = sf.subplots()
        ax.plot([0, 1], [0, i + 1])

    plotly_fig = mpl_to_plotly(fig)

    assert len(plotly_fig.data) == 2
    assert (plotly_fig.data[0].xaxis, plotly_fig.data[0].yaxis) == ("x", "y")
    assert (plotly_fig.data[1].xaxis, plotly_fig.data[1].yaxis) == ("x2", "y2")

    x1_dom = list(plotly_fig.layout.xaxis.domain)
    x2_dom = list(plotly_fig.layout.xaxis2.domain)
    assert x1_dom[0] == pytest.approx(0.0)
    assert x2_dom[1] == pytest.approx(1.0)
    assert x1_dom[1] < x2_dom[0]
    # Equal-width subfigures give symmetric subplot widths
    assert (x1_dom[1] - x1_dom[0]) == pytest.approx(x2_dom[1] - x2_dom[0])

    assert plotly_fig.layout.xaxis2.overlaying is None
    assert plotly_fig.layout.yaxis2.overlaying is None

    # Outer margins come from root-Figure bounds (x0=0.0625, x1=0.95 on 800px)
    assert plotly_fig.layout.margin.l == int(0.0625 * 800)
    assert plotly_fig.layout.margin.r == int((1 - 0.95) * 800)


def test_subfigures_2x2_grid_domains():
    """A 2x2 grid of SubFigures produces 4 distinct subplots in a 2x2 layout."""
    fig = plt.figure(figsize=(8, 6))
    for i, sf in enumerate(fig.subfigures(2, 2).flat):
        ax = sf.subplots()
        ax.plot([0, 1], [0, i + 1])

    plotly_fig = mpl_to_plotly(fig)

    assert len(plotly_fig.data) == 4
    x_doms = [list(plotly_fig.layout[f"xaxis{n}"].domain) for n in range(1, 5)]
    y_doms = [list(plotly_fig.layout[f"yaxis{n}"].domain) for n in range(1, 5)]

    # Left column < right column; top row > bottom row
    assert x_doms[0][1] < x_doms[1][0]
    assert x_doms[2][1] < x_doms[3][0]
    assert y_doms[0][0] > y_doms[2][1]
    assert y_doms[1][0] > y_doms[3][1]

    for n in range(2, 5):
        assert plotly_fig.layout[f"xaxis{n}"].overlaying is None
        assert plotly_fig.layout[f"yaxis{n}"].overlaying is None


def test_subfigures_unequal_width_and_height_ratios():
    """SubFigures with unequal width_ratios / height_ratios keep proportional
    subplot domain widths / heights."""
    fig = plt.figure(figsize=(9, 4))
    for i, sf in enumerate(fig.subfigures(1, 2, width_ratios=[1, 3])):
        sf.subplots().plot([0, 1], [0, i + 1])

    plotly_fig = mpl_to_plotly(fig)
    x1 = plotly_fig.layout.xaxis.domain
    x2 = plotly_fig.layout.xaxis2.domain
    assert x1[1] < x2[0]
    assert (x2[1] - x2[0]) == pytest.approx(3 * (x1[1] - x1[0]))

    fig_h = plt.figure(figsize=(6, 8))
    for i, sf in enumerate(fig_h.subfigures(2, 1, height_ratios=[1, 2])):
        sf.subplots().plot([0, 1], [0, i + 1])

    plotly_fig_h = mpl_to_plotly(fig_h)
    y1 = plotly_fig_h.layout.yaxis.domain
    y2 = plotly_fig_h.layout.yaxis2.domain
    assert y2[1] < y1[0]
    assert (y2[1] - y2[0]) == pytest.approx(2 * (y1[1] - y1[0]))


def test_nested_subfigures_domains():
    """Nested SubFigures map all subplots into root-Figure coordinates."""
    fig = plt.figure(figsize=(10, 6))
    left_sf, right_sf = fig.subfigures(1, 2)
    left_sf.subplots().plot([0, 1], [0, 1])
    top_right_sf, bottom_right_sf = right_sf.subfigures(2, 1)
    top_right_sf.subplots().plot([0, 1], [0, 2])
    bottom_right_sf.subplots().plot([0, 1], [0, 3])

    plotly_fig = mpl_to_plotly(fig)

    assert len(plotly_fig.data) == 3
    x1, y1 = plotly_fig.layout.xaxis.domain, plotly_fig.layout.yaxis.domain
    x2, y2 = plotly_fig.layout.xaxis2.domain, plotly_fig.layout.yaxis2.domain
    x3, y3 = plotly_fig.layout.xaxis3.domain, plotly_fig.layout.yaxis3.domain

    # Left subplot sits left of both right subplots and spans vertically across
    # them; top-right sits above bottom-right
    assert x1[1] < x2[0]
    assert x1[1] < x3[0]
    assert x2 == pytest.approx(x3)
    assert y3[1] < y2[0]
    assert y1[0] < y2[0]
    assert y1[1] > y3[1]
    assert plotly_fig.layout.xaxis2.overlaying is None
    assert plotly_fig.layout.xaxis3.overlaying is None


def test_subfigure_multiple_subplots_and_add_axes():
    """Multiple subplots and add_axes inside SubFigures do not overlap across
    SubFigures."""
    fig = plt.figure(figsize=(10, 4))
    sf_left, sf_right = fig.subfigures(1, 2)
    axs_left = sf_left.subplots(1, 2)
    axs_left[0].plot([0, 1], [0, 1])
    axs_left[1].plot([0, 1], [0, 2])
    ax_right = sf_right.add_axes([0.1, 0.11, 0.8, 0.77])
    ax_right.plot([0, 1], [0, 3])

    plotly_fig = mpl_to_plotly(fig)

    x1 = plotly_fig.layout.xaxis.domain
    x2 = plotly_fig.layout.xaxis2.domain
    x3 = plotly_fig.layout.xaxis3.domain
    assert x1[1] < x2[0]
    assert x2[1] < x3[0]
    assert plotly_fig.layout.xaxis3.overlaying is None


def test_subfigures_polar_and_mixed_projections():
    """Polar subplots and mixed cartesian+polar subplots in SubFigures keep
    distinct non-overlapping domains."""
    fig = plt.figure(figsize=(8, 4))
    for i, sf in enumerate(fig.subfigures(1, 2)):
        ax = sf.subplots(subplot_kw={"projection": "polar"})
        ax.plot([0, np.pi / 2, np.pi], [1, i + 1, 2])

    plotly_fig = mpl_to_plotly(fig)
    assert len(plotly_fig.data) == 2
    p1_x = plotly_fig.layout.polar.domain.x
    p2_x = plotly_fig.layout.polar2.domain.x
    assert p1_x[1] < p2_x[0]

    fig_mixed = plt.figure(figsize=(8, 4))
    sf_cart, sf_pol = fig_mixed.subfigures(1, 2)
    sf_cart.subplots().plot([0, 1], [0, 1])
    sf_pol.subplots(subplot_kw={"projection": "polar"}).plot([0, np.pi], [1, 2])

    plotly_mixed = mpl_to_plotly(fig_mixed)
    assert plotly_mixed.layout.xaxis.domain[1] < plotly_mixed.layout.polar.domain.x[0]


def test_subfigures_constrained_layout():
    """Constrained-layout SubFigures produce non-overlapping Plotly subplots."""
    fig = plt.figure(figsize=(8, 4), layout="constrained")
    for i, sf in enumerate(fig.subfigures(1, 2)):
        sf.subplots().plot([0, 1], [0, i + 1])

    plotly_fig = mpl_to_plotly(fig)
    assert plotly_fig.layout.xaxis.domain[1] < plotly_fig.layout.xaxis2.domain[0]
    assert plotly_fig.layout.xaxis2.overlaying is None


def test_twinx_inside_subfigure_overlays_only_its_host():
    """A twinx() axes inside one SubFigure overlays its host axes and does not
    collapse with an unrelated subplot in another SubFigure."""
    fig = plt.figure(figsize=(8, 4))
    sf0, sf1 = fig.subfigures(1, 2)
    ax0 = sf0.subplots()
    ax0.plot([0, 1], [0, 1])
    ax0_twin = ax0.twinx()
    ax0_twin.plot([0, 1], [10, 20])
    ax1 = sf1.subplots()
    ax1.plot([0, 1], [0, 2])

    plotly_fig = mpl_to_plotly(fig)

    assert len(plotly_fig.data) == 3
    # ax0_twin overlays ax0 (x/y)
    assert plotly_fig.layout.xaxis2.overlaying == "x"
    assert plotly_fig.layout.yaxis2.overlaying == "y"
    assert plotly_fig.layout.yaxis2.side == "right"
    assert plotly_fig.layout.xaxis2.domain == pytest.approx(
        plotly_fig.layout.xaxis.domain
    )
    # ax1 sits in the right subfigure and does not overlay ax0
    assert plotly_fig.layout.xaxis3.overlaying is None
    assert plotly_fig.layout.yaxis3.overlaying is None
    assert plotly_fig.layout.xaxis.domain[1] < plotly_fig.layout.xaxis3.domain[0]


def test_subfigure_subplot_titles_aligned_with_their_subplots():
    """Subplot titles inside SubFigures land above their respective subplots."""
    fig = plt.figure(figsize=(8, 4))
    for i, sf in enumerate(fig.subfigures(1, 2)):
        ax = sf.subplots()
        ax.plot([0, 1], [0, i + 1])
        ax.set_title(f"Sub {i + 1}")

    plotly_fig = mpl_to_plotly(fig)

    anns = {a.text: a for a in plotly_fig.layout.annotations}
    assert set(anns) == {"Sub 1", "Sub 2"}
    x1 = plotly_fig.layout.xaxis.domain
    x2 = plotly_fig.layout.xaxis2.domain
    assert anns["Sub 1"].x == pytest.approx((x1[0] + x1[1]) / 2, abs=0.02)
    assert anns["Sub 2"].x == pytest.approx((x2[0] + x2[1]) / 2, abs=0.02)


def test_inset_axes_cartesian_and_nested():
    """ax.inset_axes() (including nested insets and titles) exports as distinct
    subplots instead of being dropped."""
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([0, 10], [0, 10])
    ax.set_title("Main")
    axins = ax.inset_axes([0.5, 0.5, 0.45, 0.45])
    axins.plot([0, 1], [1, 0])
    axins.set_title("Inset")
    axins_nested = axins.inset_axes([0.5, 0.5, 0.4, 0.4])
    axins_nested.plot([0, 1], [0, 1])

    plotly_fig = mpl_to_plotly(fig)

    assert len(plotly_fig.data) == 3
    assert plotly_fig.data[0].xaxis == "x"
    assert plotly_fig.data[1].xaxis == "x2"
    assert plotly_fig.data[2].xaxis == "x3"

    assert list(plotly_fig.layout.xaxis.domain) == pytest.approx([0.0, 1.0])
    assert list(plotly_fig.layout.yaxis.domain) == pytest.approx([0.0, 1.0])
    assert list(plotly_fig.layout.xaxis2.domain) == pytest.approx([0.5, 0.95])
    assert list(plotly_fig.layout.yaxis2.domain) == pytest.approx([0.5, 0.95])
    assert list(plotly_fig.layout.xaxis3.domain) == pytest.approx([0.725, 0.905])
    assert list(plotly_fig.layout.yaxis3.domain) == pytest.approx([0.725, 0.905])
    assert plotly_fig.layout.xaxis2.overlaying is None
    assert plotly_fig.layout.xaxis3.overlaying is None

    # Both main and inset titles are preserved as annotations
    ann_texts = {a.text for a in plotly_fig.layout.annotations}
    assert ann_texts == {"Main", "Inset"}


def test_inset_axes_polar_and_in_subfigure():
    """Polar ax.inset_axes() and ax.inset_axes() inside a SubFigure export with
    correct root-Figure domains."""
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([0, 10], [0, 10])
    axins = ax.inset_axes([0.5, 0.5, 0.45, 0.45], projection="polar")
    axins.plot([0, np.pi], [1, 2])

    plotly_fig = mpl_to_plotly(fig)
    assert len(plotly_fig.data) == 2
    assert plotly_fig.data[1].type == "scatterpolar"
    assert plotly_fig.layout.polar.domain.x[0] >= 0.5
    assert plotly_fig.layout.polar.domain.x[1] <= 0.95
    assert plotly_fig.layout.polar.domain.y == pytest.approx([0.5, 0.95])

    fig_sf = plt.figure(figsize=(8, 4))
    sf0, sf1 = fig_sf.subfigures(1, 2)
    ax0 = sf0.subplots()
    ax0.plot([0, 1], [0, 1])
    ins0 = ax0.inset_axes([0.5, 0.5, 0.4, 0.4])
    ins0.plot([0, 1], [1, 0])
    ax1 = sf1.subplots()
    ax1.plot([0, 1], [0, 2])

    plotly_sf = mpl_to_plotly(fig_sf)
    assert len(plotly_sf.data) == 3
    x0 = plotly_sf.layout.xaxis.domain
    x_ins = plotly_sf.layout.xaxis2.domain
    x1 = plotly_sf.layout.xaxis3.domain
    # Inset sits inside the left subfigure, strictly left of the right subfigure
    assert x0[0] < x_ins[0] < x_ins[1] < x0[1] < x1[0]


def test_inset_axes_outside_parent_bounds():
    """An inset axes positioned outside its parent axes (but inside the figure)
    is included in figure bounds so all Plotly domains stay within [0, 1]."""
    fig, ax = plt.subplots(figsize=(8, 4))
    fig.subplots_adjust(right=0.6)
    ax.plot([0, 1], [0, 1])
    axins = ax.inset_axes([1.05, 0.1, 0.4, 0.8])
    axins.plot([0, 1], [1, 0])

    plotly_fig = mpl_to_plotly(fig)

    assert len(plotly_fig.data) == 2
    assert plotly_fig.layout.xaxis.domain[0] == pytest.approx(0.0)
    assert plotly_fig.layout.xaxis2.domain[1] == pytest.approx(1.0)
    assert plotly_fig.layout.xaxis.domain[1] < plotly_fig.layout.xaxis2.domain[0]


def test_secondary_axis_not_exported_as_extra_subplot():
    """SecondaryAxis in ax.child_axes is not exported as an extra subplot."""
    fig, ax = plt.subplots()
    ax.plot([0, 10], [0, 1])
    ax.secondary_xaxis("top", functions=(lambda x: x * 2, lambda x: x / 2))
    ax.secondary_yaxis("right", functions=(lambda y: y * 2, lambda y: y / 2))

    plotly_fig = mpl_to_plotly(fig)
    layout_keys = plotly_fig.layout.to_plotly_json()
    assert [k for k in layout_keys if k.startswith("xaxis")] == ["xaxis"]
    assert [k for k in layout_keys if k.startswith("yaxis")] == ["yaxis"]


@pytest.mark.parametrize("grid_cls", [ImageGrid, AxesGrid])
def test_axes_grid_skips_hidden_cbar_axes(grid_cls):
    """ImageGrid/AxesGrid hidden CbarAxes (visible=False) are not exported as
    phantom overlapping subplots."""
    fig = plt.figure(figsize=(6, 6))
    grid = grid_cls(fig, 111, nrows_ncols=(2, 2), axes_pad=0.1)
    for i, ax in enumerate(grid):
        ax.plot([0, 1], [0, i + 1])

    plotly_fig = mpl_to_plotly(fig)

    layout_keys = plotly_fig.layout.to_plotly_json()
    assert len([k for k in layout_keys if k.startswith("xaxis")]) == 4
    assert len([k for k in layout_keys if k.startswith("yaxis")]) == 4
    assert len(plotly_fig.data) == 4


def test_hidden_axes_and_hidden_subfigure_are_skipped():
    """Axes with set_visible(False) and axes inside hidden SubFigures are
    skipped."""
    fig, axs = plt.subplots(2, 2)
    for i, ax in enumerate(axs.flat):
        ax.plot([0, 1], [0, i + 1])
    axs[1, 1].set_visible(False)

    plotly_fig = mpl_to_plotly(fig)
    layout_keys = plotly_fig.layout.to_plotly_json()
    assert len([k for k in layout_keys if k.startswith("xaxis")]) == 3
    assert len(plotly_fig.data) == 3

    fig_sf = plt.figure(figsize=(8, 4))
    sf0, sf1 = fig_sf.subfigures(1, 2)
    sf0.subplots().plot([0, 1], [0, 1])
    sf1.subplots().plot([0, 1], [0, 2])
    sf1.set_visible(False)

    plotly_sf = mpl_to_plotly(fig_sf)
    sf_keys = plotly_sf.layout.to_plotly_json()
    assert [k for k in sf_keys if k.startswith("xaxis")] == ["xaxis"]
    assert len(plotly_sf.data) == 1
