# Changelog
All notable changes to this project will be documented in this file.
This project adheres to [Semantic Versioning](http://semver.org/).

## Unreleased

### Added
- Add support for converting matplotlib fill polygons (`plt.fill`) and other patches in data coordinates (such as `Circle`, `Ellipse`, `Wedge`, `Rectangle`, and `PathPatch`) to filled scatter traces in `mpl_to_plotly`, with closed outlines that keep the edge color, width, and line style; those without a face color export as outlines, and hidden ones are skipped [[#5](https://github.com/plotly/matplotlylib/pull/5)]
- Add support for converting matplotlib polar plots to plotly polar subplots in `mpl_to_plotly`, including lines, scatter plots, and filled polygons, theta direction, rotation, and limits, log radial scales, radial origins, and background, grid, and frame colors [[#4](https://github.com/plotly/matplotlylib/pull/4)]
- Add support for converting matplotlib 3D line plots (`ax.plot` on `projection="3d"` axes) to scatter3d traces in `mpl_to_plotly`, with a plotly scene per 3D axes carrying the axis limits, labels, log scales, pane colors, box aspect and the camera view from `view_init` [[#9](https://github.com/plotly/matplotlylib/pull/9)]
- Add support for converting matplotlib 3D bar charts (`ax.bar3d`) to mesh3d traces in `mpl_to_plotly`, keeping the per-bar and per-face colors, matplotlib's shading, alpha and edge colors [[#20](https://github.com/plotly/matplotlylib/pull/20)]
- Add support for converting matplotlib 3D triangular surfaces (`ax.plot_trisurf`) to mesh3d traces in `mpl_to_plotly`, keeping the colormapped or shaded face colors, alpha and edge colors [[#22](https://github.com/plotly/matplotlylib/pull/22)]

## [0.2.0] - 2026-12-04

matplotlylib 0.1.0 was the original standalone converter, released in 2014. The converter then moved into plotly.py as `plotly.tools.mpl_to_plotly`, where all later development happened. This release moves it back into its own package, with the same conversion as plotly 7.2.0 apart from the fix below. For the changes between 0.1.0 and 0.2.0, see the [plotly.py changelog](https://github.com/plotly/plotly.py/blob/main/CHANGELOG.md).

### Added
- Add `matplotlylib.mpl_to_plotly`, which replaces `plotly.tools.mpl_to_plotly`

### Changed
- Move the converter out of plotly.py into the separate `matplotlylib` package. The git history of the converter moves with it.
- Require Python 3.10 or later

### Fixed
- Fix pandas time series plots, whose dates landed in January 1970 or raised a `ValueError`. The x values and axis range are now dates. [[#2](https://github.com/plotly/matplotlylib/pull/2)]

## [0.1.0] - 2014-03-26
- Initial release
