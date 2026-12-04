# Changelog
All notable changes to this project will be documented in this file.
This project adheres to [Semantic Versioning](http://semver.org/).

For the changes before the move out of plotly.py, see the [plotly.py changelog](https://github.com/plotly/plotly.py/blob/main/CHANGELOG.md).

## Unreleased

### Added
- Add `matplotlylib.mpl_to_plotly`, which replaces `plotly.tools.mpl_to_plotly`
- Add support for converting matplotlib 3D line plots (`ax.plot` on `projection="3d"` axes) to scatter3d traces in `mpl_to_plotly`, with a plotly scene per 3D axes carrying the axis limits, labels, log scales, pane colors, box aspect and the camera view from `view_init`

### Changed
- Move the converter out of plotly.py into the separate `matplotlylib` package. The git history of the converter moves with it.
- Remove Python 3.8 and Python 3.9 support. matplotlylib requires Python 3.10 or later.
