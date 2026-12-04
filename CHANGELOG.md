# Changelog
All notable changes to this project will be documented in this file.
This project adheres to [Semantic Versioning](http://semver.org/).

For the changes before the move out of plotly.py, see the [plotly.py changelog](https://github.com/plotly/plotly.py/blob/main/CHANGELOG.md).

## Unreleased

### Added
- Add `matplotlylib.mpl_to_plotly`, which replaces `plotly.tools.mpl_to_plotly`

### Changed
- Move the converter out of plotly.py into the separate `matplotlylib` package. The git history of the converter moves with it.
- Remove Python 3.8 and Python 3.9 support. matplotlylib requires Python 3.10 or later.

### Fixed
- Fix `mpl_to_plotly` drawing matplotlib filled contour plots (`plt.contourf`) with spurious wedges joining the disjoint regions of each band by separating the subpaths of filled path collections with `None`, including on date x-axes
