# matplotlylib

Convert matplotlib figures to Plotly figures.

<div align="center">
  <a href="https://dash.plotly.com/project-maintenance">
    <img src="https://dash.plotly.com/assets/images/maintained-by-community.png" width="400px" alt="Maintained by the Plotly Community">
  </a>
</div>

## Quickstart

```
pip install matplotlylib
```

```python
import matplotlib.pyplot as plt
from matplotlylib import mpl_to_plotly

fig, ax = plt.subplots()
ax.plot([0, 1], [0, 1])

plotly_fig = mpl_to_plotly(fig)
plotly_fig.show()
```

## Development

```
pip install -e ".[dev]"
python -m pytest
```

To publish a release, follow the steps in [RELEASE.md](RELEASE.md).

The renderer is built on the vendored [mplexporter](https://github.com/mpld3/mplexporter)
framework (BSD-3-Clause), originally part of the mpld3 project.
See `matplotlylib/mplexporter/LICENSE` for its license.
