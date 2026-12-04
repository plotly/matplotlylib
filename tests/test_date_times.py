import datetime

import matplotlib.pyplot as plt
import pandas as pd
import pytest
from matplotlib.dates import date2num

from matplotlylib import mpl_to_plotly


def test_normal_mpl_dates():
    date_strings = [
        "2010-01-04 00:00:00",
        "2010-01-04 10:00:00",
        "2010-01-04 23:00:59",
        "2010-01-05 00:00:00",
    ]
    dates = [datetime.datetime.fromisoformat(s) for s in date_strings]

    # Plot matplotlib date numbers on a date axis, as plot_date used to
    fig, ax = plt.subplots()
    ax.xaxis_date()
    ax.plot(date2num(dates), [1, 2, 3, 4], "o")

    plotly_fig = mpl_to_plotly(fig)

    assert plotly_fig.layout.xaxis.type == "date"
    assert len(plotly_fig.data) == 1
    trace = plotly_fig.data[0]
    assert trace.mode == "markers"
    assert list(trace.x) == date_strings
    assert list(trace.y) == [1, 2, 3, 4]


@pytest.mark.xfail(
    strict=True,
    reason="pandas time series plots keep matplotlib's day numbers as x values "
    "on a date axis, so plotly reads them as milliseconds since 1970",
)
def test_pandas_time_series_date_formatter():
    df = pd.DataFrame(
        {"a": [0, 1, 2], "Date": pd.date_range("2001-01-01", periods=3, freq="D")}
    )
    fig = df.plot(x="Date").figure

    plotly_fig = mpl_to_plotly(fig)

    assert plotly_fig.layout.xaxis.type == "date"
    assert list(plotly_fig.data[0].x) == [
        "2001-01-01 00:00:00",
        "2001-01-02 00:00:00",
        "2001-01-03 00:00:00",
    ]
