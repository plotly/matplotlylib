import datetime

import matplotlib.pyplot as plt
import pandas as pd
import pytest
from matplotlib.dates import date2num

from matplotlylib import mpl_to_plotly
from matplotlylib.mpltools import pandas_period_ordinals_to_datetimes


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
    assert list(plotly_fig.layout.xaxis.range) == [
        "2001-01-01 00:00:00",
        "2001-01-03 00:00:00",
    ]


@pytest.mark.parametrize(
    "freq, expected_x",
    [
        ("h", ["2001-01-01 00:00:00", "2001-01-01 01:00:00", "2001-01-01 02:00:00"]),
        (
            "15min",
            ["2001-01-01 00:00:00", "2001-01-01 00:15:00", "2001-01-01 00:30:00"],
        ),
        ("MS", ["2001-01-01 00:00:00", "2001-02-01 00:00:00", "2001-03-01 00:00:00"]),
        ("YS", ["2001-01-01 00:00:00", "2002-01-01 00:00:00", "2003-01-01 00:00:00"]),
    ],
)
def test_pandas_time_series_frequencies(freq, expected_x):
    # pandas plots these at period ordinals counted in hours, minutes, months
    # or years rather than days
    index = pd.date_range("2001-01-01", periods=3, freq=freq)
    fig = pd.DataFrame({"a": [0, 1, 2]}, index=index).plot().figure

    plotly_fig = mpl_to_plotly(fig)

    assert plotly_fig.layout.xaxis.type == "date"
    assert list(plotly_fig.data[0].x) == expected_x


@pytest.mark.parametrize(
    "ordinal, freq, expected",
    [
        (11323, "D", datetime.datetime(2001, 1, 1)),
        (11323.75, "D", datetime.datetime(2001, 1, 1, 18)),
        # January has 31 days, so half of it is 15.5 days
        (372.5, "M", datetime.datetime(2001, 1, 16, 12)),
    ],
)
def test_pandas_period_ordinals_to_datetimes(ordinal, freq, expected):
    assert pandas_period_ordinals_to_datetimes([ordinal], freq) == [expected]
