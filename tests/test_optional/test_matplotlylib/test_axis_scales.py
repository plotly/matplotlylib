from ...utils import compare_dict, strip_dict_params
from matplotlylib import mpl_to_plotly
from ...test_optional.test_matplotlylib.data.axis_scales import EVEN_LINEAR_SCALE

import matplotlib.pyplot as plt


def test_even_linear_scale():
    fig, ax = plt.subplots()
    x = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    y = [10, 3, 100, 6, 45, 4, 80, 45, 3, 59]
    ax.plot(x, y)
    ax.set_xticks(list(range(0, 20, 3)), True)
    ax.set_yticks(list(range(0, 200, 13)), True)
    plotly_fig = mpl_to_plotly(fig)
    for data_no, data_dict in enumerate(plotly_fig["data"]):
        d1, d2 = strip_dict_params(
            data_dict, EVEN_LINEAR_SCALE["data"][data_no], ignore=["uid"]
        )

        equivalent, msg = compare_dict(d1, d2)
        assert equivalent, msg

    equivalent, msg = compare_dict(plotly_fig["layout"], EVEN_LINEAR_SCALE["layout"])
    assert equivalent, msg
