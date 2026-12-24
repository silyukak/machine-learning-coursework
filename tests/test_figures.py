import numpy as np
from silverbox.figures import intervals


def test_common_intervals():
    y = np.sin(np.arange(1000)*.1)
    y[-1] = -10.
    start, middle, peak = [part for _, part in intervals(y)]
    assert start == slice(0, 90)
    assert peak == slice(910, 1000)
    levels = np.sqrt(np.mean(np.lib.stride_tricks.sliding_window_view(y, 90)**2, axis=1))
    assert np.isclose(levels[middle.start], np.median(levels))


def test_science_style_is_scoped():
    import matplotlib.pyplot as plt
    from silverbox.plot_style import science_style, figure
    before = plt.rcParams["xtick.labelsize"]
    with science_style():
        fig, ax = figure("Silverbox", layout="short")
        assert all(s.get_visible() and s.get_linewidth() == 1.5 for s in ax.spines.values())
        assert ax.xaxis.label.get_fontsize() == 18
        assert ax.get_xticklabels()[0].get_fontsize() == 18
        assert fig.get_figwidth() == fig.get_figheight()
        plt.close(fig)
    assert plt.rcParams["xtick.labelsize"] == before
