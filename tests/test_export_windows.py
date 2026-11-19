import numpy as np
from scripts.extract_global_embeddings import select_windows


def test_full_history_and_four_year_windows():
    dates = np.datetime64('2015-01-01') + np.arange(72) * np.timedelta64(30, 'D')
    full = list(select_windows(dates, 4, 365, 'full-history'))
    assert len(full) == 1 and full[0][1].size == 72
    windows = list(select_windows(dates, 4, 365, 'annual-four-year'))
    assert len(windows) >= 1
    assert all(len(index) >= 24 for _, index in windows)
    assert all(np.all(np.diff(index) > 0) for _, index in windows)


def test_short_history_is_not_mislabeled_four_year():
    dates = np.datetime64('2019-01-01') + np.arange(15) * np.timedelta64(30, 'D')
    assert not list(select_windows(dates, 4, 365, 'annual-four-year'))
