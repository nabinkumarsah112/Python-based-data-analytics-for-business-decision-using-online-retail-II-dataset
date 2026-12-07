"""Study-design tests that need no database (Chapter 3, Section 3.5)."""
from datetime import timedelta

from src import config


def test_label_windows_do_not_overlap():
    train_end = config.CUTOFF_TRAIN + timedelta(days=config.LABEL_WINDOW_DAYS)
    assert train_end <= config.CUTOFF_TEST


def test_test_label_window_fits_in_data():
    assert config.CUTOFF_TEST + timedelta(days=config.LABEL_WINDOW_DAYS) <= config.ANALYSIS_END


def test_cutoffs_are_mondays_on_week_boundaries():
    for d in (config.WEEK_ORIGIN, config.CUTOFF_TRAIN, config.CUTOFF_TEST):
        assert d.weekday() == 0
        assert (d - config.WEEK_ORIGIN).days % 7 == 0


def test_week_count_matches_calendar():
    last_sunday = config.WEEK_ORIGIN + timedelta(weeks=config.N_WEEKS) - timedelta(days=1)
    assert last_sunday < config.ANALYSIS_END
    assert config.TRAIN_WEEKS + config.FORECAST_HORIZON < config.N_WEEKS


def test_basket_split_inside_analysis_window():
    assert config.ANALYSIS_START < config.BASKET_SPLIT < config.ANALYSIS_END


def test_hypothesis_thresholds_fixed_as_in_chapter_1():
    assert config.BASKET_MIN_LIFT == 1.2
    assert config.AUC_THRESHOLD == 0.70
    assert config.BASKET_TOP_N == 20
