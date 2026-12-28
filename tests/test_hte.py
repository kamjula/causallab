# small checks for the T-learner.
# run from the repo root: python -m pytest tests/ -q

import numpy as np

from src.hte import ate, cate, fit_t_learner, top_decile_lift


def test_fit_t_learner_needs_both_groups():
    # an all-control or all-treated split used to fail deep inside
    # sklearn with a confusing "0 sample(s)" error; it should fail
    # with a clear message instead
    pre = np.array([10.0, 20.0, 30.0, 40.0])
    post = np.array([10.0, 20.0, 35.0, 45.0])
    for group in [np.array([0, 0, 0, 0]), np.array([1, 1, 1, 1])]:
        try:
            fit_t_learner(pre, post, group)
        except ValueError as exc:
            assert "both groups" in str(exc)
        else:
            raise AssertionError("fit_t_learner should fail with one group only")
    # a normal split still works: treated users gain 5 on average
    control, treated = fit_t_learner(
        pre, post, np.array([0, 0, 1, 1]))
    assert abs(ate(pre, post, np.array([0, 0, 1, 1])) - 5.0) < 1e-9


def test_cate_needs_clean_pre():    # a list pre used to fail with a confusing AttributeError, a 2-d
    # pre was silently flattened, and a nan or inf pre failed deep
    # inside sklearn with a long message; all should fail with a
    # clear message instead
    pre = np.array([10.0, 20.0, 30.0, 40.0])
    post = np.array([10.0, 20.0, 35.0, 45.0])
    group = np.array([0, 0, 1, 1])
    control, treated = fit_t_learner(pre, post, group)
    # a normal pre still works: every user gains 5
    assert (cate(pre, control, treated) == 5.0).all()
    for bad in [["a", "b", "c", "d"],
                np.array([[10.0, 20.0], [30.0, 40.0]]),
                np.array([10.0, np.nan, 30.0, 40.0]),
                np.array([10.0, np.inf, 30.0, 40.0]),
                None]:
        try:
            cate(bad, control, treated)
        except ValueError as exc:
            assert "pre" in str(exc)
        else:
            raise AssertionError("cate should fail on a bad pre")


def test_fit_t_learner_group_values():
    # a group value other than 0 or 1 used to be silently dropped
    # from both model fits, quietly changing the result; a text or
    # missing group failed with a confusing message instead. all
    # should fail with a clear message now
    pre = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0])
    post = np.array([12.0, 22.0, 35.0, 44.0, 55.0, 66.0, 77.0, 200.0])
    for bad in [np.array([0, 0, 0, 0, 1, 1, 1, 2]),
                np.array([0, 0, 0, 0, 1, 1, 1, np.nan]),
                np.array(["a", "b", "c", "d", "e", "f", "g", "h"]),
                np.array([[0, 0], [0, 0], [1, 1], [1, 1]]),
                None]:
        try:
            fit_t_learner(pre, post, bad)
        except ValueError as exc:
            assert "group" in str(exc)
        else:
            raise AssertionError("fit_t_learner should fail on a bad group")
    # a normal split still works: the outlier user counted as treated
    assert abs(ate(pre, post, np.array([0, 0, 0, 0, 1, 1, 1, 1])) - (-39.75)) < 1e-9


def test_fit_t_learner_accepts_lists():
    # a list pre used to fail with a confusing AttributeError, and a
    # list post failed inside the boolean mask with a confusing
    # TypeError; both should just work now, like cate accepts lists
    pre = [10.0, 20.0, 30.0, 40.0]
    post = [10.0, 20.0, 35.0, 45.0]
    group = [0, 0, 1, 1]
    control, treated = fit_t_learner(pre, post, group)
    # same numbers as the array version: treated users gain 5 on average
    assert abs(ate(pre, post, group) - 5.0) < 1e-9
    # a text pre or post, a 2-d one, or a nan in either should still
    # fail with a clear message instead of a confusing one
    for bad_pre, bad_post in [
        (["a", "b", "c", "d"], post),
        (pre, ["a", "b", "c", "d"]),
        (np.array([[10.0, 20.0], [30.0, 40.0]]), post),
        (pre, np.array([[10.0, 20.0], [35.0, 45.0]])),
        (np.array([10.0, np.nan, 30.0, 40.0]), post),
        (pre, np.array([10.0, 20.0, np.nan, 45.0])),
        (None, post),
        (pre, None),
    ]:
        try:
            fit_t_learner(bad_pre, bad_post, group)
        except ValueError as exc:
            assert "pre" in str(exc) or "post" in str(exc)
        else:
            raise AssertionError("fit_t_learner should fail on bad pre or post")


def test_top_decile_lift_picks_the_biggest_gainers():
    # lift grows with pre here, so the average hides how much the
    # heaviest users gain; the top decile should say that plainly
    pre = np.arange(10.0, 110.0, 10.0)
    group = np.array([0, 1] * 5)
    post = np.where(group == 1, pre * 1.1, pre)
    control, treated = fit_t_learner(pre, post, group)
    # per-user lifts are 1, 2, ..., 10: average 5.5, top decile 10
    assert abs(ate(pre, post, group) - 5.5) < 1e-9
    assert abs(top_decile_lift(pre, control, treated) - 10.0) < 1e-9
    # no users, or a bad pre, should fail clearly instead of nan
    for bad in [[], ["a", "b"], None]:
        try:
            top_decile_lift(bad, control, treated)
        except ValueError as exc:
            assert "pre" in str(exc)
        else:
            raise AssertionError("top_decile_lift should fail on a bad pre")
