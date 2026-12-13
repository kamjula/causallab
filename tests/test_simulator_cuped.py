# small checks for the simulator and cuped math.
# run from the repo root: python -m pytest tests/ -q

import numpy as np

from src.cuped import adjust, cuped_theta
from src.simulator import (confidence_interval, estimate, make_users,
                           run_experiment, sample_size)


def test_estimate_diff_is_treatment_minus_control():
    # control around 100, treatment around 105 -> lift should be 5
    ctrl = np.array([90.0, 100.0, 110.0])
    treat = np.array([95.0, 105.0, 115.0])
    pre = np.zeros(6)
    post = np.concatenate([ctrl, treat])
    group = np.array([0, 0, 0, 1, 1, 1])
    diff, se, p = estimate(pre, post, group)
    assert diff == 5.0
    assert se > 0
    assert 0 <= p <= 1


def test_estimate_no_lift_gives_p_value_one():
    # identical groups -> no difference at all
    post = np.array([90.0, 100.0, 110.0, 90.0, 100.0, 110.0])
    group = np.array([0, 0, 0, 1, 1, 1])
    diff, _, p = estimate(np.zeros(6), post, group)
    assert diff == 0.0
    assert p == 1.0


def test_sample_size_known_number():
    # 2 * 25^2 * (1.96 + 0.84)^2 / 5^2 = 392 exactly
    assert sample_size(5.0, 25.0) == 392


def test_sample_size_rejects_zero_or_negative_lift():
    # zero used to crash with ZeroDivisionError, negative silently gave
    # the same answer as positive; both should fail with a clear error
    for lift, sigma in [(0, 25.0), (-5.0, 25.0), (5.0, 0)]:
        try:
            sample_size(lift, sigma)
        except ValueError:
            pass
        else:
            raise AssertionError(f"sample_size({lift}, {sigma}) should fail")


def test_sample_size_rejects_non_finite_inputs():
    # an inf lift used to answer 0 users, an inf sigma crashed inside
    # math.ceil, and nan gave a confusing conversion error; all of
    # them should fail with a clear error
    for lift, sigma in [(float("inf"), 25.0), (5.0, float("inf")),
                        (float("nan"), 25.0), (5.0, float("nan"))]:
        try:
            sample_size(lift, sigma)
        except ValueError:
            pass
        else:
            raise AssertionError(f"sample_size({lift}, {sigma}) should fail")


def test_sample_size_rejects_non_numeric_inputs():
    # a text or missing lift or sigma used to fail inside the <= check
    # with a confusing TypeError; it should fail with a clear error
    for lift, sigma in [("5", 25.0), (5.0, "x"), (None, 25.0),
                        (5.0, None)]:
        try:
            sample_size(lift, sigma)
        except ValueError:
            pass
        else:
            raise AssertionError(f"sample_size({lift!r}, {sigma!r}) should fail")


def test_sample_size_smaller_lift_needs_more_users():
    assert sample_size(2.0, 25.0) > sample_size(5.0, 25.0)
    assert sample_size(5.0, 25.0) > sample_size(10.0, 25.0)


def test_make_users_rejects_zero_or_negative_n():
    # zero used to hand back empty arrays, and estimate() on those
    # quietly returned nan; both should fail with a clear error
    for n in (0, -10):
        try:
            make_users(n)
        except ValueError:
            pass
        else:
            raise AssertionError(f"make_users({n}) should fail")


def test_make_users_rejects_non_integer_n():
    # a fractional or text n used to fail deep inside numpy with a
    # confusing TypeError; it should fail with a clear error instead
    for n in (100.5, "2000", None):
        try:
            make_users(n)
        except ValueError:
            pass
        else:
            raise AssertionError(f"make_users({n!r}) should fail")


def test_run_experiment_rejects_non_finite_lift():
    # a nan or inf lift used to poison post silently (nan or inf in the
    # treatment group), and the failure only showed up later inside
    # estimate() blaming post; it should fail clearly at the source
    for lift in (float("nan"), float("inf"), float("-inf")):
        try:
            run_experiment(n=100, lift=lift)
        except ValueError:
            pass
        else:
            raise AssertionError(f"run_experiment(lift={lift}) should fail")


def test_run_experiment_rejects_non_numeric_lift():
    # a text or missing lift used to fail inside math.isfinite with a
    # confusing TypeError; it should fail with a clear error instead
    for lift in ("5", None):
        try:
            run_experiment(n=100, lift=lift)
        except ValueError:
            pass
        else:
            raise AssertionError(f"run_experiment(lift={lift!r}) should fail")


def test_run_experiment_recovers_true_lift():
    # 4000 users, true lift 5: measured lift should be close, not exact
    _, post, group = run_experiment(n=4000, lift=5.0)
    diff, se, p = estimate(np.zeros(4000), post, group)
    assert abs(diff - 5.0) < 3.0
    assert se > 0
    assert p < 0.05
    # split should be roughly even
    assert 1800 < (group == 1).sum() < 2200

def test_estimate_rejects_empty_group():
    # all users in one group used to give nan instead of an error
    post = np.array([90.0, 100.0, 110.0])
    group = np.array([1, 1, 1])
    try:
        estimate(np.zeros(3), post, group)
    except ValueError:
        pass
    else:
        raise AssertionError("estimate with an empty control group should fail")


def test_cuped_theta_on_perfect_line():
    # post is exactly twice pre -> slope is 2
    pre = np.array([0.0, 1.0, 2.0, 3.0])
    post = 2 * pre
    assert abs(cuped_theta(pre, post) - 2.0) < 1e-9


def test_cuped_theta_rejects_flat_pre_period():
    # every user spent the same before -> no slope to estimate,
    # used to return inf/nan silently; should fail with a clear error
    pre = np.full(4, 100.0)
    post = np.array([90.0, 100.0, 110.0, 105.0])
    try:
        cuped_theta(pre, post)
    except ValueError:
        pass
    else:
        raise AssertionError("cuped_theta on flat pre should fail")


def test_cuped_theta_rejects_mismatched_lengths():
    # pre longer than post used to fail inside numpy with a
    # confusing concatenation error; it should fail with a clear error
    try:
        cuped_theta(np.array([100.0, 101.0, 102.0, 103.0]),
                    np.array([110.0, 111.0]))
    except ValueError:
        pass
    else:
        raise AssertionError("cuped_theta on mismatched lengths should fail")


def test_cuped_theta_rejects_fewer_than_two_users():
    # one user (or none) used to return nan with only a warning;
    # a slope cannot be fit from a single point, so fail clearly
    for pre, post in [(np.array([100.0]), np.array([110.0])),
                       (np.array([]), np.array([]))]:
        try:
            cuped_theta(pre, post)
        except ValueError:
            pass
        else:
            raise AssertionError("cuped_theta on <2 users should fail")


def test_cuped_theta_rejects_nan_or_inf():
    # a nan or inf in pre or post used to poison the covariance and
    # quietly return nan for the slope; it should fail with a clear error
    for pre, post in [(np.array([100.0, np.nan, 102.0, 103.0]),
                       np.array([110.0, 111.0, 112.0, 113.0])),
                      (np.array([100.0, 101.0, 102.0, 103.0]),
                       np.array([110.0, 111.0, np.inf, 113.0]))]:
        try:
            cuped_theta(pre, post)
        except ValueError:
            pass
        else:
            raise AssertionError("cuped_theta with nan/inf should fail")


def test_cuped_adjust_removes_predictable_part():
    # post = 2 * pre + 10: after adjusting, nothing varies any more
    pre = np.array([0.0, 1.0, 2.0, 3.0])
    post = 2 * pre + 10.0
    adj = adjust(pre, post)
    assert adj.std() < 1e-9


def test_cuped_adjust_accepts_lists():
    # cuped_theta takes lists fine, but adjust used to fail on them
    # with a confusing AttributeError (list has no .mean); it should
    # give the same answer as with arrays
    pre = [0.0, 1.0, 2.0, 3.0]
    post = [10.0, 12.0, 14.0, 16.0]
    adj = adjust(pre, post)
    assert adj.std() < 1e-9


def test_cuped_shrinks_variance_on_correlated_data():
    # pre predicts post well, so the adjusted numbers vary less
    rng = np.random.default_rng(0)
    pre = rng.normal(100, 25, size=2000)
    post = pre + rng.normal(0, 10, size=2000)
    adj = adjust(pre, post)
    assert adj.var() < post.var()
    assert adj.var() < 0.5 * post.var()


def test_estimate_rejects_mismatched_lengths():
    # post shorter than group used to fail inside numpy with a
    # confusing boolean-index error; it should fail with a clear error
    try:
        estimate(np.zeros(6), np.array([100.0, 101.0, 102.0]),
                 np.array([0, 0, 0, 1, 1, 1]))
    except ValueError:
        pass
    else:
        raise AssertionError("estimate on mismatched lengths should fail")


def test_estimate_rejects_zero_variation_post():
    # every post value the same: differing constant groups used to
    # claim p = 0 with se = 0, identical ones returned nan silently;
    # a t-test needs variation, so both should fail with a clear error
    group = np.array([0, 0, 0, 1, 1, 1])
    for post in [np.array([100.0, 100.0, 100.0, 105.0, 105.0, 105.0]),
                 np.full(6, 100.0)]:
        try:
            estimate(np.zeros(6), post, group)
        except ValueError:
            pass
        else:
            raise AssertionError("estimate on constant post should fail")


def test_estimate_rejects_other_group_values():
    # a third group value used to be silently dropped from both means
    # (those users just vanished from the lift); it should fail clearly
    post = np.array([90.0, 100.0, 110.0, 95.0, 105.0, 115.0])
    group = np.array([0, 0, 2, 1, 1, 1])
    try:
        estimate(np.zeros(6), post, group)
    except ValueError:
        pass
    else:
        raise AssertionError("estimate with group value 2 should fail")


def test_estimate_rejects_mismatched_pre_length():
    # pre is not used in the maths, so a wrong-length pre used to
    # slip through silently (the lift came back as if nothing was
    # wrong); a caller passing mismatched arrays should fail clearly
    try:
        estimate(np.zeros(5), np.array([90.0, 100.0, 110.0, 95.0, 105.0, 115.0]),
                 np.array([0, 0, 0, 1, 1, 1]))
    except ValueError:
        pass
    else:
        raise AssertionError("estimate with mismatched pre should fail")


def test_estimate_rejects_nan_or_inf_post():
    # a nan or inf in post used to poison the means and quietly return
    # nan for the lift, se and p-value; it should fail with a clear error
    group = np.array([0, 0, 0, 1, 1, 1])
    for post in [np.array([90.0, 100.0, np.nan, 95.0, 105.0, 115.0]),
                 np.array([90.0, 100.0, np.inf, 95.0, 105.0, 115.0])]:
        try:
            estimate(np.zeros(6), post, group)
        except ValueError:
            pass
        else:
            raise AssertionError("estimate with nan/inf post should fail")


def test_cuped_theta_rejects_non_numeric_inputs():
    # text or a missing value in pre or post used to fail inside
    # numpy's isfinite check with a confusing TypeError; it should
    # fail with a clear error instead
    for pre, post in [(np.array(["100", "101", "102", "103"]),
                       np.array([110.0, 111.0, 112.0, 113.0])),
                      (np.array([100.0, 101.0, 102.0, 103.0]),
                       np.array(["a", "b", "c", "d"])),
                      (None, np.array([110.0, 111.0, 112.0, 113.0]))]:
        try:
            cuped_theta(pre, post)
        except ValueError:
            pass
        else:
            raise AssertionError("cuped_theta with non-numeric input should fail")


def test_estimate_rejects_non_numeric_post():
    # a text or missing post used to fail inside numpy's isfinite
    # check (or inside len) with a confusing TypeError; it should
    # fail with a clear error instead
    group = np.array([0, 0, 0, 1, 1, 1])
    for post in [np.array(["90", "100", "110", "95", "105", "115"]),
                 None]:
        try:
            estimate(np.zeros(6), post, group)
        except ValueError:
            pass
        else:
            raise AssertionError("estimate with non-numeric post should fail")


def test_estimate_rejects_non_numeric_pre():
    # pre is not used in the maths, so a text or missing pre used to
    # slip through silently as long as the length matched; it should
    # fail with a clear error instead
    post = np.array([90.0, 100.0, 110.0, 95.0, 105.0, 115.0])
    group = np.array([0, 0, 0, 1, 1, 1])
    for pre in [np.array(["90", "100", "110", "95", "105", "115"]),
                None]:
        try:
            estimate(pre, post, group)
        except ValueError:
            pass
        else:
            raise AssertionError("estimate with non-numeric pre should fail")


def test_sample_size_alpha_and_power():
    # defaults stay the textbook numbers: 392 for lift 5, sigma 25.
    # a stricter alpha (0.01) or more power (0.9) needs more users,
    # a looser alpha (0.1) needs fewer.
    assert sample_size(5.0, 25.0) == 392
    assert sample_size(5.0, 25.0, alpha=0.01) == 585
    assert sample_size(5.0, 25.0, power=0.9) == 525
    assert sample_size(5.0, 25.0, alpha=0.1) == 308
    for bad in ({"alpha": 0}, {"alpha": 1}, {"power": 0},
                {"power": 1.5}, {"alpha": "0.05"}):
        try:
            sample_size(5.0, 25.0, **bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"sample_size({bad}) should fail")


def test_confidence_interval_known_numbers():
    # lift 5, se 1: the 95% interval is 5 +/- 1.96, and asking for
    # 99% (alpha 0.01) widens it to 5 +/- 2.58
    lo, hi = confidence_interval(5.0, 1.0)
    assert abs(lo - 3.04) < 1e-9
    assert abs(hi - 6.96) < 1e-9
    lo, hi = confidence_interval(5.0, 1.0, alpha=0.01)
    assert abs(lo - 2.42) < 1e-9
    assert abs(hi - 7.58) < 1e-9
    for diff, se, alpha in [(5.0, 0, 0.05), (5.0, -1.0, 0.05),
                            (5.0, 1.0, 0), (5.0, 1.0, 1),
                            ("5", 1.0, 0.05), (5.0, None, 0.05)]:
        try:
            confidence_interval(diff, se, alpha=alpha)
        except ValueError:
            pass
        else:
            raise AssertionError(
                f"confidence_interval({diff!r}, {se!r}, {alpha}) should fail")
