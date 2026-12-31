"""A/B test simulator. Makes fake users, splits them in two groups, measures the lift."""

import math
from math import erf
from statistics import NormalDist

import numpy as np

rng = np.random.default_rng(7)


def make_users(n=2000):
    # a fractional or text n used to fail deep inside numpy with a
    # confusing TypeError. fail with a clear message instead.
    if not isinstance(n, (int, np.integer)):
        raise ValueError("n must be a whole number")
    # zero or negative users makes no sense: it would silently hand
    # back empty arrays, and estimate() on those returns nan.
    # fail loudly instead.
    if n <= 0:
        raise ValueError("n must be positive")
    # each user has a natural spend level (their "type"), from the pre period
    natural = rng.normal(100, 25, size=n)
    # random split: 0 = control (old page), 1 = treatment (new page)
    group = rng.integers(0, 2, size=n)
    return natural, group


def run_experiment(n=2000, lift=5.0):
    # a text or missing lift used to fail inside math.isfinite with a
    # confusing TypeError. fail with a clear message instead.
    if not isinstance(lift, (int, float, np.integer, np.floating)):
        raise ValueError("lift must be a number")
    # a nan or inf lift would quietly poison post (nan or inf in the
    # treatment group), and the failure would only show up later inside
    # estimate() blaming post. fail clearly at the source instead.
    if not math.isfinite(lift):
        raise ValueError("lift must be finite")
    pre, group = make_users(n)
    post = pre + rng.normal(0, 10, size=n)  # day to day noise
    post[group == 1] += lift               # the change adds this much
    return pre, post, group


def estimate(pre, post, group):
    # a text or missing post used to fail inside numpy's isfinite
    # check (or inside len) with a confusing TypeError. fail with
    # a clear message instead.
    post = np.asarray(post)
    if post.dtype.kind not in "iuf":
        raise ValueError("post must be numbers")
    post = post.astype(float)
    # pre is not used in the maths, so a text or missing pre used to
    # slip through silently as long as the length matched. fail with
    # a clear message instead.
    pre = np.asarray(pre)
    if pre.dtype.kind not in "iuf":
        raise ValueError("pre must be numbers")
    pre = pre.astype(float)
    # pre is not used in the maths below, so a wrong-length pre
    # would slip through silently. fail with a clear message instead.
    if len(pre) != len(post):
        raise ValueError("pre and post must have the same length")
    # mismatched lengths used to fail deep inside numpy with a
    # confusing boolean-index error. fail with a clear message instead.
    if len(post) != len(group):
        raise ValueError("post and group must have the same length")
    # a group value other than 0 or 1 would be silently dropped from
    # both means (a third group is just ignored), so fail loudly.
    if not set(np.unique(group)) <= {0, 1}:
        raise ValueError("group must only contain 0 and 1")
    # an empty group used to divide by zero and quietly return nan:
    # fail clearly instead, so a bad split is caught at once
    if (group == 0).sum() == 0 or (group == 1).sum() == 0:
        raise ValueError("both groups need at least one user")
    # a nan or inf in post would quietly poison the means and return
    # nan for the lift, se and p-value. fail loudly instead.
    if not np.isfinite(post).all():
        raise ValueError("post must not contain nan or inf")
    ctrl = post[group == 0].mean()
    treat = post[group == 1].mean()
    diff = treat - ctrl
    # standard error of the difference, so we see how noisy the number is
    se = np.sqrt(post[group == 0].var() / (group == 0).sum() +
                 post[group == 1].var() / (group == 1).sum())
    # no variation in post at all means the t-test has nothing to
    # work with: differing constant groups would quietly claim p = 0,
    # identical ones would quietly return nan. fail loudly instead.
    if se == 0:
        raise ValueError("post has no variation, t-test cannot run")
    # two-sided p-value from a t-test; normal approximation is fine for
    # thousands of users
    z = abs(diff / se)
    p = 1 - erf(z / np.sqrt(2))
    return diff, se, p


def sample_size(lift, sigma, alpha=0.05, power=0.8):
    # a text or missing lift or sigma used to fail inside the <= check
    # with a confusing TypeError. fail with a clear message instead.
    if not isinstance(lift, (int, float, np.integer, np.floating)):
        raise ValueError("lift must be a number")
    if not isinstance(sigma, (int, float, np.integer, np.floating)):
        raise ValueError("sigma must be a number")
    # a lift of zero (or less) makes no sense here: you can't size an
    # experiment to detect nothing, and a negative lift would quietly
    # give the same answer as a positive one. fail loudly instead.
    if lift <= 0:
        raise ValueError("lift must be positive")
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    # inf or nan would give a nonsense answer (an inf lift says 0 users)
    # or a confusing error from math.ceil. fail clearly instead.
    if not math.isfinite(lift) or not math.isfinite(sigma):
        raise ValueError("lift and sigma must be finite")
    # alpha and power are chances, so both have to sit between 0 and 1:
    # a stricter alpha or a higher power both ask for more users.
    for name, value in (("alpha", alpha), ("power", power)):
        if not isinstance(value, (int, float, np.integer, np.floating)) \
                or isinstance(value, bool) or not 0 < value < 1:
            raise ValueError(f"{name} must be between 0 and 1")
    # how many users per group to spot this lift: standard two-sample
    # formula. the z values come from the normal table, rounded to two
    # decimals like the textbook ones (1.96 and 0.84 at the defaults),
    # so the default answer stays exactly what it was.
    z_alpha = round(NormalDist().inv_cdf(1 - alpha / 2), 2)
    z_power = round(NormalDist().inv_cdf(power), 2)
    n = 2 * sigma ** 2 * (z_alpha + z_power) ** 2 / lift ** 2
    return math.ceil(n)


def minimum_detectable_lift(n_per_group, sigma, alpha=0.05, power=0.8):
    # the other way round from sample_size: with this many users per
    # group, what is the smallest lift we can hope to spot? handy when
    # traffic is fixed and we want to know if the test is worth running.
    if not isinstance(n_per_group, (int, np.integer)) or isinstance(n_per_group, bool):
        raise ValueError("n_per_group must be a whole number")
    if n_per_group <= 0:
        raise ValueError("n_per_group must be positive")
    if not isinstance(sigma, (int, float, np.integer, np.floating)) or isinstance(sigma, bool):
        raise ValueError("sigma must be a number")
    if sigma <= 0 or not math.isfinite(sigma):
        raise ValueError("sigma must be positive and finite")
    for name, value in (("alpha", alpha), ("power", power)):
        if not isinstance(value, (int, float, np.integer, np.floating)) \
                or isinstance(value, bool) or not 0 < value < 1:
            raise ValueError(f"{name} must be between 0 and 1")
    # same z values as sample_size, just rearranged for lift
    z_alpha = round(NormalDist().inv_cdf(1 - alpha / 2), 2)
    z_power = round(NormalDist().inv_cdf(power), 2)
    return math.sqrt(2) * sigma * (z_alpha + z_power) / math.sqrt(n_per_group)


if __name__ == "__main__":
    for i in range(3):
        pre, post, group = run_experiment()
        diff, se, p = estimate(pre, post, group)
        lo, hi = diff - 1.96 * se, diff + 1.96 * se  # 95% confidence interval
        verdict = "significant" if p < 0.05 else "not significant"
        print(f"run {i + 1}: measured lift = {diff:.2f}  (se = {se:.2f}, true lift = 5.0)")
        print(f"         95% CI: [{lo:.2f}, {hi:.2f}]")
        print(f"         p-value = {p:.4f} -> {verdict} at 5%")

    # power check: run a small pilot, measure the noise, see how many users
    # each group needs to detect a few different lifts
    print()
    _, pilot, _ = run_experiment(n=1000, lift=0.0)
    sigma = pilot.std()
    for want in (2.0, 5.0, 10.0):
        need = sample_size(want, sigma)
        print(f"to detect lift {want}: {need} users per group")
