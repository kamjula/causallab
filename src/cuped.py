"""CUPED: use pre-period numbers to shrink the noise in an A/B test.

The idea is simple: users who spent a lot before the experiment usually
spend a lot during it too. If we pull that predictable part out first,
the leftover noise is smaller and the same lift is easier to see."""

import numpy as np


def cuped_theta(pre, post):
    # text or a missing value in pre or post used to fail inside
    # numpy's isfinite check with a confusing TypeError. fail with
    # a clear message instead.
    pre = np.asarray(pre)
    post = np.asarray(post)
    if pre.dtype.kind not in "iuf" or post.dtype.kind not in "iuf":
        raise ValueError("pre and post must be numbers")
    pre = pre.astype(float)
    post = post.astype(float)
    # mismatched lengths used to fail deep inside numpy with a
    # confusing concatenation error. fail with a clear message instead.
    if len(pre) != len(post):
        raise ValueError("pre and post must have the same length")
    # a slope needs at least two users: with one user (or none) the
    # variance math quietly gives nan, so fail loudly instead.
    if len(pre) < 2:
        raise ValueError("cuped needs at least two users to fit a slope")
    # a nan or inf in pre or post would quietly poison the covariance
    # and return nan for the slope. fail loudly instead.
    if not np.isfinite(pre).all() or not np.isfinite(post).all():
        raise ValueError("pre and post must not contain nan or inf")
    # how strongly the pre-period predicts the post-period:
    # the slope of post on pre. cov and var must use the same ddof,
    # otherwise the slope is off by n / (n - 1) on small samples.
    var = np.var(pre, ddof=1)
    # a flat pre-period (every user spent the same before) has no
    # signal to adjust with: dividing by zero would quietly give
    # inf/nan, so fail loudly instead.
    if var == 0:
        raise ValueError("pre-period has no variance, cuped cannot adjust")
    return np.cov(pre, post)[0, 1] / var


def adjust(pre, post):
    # subtract the predictable part of post, so only the experiment
    # effect and real noise remain
    theta = cuped_theta(pre, post)
    # cuped_theta takes lists fine, but the maths below needs arrays:
    # a plain list used to fail with a confusing AttributeError (no
    # .mean on a list). convert here, after cuped_theta has already
    # checked the inputs are numbers.
    pre = np.asarray(pre, dtype=float)
    post = np.asarray(post, dtype=float)
    return post - theta * (pre - pre.mean())


def pre_post_correlation(pre, post):
    # how well the pre-period predicts the post-period, from -1 to 1.
    # worth checking before bothering with cuped: near 0 means the
    # adjustment removes almost no noise, near 1 means it removes
    # most of it (the variance cut is roughly this number squared).
    theta = cuped_theta(pre, post)  # also checks the inputs
    pre = np.asarray(pre, dtype=float)
    post = np.asarray(post, dtype=float)
    if pre.ndim != 1 or post.ndim != 1:
        raise ValueError("pre and post must be one-dimensional")
    # a flat post has nothing to predict: the division below would
    # quietly give nan, so fail loudly instead.
    if np.var(post, ddof=1) == 0:
        raise ValueError("post has no variance, correlation is undefined")
    return theta * np.std(pre, ddof=1) / np.std(post, ddof=1)
