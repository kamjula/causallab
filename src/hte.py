"""Heterogeneous treatment effects with a T-learner.

Segments split the data one way and estimate each slice; a T-learner
goes finer: it estimates the effect per user. Fit one plain linear
model on the control group and one on the treated group (both on the
pre-period covariate), then for every user predict both outcomes and
take the difference. That difference is the user's predicted lift;
the average of it is the average treatment effect."""

import numpy as np
from sklearn.linear_model import LinearRegression


def fit_t_learner(pre, post, group):
    # a list pre used to fail with a confusing AttributeError (no
    # reshape), and a list post failed inside the boolean mask with a
    # confusing TypeError. convert both to arrays first, same as cate.
    pre = np.asarray(pre)
    if pre.dtype.kind not in "iuf":
        raise ValueError("pre must be numbers")
    pre = pre.astype(float)
    if pre.ndim != 1:
        raise ValueError("pre must be one-dimensional")
    if not np.isfinite(pre).all():
        raise ValueError("pre must not contain nan or inf")
    post = np.asarray(post)
    if post.dtype.kind not in "iuf":
        raise ValueError("post must be numbers")
    post = post.astype(float)
    if post.ndim != 1:
        raise ValueError("post must be one-dimensional")
    if not np.isfinite(post).all():
        raise ValueError("post must not contain nan or inf")
    # a group value other than 0 or 1 used to be silently dropped
    # from both fits, quietly changing the result; a text group
    # failed with a confusing message instead. fail clearly.
    group = np.asarray(group)
    if group.dtype.kind not in "iuf":
        raise ValueError("group must be numbers")
    group = group.astype(float)
    if group.ndim != 1:
        raise ValueError("group must be one-dimensional")
    if not np.isfinite(group).all():
        raise ValueError("group must not contain nan or inf")
    if not ((group == 0) | (group == 1)).all():
        raise ValueError("group must only contain 0 and 1")
    # a T-learner fits one model per group, so both groups need users:
    # an all-control or all-treated split used to fail deep inside
    # sklearn with a confusing "0 sample(s)" error. fail clearly instead.
    if (group == 0).sum() == 0 or (group == 1).sum() == 0:
        raise ValueError("need users in both groups to fit a T-learner")
    # one simple model per group, both using the pre-period covariate
    X = pre.reshape(-1, 1)
    control = LinearRegression().fit(X[group == 0], post[group == 0])
    treated = LinearRegression().fit(X[group == 1], post[group == 1])
    return control, treated


def cate(pre, control, treated):
    # a list pre used to fail with a confusing AttributeError (no
    # reshape), a 2-d pre was silently flattened, and a nan or inf
    # pre failed deep inside sklearn with a long message. fail with
    # a clear message instead.
    pre = np.asarray(pre)
    if pre.dtype.kind not in "iuf":
        raise ValueError("pre must be numbers")
    pre = pre.astype(float)
    if pre.ndim != 1:
        raise ValueError("pre must be one-dimensional")
    if not np.isfinite(pre).all():
        raise ValueError("pre must not contain nan or inf")
    # predicted lift per user: treated prediction minus control prediction
    X = pre.reshape(-1, 1)
    return treated.predict(X) - control.predict(X)


def ate(pre, post, group):
    # average treatment effect = average of the per-user predicted lifts
    control, treated = fit_t_learner(pre, post, group)
    return cate(pre, control, treated).mean()


def top_decile_lift(pre, control, treated):
    # average predicted lift for the top 10% of users. worth reporting
    # next to the ate: if the top decile gains a lot and the average
    # barely moves, the change really helps a small group, not everyone.
    # the end-to-end example used to work this out by hand.
    pre_arr = np.asarray(pre)
    if pre_arr.ndim == 1 and len(pre_arr) == 0:
        raise ValueError("pre must not be empty")
    lifts = cate(pre, control, treated)
    return lifts[lifts >= np.quantile(lifts, 0.9)].mean()
