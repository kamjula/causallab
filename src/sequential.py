"""Peek at an experiment early without cheating.

A normal p-value breaks if you check it every day: the more you peek,
the more likely you are to see a lucky-looking "significant" result
even when there is no real lift. The fix here is simple: decide how
many times you plan to peek, then split your 5% false-positive budget
across all the peeks. Each peek has to clear a stricter bar.

Not the fanciest sequential test out there, just the simplest one
that keeps you honest."""

import math


def budget_bar(alpha=0.05, peeks=5):
    # a text or missing alpha or peeks used to fail inside the
    # division with a confusing TypeError. fail with a clear message instead.
    # a true/false is not a budget or a peek count either: peeks=True
    # used to quietly mean 1 peek and hand back the full alpha.
    if not isinstance(alpha, (int, float)) or isinstance(alpha, bool):
        raise ValueError("alpha must be a number")
    if not isinstance(peeks, (int, float)) or isinstance(peeks, bool):
        raise ValueError("peeks must be a number")
    # inf or nan would give a nonsense bar. fail clearly instead.
    if not math.isfinite(alpha) or not math.isfinite(peeks):
        raise ValueError("alpha and peeks must be finite")
    # alpha is a false-positive budget, so it has to sit between 0 and 1:
    # 0 means never significant, above 1 the budget is meaningless.
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    # peeks is a count of planned checks: zero used to crash with
    # ZeroDivisionError, and a negative or fractional count quietly
    # gave a nonsense bar. fail clearly instead.
    if peeks < 1 or int(peeks) != peeks:
        raise ValueError("peeks must be a whole number of 1 or more")
    # slice the error budget evenly across the planned peeks
    return alpha / peeks


def peek_significant(p, bar):
    # a text or missing p or bar used to fail inside the comparison
    # with a confusing TypeError. fail with a clear message instead.
    # a true/false is not a p-value or a bar either: p=True used to
    # quietly answer False, as if the peek had really been checked.
    if not isinstance(p, (int, float)) or isinstance(p, bool):
        raise ValueError("p must be a number")
    if not isinstance(bar, (int, float)) or isinstance(bar, bool):
        raise ValueError("bar must be a number")
    # nan or inf would quietly answer False (nothing is ever below
    # nan, and an inf p never clears a bar). fail clearly instead.
    if not math.isfinite(p) or not math.isfinite(bar):
        raise ValueError("p and bar must be finite")
    # a p-value only makes sense between 0 and 1, and the bar is a
    # slice of the same 0-1 budget: a bar of 0 would never flag
    # anything, a bar above 1 would flag everything. fail clearly instead.
    if not 0 <= p <= 1:
        raise ValueError("p must be between 0 and 1")
    if not 0 < bar < 1:
        raise ValueError("bar must be between 0 and 1")
    # True only if this peek's p-value clears the stricter bar
    return p < bar


def first_significant_peek(pvalues, alpha=0.05):
    # which peek first clears the stricter bar, counting from 1,
    # or None if no peek clears it. the budget is split across
    # however many peeks were taken, so the bar depends on that count.
    try:
        pvalues = list(pvalues)
    except TypeError:
        raise ValueError("pvalues must be a list of p-values")
    if len(pvalues) == 0:
        raise ValueError("need at least one peek")
    bar = budget_bar(alpha, len(pvalues))
    for i, p in enumerate(pvalues, start=1):
        if peek_significant(p, bar):
            return i
    return None
