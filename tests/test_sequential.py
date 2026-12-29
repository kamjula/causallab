# small checks for the sequential peeking test.
# run from the repo root: python -m pytest tests/ -q

from src.sequential import budget_bar, peek_significant, sidak_bar


def test_budget_bar_default_split():
    # 5% budget over 5 peeks -> each peek must clear 1%
    assert budget_bar() == 0.01
    assert budget_bar(alpha=0.05, peeks=10) == 0.005


def test_budget_bar_rejects_bad_inputs():
    # zero peeks used to crash with ZeroDivisionError, a negative or
    # fractional count quietly gave a nonsense bar, and a text or
    # missing input failed inside the division with a confusing
    # TypeError; all of them should fail with a clear error
    for alpha, peeks in [(0.05, 0), (0.05, -2), (0.05, 2.5),
                         (0.05, "5"), (0.05, None),
                         (0, 5), (1.5, 5), ("0.05", 5), (None, 5),
                         (float("nan"), 5), (0.05, float("inf"))]:
        try:
            budget_bar(alpha, peeks)
        except ValueError:
            pass
        else:
            raise AssertionError(f"budget_bar({alpha!r}, {peeks!r}) should fail")


def test_peek_significant_normal_cases():
    # a peek clears the bar only when its p-value is under it
    assert peek_significant(0.005, 0.01)
    assert not peek_significant(0.02, 0.01)
    assert not peek_significant(0.01, 0.01)  # equal does not clear it


def test_peek_significant_rejects_bad_inputs():
    # a nan or inf p used to quietly answer False, a text or missing
    # p or bar failed inside the comparison with a confusing TypeError,
    # and a bar of 0 or above 1 gave a nonsense answer; all of them
    # should fail with a clear error
    for p, bar in [("0.005", 0.01), (None, 0.01), (float("nan"), 0.01),
                   (float("inf"), 0.01), (1.5, 0.01), (-0.1, 0.01),
                   (0.005, "0.01"), (0.005, None), (0.005, float("nan")),
                   (0.005, 0), (0.005, 1), (0.005, 1.5)]:
        try:
            peek_significant(p, bar)
        except ValueError:
            pass
        else:
            raise AssertionError(f"peek_significant({p!r}, {bar!r}) should fail")


def test_true_false_is_not_a_number_here():
    # peeks=True used to quietly mean 1 peek (bar = full alpha) and
    # p=True quietly answered False; a true/false is not a peek
    # count, a budget, a p-value or a bar, so all should fail clearly
    for call in [lambda: budget_bar(peeks=True),
                 lambda: budget_bar(alpha=True),
                 lambda: peek_significant(True, 0.01),
                 lambda: peek_significant(0.005, False)]:
        try:
            call()
        except ValueError:
            pass
        else:
            raise AssertionError("true/false input should fail")


def test_sidak_bar_splits_the_budget_exactly():
    # one peek: the bar is the whole budget, nothing to split
    assert abs(sidak_bar(alpha=0.05, peeks=1) - 0.05) < 1e-12
    # 5 peeks: a touch above the even split of 0.01, since the even
    # split is slightly stricter than it needs to be
    bar = sidak_bar(alpha=0.05, peeks=5)
    assert abs(bar - 0.010206) < 1e-6
    assert bar > budget_bar(alpha=0.05, peeks=5)
    # using this bar at every peek, the overall false-alarm chance
    # comes back to the 5% budget
    assert abs(1 - (1 - bar) ** 5 - 0.05) < 1e-12
    # bad inputs fail the same clear way as budget_bar
    for alpha, peeks in [(0.05, 0), (0.05, "5"), (1.5, 5), (None, 5)]:
        try:
            sidak_bar(alpha, peeks)
        except ValueError:
            pass
        else:
            raise AssertionError(f"sidak_bar({alpha!r}, {peeks!r}) should fail")
