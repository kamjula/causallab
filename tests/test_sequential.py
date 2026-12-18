# small checks for the sequential peeking test.
# run from the repo root: python -m pytest tests/ -q

from src.sequential import budget_bar, peek_significant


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


def test_false_alarm_chance_grows_with_peeks():
    # one peek at 5% is just 5%; five peeks at the plain bar push the
    # false-alarm chance past 22%, which is the whole reason for the
    # stricter split bar. bad counts should fail like budget_bar does.
    from src.sequential import false_alarm_chance
    assert abs(false_alarm_chance(1) - 0.05) < 1e-9
    assert abs(false_alarm_chance(5) - 0.2262) < 0.0001
    assert false_alarm_chance(10) > false_alarm_chance(5)
    for bad in [0, -2, 2.5, "5", None, True]:
        try:
            false_alarm_chance(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"false_alarm_chance({bad!r}) should fail")
