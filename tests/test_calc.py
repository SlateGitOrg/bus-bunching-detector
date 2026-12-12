import numpy as np
import pytest

from bus_bunching_detector import calc

COLS = {"a": np.array([1.0, 2.0, 3.0]), "b": np.array([4.0, 0.0, 6.0])}


def ev(text, lookup=lambda n: None):
    return calc.evaluate(calc.parse(text), COLS, lookup)


def test_arithmetic_and_precedence():
    assert ev("SUM([a]) + 2 * SUM([b])") == pytest.approx(26.0)
    assert ev("(SUM([a]) + 2) * 2") == pytest.approx(16.0)
    assert ev("SUM([a]) - SUM([b]) / 2") == pytest.approx(1.0)


def test_sum_of_row_expression():
    assert ev("SUM([a] * 2 + [b])") == pytest.approx(22.0)


def test_zero_denominator_is_null_and_propagates():
    assert ev("SUM([a]) / (SUM([b]) - 10)") is None
    assert ev("1 + SUM([a]) / 0") is None


def test_if_then_else_and_missing_else():
    assert ev("IF SUM([a]) > 5 THEN 1 ELSE 2 END") == 1
    assert ev("IF SUM([a]) < 5 THEN 1 ELSE 2 END") == 2
    assert ev("IF SUM([a]) < 5 THEN 1 END") is None
    assert ev("IF SUM([a]) <> 6 THEN 1 ELSE 2 END") == 2
    assert ev("IF SUM([a]) = 6 THEN 1 ELSE 2 END") == 1


def test_calc_reference_resolves_through_lookup():
    table = {"Total": calc.parse("SUM([a])")}
    assert ev("[Total] * 2", table.get) == pytest.approx(12.0)


def test_field_refs():
    assert calc.field_refs(calc.parse("IF SUM([a]) > 0 THEN SUM([b]) / SUM([a]) END")) == {"a", "b"}


@pytest.mark.parametrize("bad", ["AVG([a])", "SUM([a]", "SUM([a]) +", "1 $ 2", "IF 1 THEN 2"])
def test_unsupported_or_malformed(bad):
    with pytest.raises(calc.CalcError):
        calc.parse(bad)


def test_bare_field_outside_aggregate_is_an_error():
    with pytest.raises(calc.CalcError):
        ev("[a] + 1")
