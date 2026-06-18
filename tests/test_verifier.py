"""Tests for the expression verifier"""

from __future__ import annotations
from fractions import Fraction
from make24 import verifier

def test_valid_expression():
    #(8-2)*(7-3)=6*4=24.
    result = verifier.verify("(8-2)*(7-3)", [3, 7, 8, 2], 24)
    assert result.valid
    assert result.value == 24
    assert result.error is None


def test_exact_division():
    #8/(3-8/3)=24 exactly, using Fraction arithmetic.
    result = verifier.verify("8/ (3-8/3)", [8, 3, 8, 3], 24)
    assert result.valid
    assert result.value == 24


def test_wrong_result_rejected():
    result = verifier.verify("3+7+8+2", [3, 7, 8, 2], 24)
    assert not result.valid
    assert result.value == Fraction(20)
    assert result.error


def test_wrong_numbers_rejected():
    #Uses wrong numbers
    result = verifier.verify("3+7+8+9", [3, 7, 8, 2], 24)
    assert not result.valid
    assert result.error


def test_reused_number_rejected():
    #Reuses numbers
    result = verifier.verify("8*3*8/8", [3, 7, 8, 2], 24)
    assert not result.valid


def test_division_by_zero_rejected():
    result = verifier.verify("8/(3-3)", [8, 3, 3], 24)
    assert not result.valid
    assert "zero" in result.error.lower()


def test_unsafe_call_rejected():
    #Avoids unsafe function calls
    result = verifier.verify("__import__('os').system('echo hi')", [1, 2, 3, 4], 24)
    assert not result.valid
    assert result.value is None


def test_name_reference_rejected():
    result = verifier.verify("x + 1", [1, 2], 24)
    assert not result.valid


def test_non_integer_literal_rejected():
    result = verifier.verify("2.5 * 8", [2, 8], 20)
    assert not result.valid


def test_syntax_error_rejected():
    result = verifier.verify("3 + + ", [3], 3)
    assert not result.valid
    assert result.error
