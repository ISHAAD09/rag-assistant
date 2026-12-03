from rag_assistant.tools.calculator import calculate


def test_basic_arithmetic():
    assert calculate("10/4") == "2.5"


def test_precedence_and_parentheses():
    assert calculate("2+3*4") == "14"
    assert calculate("(2+3)*4") == "20"


def test_functions_and_constants():
    assert calculate("sqrt(16)") == "4.0"
    assert calculate("pi*2").startswith("6.28")


def test_division_by_zero_is_error():
    assert calculate("1/0").startswith("Error")


def test_unsafe_code_is_rejected():
    assert calculate("__import__('os').system('echo hi')").startswith("Error")


def test_huge_power_is_rejected():
    assert calculate("2**10000").startswith("Error")


def test_unknown_name_is_rejected():
    assert calculate("abc + 1").startswith("Error")


def test_too_long_expression_is_rejected():
    assert calculate("1+" * 200 + "1").startswith("Error")