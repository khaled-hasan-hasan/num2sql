import numpy as np
import pytest

from num2sql import find_numbers, parse


@pytest.mark.parametrize("text, value, unit, percent", [
    ("$9.69 million", 9.69e6, 1e4, False), ("1,234", 1234, 1, False), ("0.5%", 0.5, 0.1, True), ("12 percent", 12, 1, True),
    ("a third", 100 / 3, 5, True), ("half", 50, 5, True), ("twenty-three", 23, 1, False), ("two hundred", 200, 1, False),
    ("three million", 3e6, 1e6, False), ("-4.2", -4.2, 0.1, False), ("€3bn", 3e9, 1e9, False), ("15k", 15000, 1000, False),
    ("٩٫٦٩ مليون", 9.69e6, 1e4, False), ("١٢٪", 12, 1, True), ("ثلاثة", 3, 1, False), ("٢٠ في المئة", 20, 1, True), ("ثلث", 100 / 3, 5, True),
    ("25 ألفًا", 25000, 1000, False), ("25 ألفا", 25000, 1000, False), ("30 مليوناً", 3e7, 1e6, False), ("ثلاثة آلاف", 3000, 1000, False), ("خمسة ملايين", 5e6, 1e6, False),
    ("خمسة عشر ألفًا", 15000, 1000, False), ("خمسة وعشرون", 25, 1, False), ("مئة وخمسون", 150, 1, False), ("اثني عشر", 12, 1, False), ("184،775", 184775, 1, False),
    ("%12", 12, 1, True), ("٪ ١٢٫٥", 12.5, 0.1, True), ("و45 طلبًا", 45, 1, False), ("بـ466,453", 466453, 1, False), ("half a million", 5e5, 1e5, False), ("نصف مليون", 5e5, 1e5, False),
])
def test_reads_numbers_the_way_people_write_them(text, value, unit, percent):
    n = parse(text)
    assert n.value == pytest.approx(value) and n.unit == pytest.approx(unit) and n.percent is percent


def test_rounding_is_honest_or_it_is_not():
    n = parse("$9.69 million")
    assert n.matches(9_686_000) and n.matches(9_694_999) and not n.matches(9_700_000)
    assert not parse("7").matches(7.6)
    assert parse("7").matches(np.array([6.5, 7.2, 7.6])).tolist() == [True, True, False]


@pytest.mark.parametrize("text, near, far", [
    ("nearly half", 46, 58), ("over 300", 312, 280), ("fewer than 50", 47, 53), ("about 7,200", 7230, 7600), ("110,000", 107_300, 121_000)])
def test_words_and_round_numbers_leave_room(text, near, far):
    n = find_numbers(text)[0]
    assert n.roughly(near) and not n.roughly(far) and not n.matches(far)


def test_finds_every_number_and_skips_ordinals():
    got = [n.text for n in find_numbers("On the 3rd day, 12 of 40 shops sold $1.2 million, up 8%.")]
    assert got == ["12", "40", "$1.2 million", "8%"]


def test_the_currency_may_stand_behind_the_number():
    got = [(n.text, bool(n.currency)) for n in find_numbers("$5, 5,000 EGP, 1,500€, 5,000 جنيهًا, 825 $215 45 orders 12% euro 3 LED")]
    assert got == [("$5", True), ("5,000", True), ("1,500", True), ("5,000", True), ("825", False), ("$215", True), ("45", False), ("12%", False), ("3", False)]


def test_no_number():
    with pytest.raises(ValueError):
        parse("nothing here")
