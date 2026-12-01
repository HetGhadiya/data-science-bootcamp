"""Task 1 - Python fundamentals, demonstrated on Titanic passenger data.

Covers: default/keyword args, *args/**kwargs, comprehensions,
lambda with map/filter, type hints and f-strings.

Run it:  python src/basics.py
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Callable, Iterable

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "train.csv"


# --- functions: default + keyword arguments -----------------------------------
def survival_rate(survived: Iterable[int], *, as_percent: bool = False, digits: int = 3) -> float:
    """Return the share of survivors. Keyword-only options keep call sites readable."""
    values = list(survived)
    if not values:
        raise ValueError("survival_rate() needs at least one value")
    rate = sum(values) / len(values)
    return round(rate * 100 if as_percent else rate, digits)


# --- *args ---------------------------------------------------------------------
def mean_of(*numbers: float) -> float:
    """Average of any number of positional arguments."""
    if not numbers:
        raise ValueError("mean_of() needs at least one number")
    return sum(numbers) / len(numbers)


# --- **kwargs ------------------------------------------------------------------
def filter_rows(rows: list[dict[str, Any]], **conditions: Any) -> list[dict[str, Any]]:
    """Keep rows whose fields equal every keyword condition, e.g. Sex='female', Pclass='1'."""
    return [r for r in rows if all(r.get(k) == v for k, v in conditions.items())]


def describe(title: str, *values: float, **options: Any) -> str:
    """Combine *args and **kwargs; format the result with an f-string."""
    unit = options.get("unit", "")
    digits = options.get("digits", 2)
    return f"{title}: n={len(values)}, mean={mean_of(*values):.{digits}f}{unit}"


# --- loading -------------------------------------------------------------------
def load_rows(path: Path = DATA_PATH) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _demo() -> None:
    rows = load_rows()

    # comprehensions ---------------------------------------------------------
    ages = [float(r["Age"]) for r in rows if r["Age"]]                       # list comp + filter
    class_counts = {c: sum(1 for r in rows if r["Pclass"] == c) for c in "123"}  # dict comp
    ports = {r["Embarked"] for r in rows if r["Embarked"]}                     # set comp
    fares_gen = (float(r["Fare"]) for r in rows)                               # generator expr

    # lambda with map / filter / sorted --------------------------------------
    to_float: Callable[[str], float] = lambda s: float(s)  # noqa: E731
    children = list(filter(lambda a: a < 13, map(to_float, [r["Age"] for r in rows if r["Age"]])))
    priciest = sorted(rows, key=lambda r: float(r["Fare"]), reverse=True)[:3]

    # calling the functions --------------------------------------------------
    flags = [int(r["Survived"]) for r in rows]
    print(f"Rows loaded            : {len(rows)}")
    print(f"Overall survival       : {survival_rate(flags)} ({survival_rate(flags, as_percent=True, digits=1)}%)")
    women = filter_rows(rows, Sex="female")
    women_flags = [int(r["Survived"]) for r in women]
    print(f"Women survival         : {survival_rate(women_flags, as_percent=True, digits=1)}%")
    print(f"Class counts           : {class_counts}")
    print(f"Ports                  : {sorted(ports)}")
    print(f"Children (<13) w/ age  : {len(children)}")
    print(f"Max fare (generator)   : {max(fares_gen):.2f}")
    print(f"Top-3 fares            : {[r['Name'].split(',')[0] for r in priciest]}")
    print(describe("Age", *ages, unit=" yrs", digits=1))


if __name__ == "__main__":
    _demo()
