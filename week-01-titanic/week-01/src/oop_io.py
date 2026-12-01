"""Task 2 - OOP, exception handling, CSV/JSON file I/O and pathlib.

Classes: Person -> Passenger (inheritance), PassengerRecord (dataclass).
Run it:  python src/oop_io.py
"""
from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "train.csv"
OUT_DIR = ROOT / "data" / "processed"          # git-ignored, recreated on demand


# --- classes + inheritance ------------------------------------------------------
class Person:
    """Base class: anything with a name and an optional age."""

    def __init__(self, name: str, age: float | None = None) -> None:
        self.name = name
        self.age = age

    @property
    def is_child(self) -> bool:
        return self.age is not None and self.age < 13

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r}, age={self.age})"


class Passenger(Person):
    """A Titanic passenger: extends Person with ticket class, sex and outcome."""

    def __init__(self, name: str, age: float | None, pclass: int, sex: str, survived: bool) -> None:
        super().__init__(name, age)
        self.pclass = pclass
        self.sex = sex
        self.survived = survived

    @classmethod
    def from_row(cls, row: dict[str, str]) -> "Passenger":
        age = float(row["Age"]) if row["Age"] else None
        return cls(row["Name"], age, int(row["Pclass"]), row["Sex"], row["Survived"] == "1")

    def __repr__(self) -> str:
        return f"Passenger({self.name!r}, class={self.pclass}, survived={self.survived})"


# --- dataclass -------------------------------------------------------------------
@dataclass(order=True)
class PassengerRecord:
    """Light, serialisable record. Dataclass gives __init__/__repr__/__eq__ for free."""

    passenger_id: int
    name: str
    pclass: int
    sex: str
    survived: bool
    age: float | None = None
    tags: list[str] = field(default_factory=list, compare=False)

    @classmethod
    def from_row(cls, row: dict[str, str]) -> "PassengerRecord":
        return cls(
            passenger_id=int(row["PassengerId"]),
            name=row["Name"],
            pclass=int(row["Pclass"]),
            sex=row["Sex"],
            survived=row["Survived"] == "1",
            age=float(row["Age"]) if row["Age"] else None,
        )


# --- file I/O with exception handling ----------------------------------------------
def read_csv_records(path: Path) -> list[PassengerRecord]:
    """Read a CSV into dataclasses. Demonstrates try / except / else / finally."""
    handle = None
    try:
        handle = path.open(newline="", encoding="utf-8")
        records = [PassengerRecord.from_row(row) for row in csv.DictReader(handle)]
    except FileNotFoundError:
        print(f"[warn] {path} not found - returning empty list")
        return []
    except (KeyError, ValueError) as exc:        # bad column or bad number
        raise ValueError(f"Malformed Titanic CSV ({path.name}): {exc!r}") from exc
    else:
        return records
    finally:
        if handle is not None:                    # always runs, even on error/return
            handle.close()


def write_json(records: Iterable[PassengerRecord], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([asdict(r) for r in records], indent=2), encoding="utf-8")
    return path


def read_json(path: Path) -> list[PassengerRecord]:
    return [PassengerRecord(**d) for d in json.loads(path.read_text(encoding="utf-8"))]


def write_csv(records: Iterable[PassengerRecord], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    recs = list(records)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(asdict(recs[0]).keys()))
        writer.writeheader()
        writer.writerows(asdict(r) for r in recs)
    return path


def _demo() -> None:
    records = read_csv_records(RAW_CSV)
    print(f"Read {len(records)} dataclass records; first: {records[0]}")

    json_path = write_json(records[:5], OUT_DIR / "sample.json")
    assert read_json(json_path)[0] == records[0]          # round-trip equality via dataclass __eq__
    csv_path = write_csv(records[:5], OUT_DIR / "sample.csv")
    print(f"Wrote {json_path.relative_to(ROOT)} and {csv_path.relative_to(ROOT)}")

    with RAW_CSV.open(newline="", encoding="utf-8") as fh:
        p = Passenger.from_row(next(csv.DictReader(fh)))
    print(p, "| child:", p.is_child, "| isinstance Person:", isinstance(p, Person))

    print("Missing file ->", read_csv_records(ROOT / "data" / "raw" / "nope.csv"))


if __name__ == "__main__":
    _demo()
