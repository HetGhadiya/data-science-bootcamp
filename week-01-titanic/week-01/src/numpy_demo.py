"""Task 4 - NumPy: creation, indexing/slicing, reshaping, broadcasting, and a
timing comparison of a vectorised operation against a pure-Python loop.

Run it:  python src/numpy_demo.py
"""
from __future__ import annotations

import csv
import timeit
from pathlib import Path

import numpy as np

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "train.csv"


def creation_and_shape() -> None:
    zeros = np.zeros((2, 3))
    ones = np.ones((2, 3), dtype=int)
    steps = np.arange(0, 12, 2)            # 0,2,...,10
    grid = np.linspace(0, 1, 5)            # 5 evenly spaced points, endpoints included
    print("zeros\n", zeros, "\nones\n", ones)
    print("arange:", steps, "| linspace:", grid)

    m = np.arange(12).reshape(3, 4)        # reshape (view, no copy)
    print("reshape(3,4)\n", m)
    print("row 1:", m[1], "| col 2:", m[:, 2], "| block [0:2, 1:3]:\n", m[0:2, 1:3])
    print("boolean mask m>6:", m[m > 6], "| flatten:", m.ravel()[:5], "...")


def broadcasting() -> None:
    """Shapes (3,1) and (1,4) stretch to (3,4); (3,4) minus (4,) subtracts per column."""
    col = np.array([[10], [20], [30]])
    row = np.array([1, 2, 3, 4])
    print("broadcast (3,1)+(4,) ->\n", col + row)
    m = np.arange(12).reshape(3, 4).astype(float)
    print("column-centred matrix ->\n", m - m.mean(axis=0))


def load_fares() -> np.ndarray:
    # csv handles the quoted "Last, First" names that break a naive comma split
    with DATA_PATH.open(newline="", encoding="utf-8") as fh:
        return np.array([float(r["Fare"]) for r in csv.DictReader(fh)])


def timing(n: int = 1_000_000, repeats: int = 5) -> dict[str, float]:
    """Time z-scoring `n` values: Python loop vs NumPy vectorisation."""
    rng = np.random.default_rng(42)
    x = rng.normal(50, 10, n)
    as_list = x.tolist()
    mu, sigma = x.mean(), x.std()

    def python_loop() -> list[float]:
        return [(v - mu) / sigma for v in as_list]

    def vectorised() -> np.ndarray:
        return (x - mu) / sigma

    assert np.allclose(python_loop(), vectorised())     # same answer, different speed
    t_loop = min(timeit.repeat(python_loop, number=1, repeat=repeats))
    t_vec = min(timeit.repeat(vectorised, number=1, repeat=repeats))
    return {"loop_s": t_loop, "numpy_s": t_vec, "speedup": t_loop / t_vec}


def _demo() -> None:
    creation_and_shape()
    print()
    broadcasting()
    fares = load_fares()
    print(f"\nTitanic fares as ndarray: n={fares.size}, mean={fares.mean():.2f}, "
          f"median={np.median(fares):.2f}, std={fares.std(ddof=1):.2f}")
    # Broadcasting with real data: z-score fares in one expression
    z = (fares - fares.mean()) / fares.std(ddof=1)
    print(f"Fares with |z|>3: {(np.abs(z) > 3).sum()}")
    res = timing()
    print(f"\nZ-score of 1,000,000 values  loop: {res['loop_s']*1000:.1f} ms | "
          f"NumPy: {res['numpy_s']*1000:.2f} ms | speed-up: {res['speedup']:.0f}x")


if __name__ == "__main__":
    _demo()
