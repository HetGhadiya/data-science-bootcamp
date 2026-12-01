"""Unit tests for clean_titanic() and iqr_bounds()."""
from pathlib import Path

import pandas as pd
import pytest

from clean import clean_titanic, iqr_bounds

RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "train.csv"


@pytest.fixture(scope="module")
def raw() -> pd.DataFrame:
    return pd.read_csv(RAW)


@pytest.fixture(scope="module")
def cleaned(raw) -> pd.DataFrame:
    return clean_titanic(raw)


def test_no_missing_values_remain(cleaned):
    assert cleaned.isna().sum().sum() == 0


def test_row_count_preserved(raw, cleaned):
    assert len(cleaned) == len(raw) == 891


def test_input_is_not_mutated(raw):
    before = raw.copy()
    clean_titanic(raw)
    pd.testing.assert_frame_equal(raw, before)


def test_cabin_replaced_by_deck_and_flag(raw, cleaned):
    assert "Cabin" not in cleaned.columns
    assert cleaned["HasCabin"].sum() == raw["Cabin"].notna().sum()
    assert (cleaned.loc[~cleaned["HasCabin"], "Deck"] == "U").all()


def test_age_imputed_from_group_median():
    df = pd.DataFrame({
        "PassengerId": [1, 2, 3, 4], "Survived": [0, 1, 1, 0], "Pclass": [1, 1, 1, 3],
        "Name": ["A, Mr. X", "B, Mrs. Y", "C, Mr. Z", "D, Mr. W"], "Sex": ["male"] * 3 + ["male"],
        "Age": [40.0, 60.0, None, 20.0], "SibSp": 0, "Parch": 0, "Ticket": "t",
        "Fare": [10.0, 20.0, 30.0, 5.0], "Cabin": [None] * 4, "Embarked": ["S", "S", None, "C"],
    })
    out = clean_titanic(df)
    assert out.loc[2, "Age"] == 50.0           # median of 1st-class males (40, 60)
    assert bool(out.loc[2, "AgeWasMissing"])
    assert out.loc[2, "Embarked"] == "S"       # mode


def test_dtypes(cleaned):
    assert cleaned["Pclass"].dtype.ordered
    for col in ("Sex", "Embarked", "Deck", "Title"):
        assert isinstance(cleaned[col].dtype, pd.CategoricalDtype)
    assert pd.api.types.is_float_dtype(cleaned["Age"])
    assert set(cleaned["Survived"].unique()) == {0, 1}


def test_titles_collapsed(cleaned):
    assert set(cleaned["Title"].astype(str).unique()) <= {"Mr", "Mrs", "Miss", "Master", "Rare"}


def test_outliers_flagged_not_dropped(cleaned):
    assert cleaned["Fare_outlier"].sum() > 0
    lo, hi = iqr_bounds(cleaned["Fare"])
    assert (cleaned.loc[cleaned["Fare_outlier"], "Fare"] > hi).all()


def test_missing_columns_raise():
    with pytest.raises(ValueError, match="Missing required columns"):
        clean_titanic(pd.DataFrame({"Age": [1, 2]}))


def test_iqr_bounds_known_values():
    # Q1=2.75, Q3=6.25 (linear interpolation) -> IQR=3.5 -> fences 2.75-5.25, 6.25+5.25
    lo, hi = iqr_bounds(pd.Series([1, 2, 3, 4, 5, 6, 7, 8]))
    assert (lo, hi) == pytest.approx((-2.5, 11.5))
