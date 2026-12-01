"""Reusable cleaning helpers for the Kaggle Titanic training set."""
from __future__ import annotations

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = {
    "PassengerId", "Survived", "Pclass", "Name", "Sex", "Age",
    "SibSp", "Parch", "Ticket", "Fare", "Cabin", "Embarked",
}
RARE_TITLE_MAP = {
    "Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs",
    "Lady": "Rare", "Countess": "Rare", "Capt": "Rare", "Col": "Rare", "Don": "Rare",
    "Dr": "Rare", "Major": "Rare", "Rev": "Rare", "Sir": "Rare", "Jonkheer": "Rare", "Dona": "Rare",
}


def iqr_bounds(s: pd.Series, k: float = 1.5) -> tuple[float, float]:
    """Return Tukey fences (Q1 - k*IQR, Q3 + k*IQR) for a numeric series."""
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    return float(q1 - k * iqr), float(q3 + k * iqr)


def clean_titanic(df: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy of the raw Titanic training DataFrame.

    Steps
    -----
    1. Validate that the expected columns exist and drop duplicate rows.
    2. ``Age``: add ``AgeWasMissing`` flag, then impute with the median age of the
       passenger's (Pclass, Sex) group (more faithful than one global median).
    3. ``Embarked``: fill the 2 missing ports with the mode.
    4. ``Cabin``: 77% missing, so keep the signal as ``HasCabin`` and ``Deck``
       (first letter, 'U' = unknown) and drop the raw column.
    5. Feature helpers: ``Title`` (from Name), ``FamilySize``, ``IsAlone``.
    6. Outliers are *flagged, not deleted*: ``Fare_outlier`` / ``Age_outlier``
       use Tukey's 1.5*IQR fences; ``LogFare`` (log1p) tames the right skew.
    7. Dtypes: Pclass -> ordered category, Sex/Embarked/Deck/Title -> category,
       Survived stays 0/1 int so its mean is the survival rate.

    Parameters
    ----------
    df : pandas.DataFrame
        Raw data as returned by ``pd.read_csv("train.csv")``. Not modified.

    Returns
    -------
    pandas.DataFrame
        Cleaned copy with no missing values in any column.

    Raises
    ------
    ValueError
        If required columns are missing.
    """
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    out = df.copy().drop_duplicates(subset="PassengerId").reset_index(drop=True)

    # Age -------------------------------------------------------------------
    out["AgeWasMissing"] = out["Age"].isna()
    group_median = out.groupby(["Pclass", "Sex"])["Age"].transform("median")
    out["Age"] = out["Age"].fillna(group_median).fillna(out["Age"].median())

    # Embarked --------------------------------------------------------------
    out["Embarked"] = out["Embarked"].fillna(out["Embarked"].mode().iloc[0])

    # Cabin -> HasCabin / Deck -----------------------------------------------
    out["HasCabin"] = out["Cabin"].notna()
    out["Deck"] = out["Cabin"].str[0].fillna("U")
    out = out.drop(columns="Cabin")

    # Feature helpers --------------------------------------------------------
    out["Title"] = (
        out["Name"].str.extract(r",\s*([^.]+)\.", expand=False).str.strip()
        .replace(RARE_TITLE_MAP)
    )
    out["Title"] = out["Title"].where(out["Title"].isin(["Mr", "Mrs", "Miss", "Master"]), "Rare")
    out["FamilySize"] = out["SibSp"] + out["Parch"] + 1
    out["IsAlone"] = out["FamilySize"] == 1

    # Outlier flags + log transform --------------------------------------------
    for col in ("Fare", "Age"):
        lo, hi = iqr_bounds(out[col])
        out[f"{col}_outlier"] = (out[col] < lo) | (out[col] > hi)
    out["LogFare"] = np.log1p(out["Fare"].astype(float))

    # Dtypes -----------------------------------------------------------------
    out["Pclass"] = pd.Categorical(out["Pclass"], categories=[1, 2, 3], ordered=True)
    for col in ("Sex", "Embarked", "Deck", "Title"):
        out[col] = out[col].astype("category")
    out["Age"] = out["Age"].astype(float)
    out["Fare"] = out["Fare"].astype(float)
    return out
