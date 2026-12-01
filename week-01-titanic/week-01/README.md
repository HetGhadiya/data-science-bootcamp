# Week 1 — Titanic: from raw CSV to cleaned, visualised, summarised data

Dataset: Kaggle *Titanic: Machine Learning from Disaster* (`data/raw/train.csv`, 891 passengers).
Everything here is reproducible, version-controlled in Git, and verified (10 unit tests, SQL checked against Pandas).

## Deliverables

| What | Where |
|---|---|
| **Notebook** (clean → stats → charts → SQL → hypothesis tests, fully executed) | [`notebooks/titanic_analysis.ipynb`](notebooks/titanic_analysis.ipynb) |
| **SQL file** (3 questions + 2 warm-ups) | [`sql/queries.sql`](sql/queries.sql) · results in [`sql/sample_results.md`](sql/sample_results.md) |
| **Charts** (5 required + 3 extras) | [`figures/`](figures/) |
| Reusable `clean_titanic()` + pytest suite (stretch) | [`src/clean.py`](src/clean.py) · [`tests/test_clean.py`](tests/test_clean.py) |

## Project layout

```
week-01/
├── data/raw/train.csv          # original Kaggle file (never edited)
├── src/
│   ├── basics.py               # Task 1: args/kwargs, comprehensions, lambda, type hints, f-strings
│   ├── oop_io.py               # Task 2: classes, inheritance, dataclass, try/except/finally, CSV/JSON, pathlib
│   ├── numpy_demo.py           # Task 4: array creation, slicing, reshape, broadcasting, loop-vs-vectorised timing
│   └── clean.py                # clean_titanic() + iqr_bounds()
├── tests/test_clean.py         # 10 pytest tests
├── sql/
│   ├── queries.sql             # Task 8: SELECT / WHERE / GROUP BY / JOIN / ORDER BY
│   ├── sql_vs_pandas.py        # loads CSV into SQLite, asserts SQL == Pandas for every query
│   └── sample_results.md       # auto-generated result tables
├── notebooks/titanic_analysis.ipynb
└── figures/                    # PNGs saved by the notebook
```

## How to run

```bash
pip install -r requirements.txt
python src/basics.py            # Task 1 demo
python src/oop_io.py            # Task 2 demo
python src/numpy_demo.py        # Task 4 demo (vectorised is roughly 50-100x faster on 1M values; varies by machine)
python sql/sql_vs_pandas.py     # builds SQLite DB, runs queries, checks vs Pandas
python -m pytest -q             # 10 tests
jupyter nbconvert --to notebook --execute --inplace notebooks/titanic_analysis.ipynb
```

## Cleaning summary (`clean_titanic()`)

| Problem | Fix |
|---|---|
| Age missing (177, 19.9%) | median of the passenger's (Pclass, Sex) group + `AgeWasMissing` flag |
| Cabin missing (687, 77.1%) | keep the signal as `HasCabin` / `Deck`, drop the raw column |
| Embarked missing (2) | mode (`S`) |
| Fare outliers (116) / Age outliers (33) | **flagged** with Tukey 1.5×IQR fences, not deleted; `LogFare = log1p(Fare)` |
| Wrong dtypes | `Pclass` ordered category; `Sex`, `Embarked`, `Deck`, `Title` categories |

Result: 891 rows, 0 missing values, the input DataFrame is never mutated.

## Summary statistics

| | mean | median | mode | std dev | skew |
|---|---|---|---|---|---|
| Age | 29.11 | 26.0 | 25.0 | 13.30 | 0.53 |
| Fare | 32.20 | 14.45 | 8.05 | 49.69 | 4.79 |

Survival is correlated with class (r = −0.34) and fare (r = 0.26; 0.33 on the log scale), barely with age (−0.06).
Conditional probabilities: P(survive) = 0.384 · P(survive | female) = 0.742 · P(survive | male) = 0.189 · P(survive | 1st class) = 0.630 · P(survive | female and 1st class) = 0.968.

## Charts and insights

### 1 · Histogram — age and fare distributions
![histograms](figures/01_histograms.png)
- Age is a single hump (mean 29.1, median 26, skew 0.5) with a bump of young children — under-13s survived 58.0% against 38.4% overall.
- Fare is brutally right-skewed (skew 4.8; mean £32.20 vs median £14.45); `log(1 + Fare)` cuts the skew to 0.4, so use `LogFare` for correlations and models.
- Caveat: 177 ages were imputed from group medians, which stacks passengers on a few values and moves the median from 28 to 26.

### 2 · Boxplot — age and fare by class
![boxplots](figures/02_boxplots.png)
- Class stratifies both variables: median age 38 / 30 / 25 and median fare £60.29 / £14.25 / £8.05 for 1st / 2nd / 3rd class.
- Tukey's rule flags 116 fares above £65.63 — 104 of them first class. They are genuine luxury tickets (max £512.33), so they are flagged, not removed.
- Age has only 33 flagged outliers (all older than 57.75), so ages need no trimming.

### 3 · Correlation heatmap
![heatmap](figures/03_correlation_heatmap.png)
- Class is the strongest numeric link to survival (r = −0.34), then fare (+0.33 for `LogFare`, only +0.26 for raw `Fare` because skew hurts a linear measure). Age is almost uncorrelated (−0.06): its effect is non-linear (children).
- `Pclass` and `LogFare` correlate at −0.66, so they are largely one signal, not independent evidence.
- Correlation ≠ causation: fare and class stand in for cabin location and lifeboat access. Sex (categorical, so not on this grid) has a larger Cramér's V with survival (0.54) than class (0.34).

### 4 · Bar chart — survival by class and sex
![bar chart](figures/04_survival_by_class_sex.png)
- Sex dominates: women survived 96.8% / 92.1% / 50.0% across 1st / 2nd / 3rd class, men only 36.9% / 15.7% / 13.5%.
- Class mostly hurts women: third-class women fell to a coin flip (50.0%) yet still beat first-class men (36.9%).
- The male rates rest on large groups (n = 122, 108, 347), so the gap is not a small-sample artefact.

### 5 · Scatter (my choice) — age vs fare, coloured by outcome
![scatter](figures/05_scatter_age_fare.png)
- Survivors sit higher on the fare axis: median fare £26.00 vs £10.50 for those who died (Welch t-test p ≈ 3e-11).
- Among adults, age gives no clear separation (median 27 vs 25; p = 0.08, not significant). Vertical stripes are imputed ages sharing a group median.
- A cluster of low-fare orange points shows how much of the dying happened in third class, where fare is almost constant.

### Extras — line, countplot, pairplot
| | |
|---|---|
| ![line](figures/06_line_survival_by_age.png) | ![countplot](figures/07_countplot_class_outcome.png) |

- **Line:** "children first" holds — survival slides from 58.0% (under 13) to 26.9% (60+) — but the effect is weaker than sex or class, and the teen and 60+ bands are small (n = 44, 26).
- **Countplot:** third class is both the largest group (491) and the only one where most died: 372 of 491 (75.8%); in first class 136 of 216 (63.0%) survived.
- **Pairplot** ([`figures/08_pairplot.png`](figures/08_pairplot.png)): fare is the only variable that visibly separates outcomes (80.1% of the 336 who paid under £10 died; 67.7% of the 161 who paid £50+ survived). Family size is non-linear: solo 30.4%, families of 2–4 57.9%, families of 5+ 16.1%.

## SQL — three questions

All three are in [`sql/queries.sql`](sql/queries.sql) and asserted equal to their Pandas equivalents.

| # | Question | Answer |
|---|---|---|
| Q1 | Survival rate by class and sex? | Women 96.8 / 92.1 / 50.0%, men 36.9 / 15.7 / 13.5% (1st / 2nd / 3rd) |
| Q2 | Did port of embarkation matter? (`JOIN`) | Cherbourg 55.4%, Queenstown 39.0%, Southampton 33.7% — but 50.6% of Cherbourg passengers were first class vs 19.7% at Southampton, so port mostly proxies class |
| Q3 | Were children saved first? | Under-13s 58.0%, 13–17 47.7%, 18–39 38.4%, 40–59 39.4%, 60+ 26.9% |

## Hypothesis tests (stretch)

| Test | Result |
|---|---|
| χ² survival × sex | χ² = 260.7, p ≈ 1e-58, Cramér's V = 0.54 |
| χ² survival × class | χ² = 102.9, p ≈ 5e-23, Cramér's V = 0.34 |
| Welch t-test, Fare (survived vs died) | t = 6.84, p ≈ 3e-11 (Mann–Whitney agrees, p ≈ 5e-22) |
| Welch t-test, Age | t = −1.74, p = 0.08 — not significant |

Small p-values show the associations are unlikely to be chance; they say nothing about cause.

## Git workflow

Work was done on feature branches and merged into `main` with `--no-ff`:

```
feature/python-oop     → Tasks 1–2 (basics.py, oop_io.py)
feature/numpy-clean    → Task 4 + clean_titanic() + pytest
feature/analysis       → Tasks 5–8: notebook, SQL, figures, README
```

To publish and open the pull request:

```bash
git remote add origin https://github.com/<you>/<repo>.git
git push -u origin main feature/analysis
gh pr create --base main --head feature/analysis --title "Week 1: Titanic analysis" --fill
```

`.gitignore` excludes `__pycache__/`, `.pytest_cache/`, `.ipynb_checkpoints/`, virtualenvs, `*.db`, and `data/processed/` (regenerated by the scripts).

## Limitations

20% of ages were imputed, the data is one disaster, and all findings are associations, not causal effects.
