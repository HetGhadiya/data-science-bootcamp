-- Week 1 - Titanic SQL (SQLite)
-- Tables (created by sql/sql_vs_pandas.py from data/raw/train.csv):
--   passengers(PassengerId, Survived, Pclass, Name, Sex, Age, SibSp, Parch, Ticket, Fare, Cabin, Embarked)
--   ports(code, port_name)            -- tiny lookup table so we can practise a JOIN
-- Each block starts with "-- name: <id>"; the runner executes them one by one.


-- name: w1_top_fares_first_class_women
-- Warm-up: SELECT + WHERE + ORDER BY + LIMIT. Name is a tie-breaker so results are deterministic.
SELECT Name, Age, Fare
FROM passengers
WHERE Sex = 'female' AND Pclass = 1
ORDER BY Fare DESC, Name ASC
LIMIT 5;


-- name: w2_average_age_by_class
-- Warm-up: GROUP BY with aggregates. COUNT(Age) ignores NULLs, so it shows how many ages are known.
SELECT Pclass,
       COUNT(Age)          AS with_age,
       ROUND(AVG(Age), 1)  AS avg_age
FROM passengers
GROUP BY Pclass
ORDER BY Pclass;


-- name: q1_survival_by_class_and_sex
-- Question 1: What was the survival rate by passenger class and sex?
-- AVG of a 0/1 column is the survival rate.
SELECT Pclass,
       Sex,
       COUNT(*)                       AS passengers,
       SUM(Survived)                  AS survivors,
       ROUND(100.0 * AVG(Survived), 1) AS survival_pct
FROM passengers
GROUP BY Pclass, Sex
ORDER BY Pclass, Sex;


-- name: q2_survival_by_port
-- Question 2: Did the port of embarkation matter - and is it really about class?
-- JOIN to the ports lookup (the 2 passengers with no port drop out of an inner join).
SELECT po.port_name,
       COUNT(*)                                                    AS passengers,
       ROUND(100.0 * AVG(pa.Survived), 1)                          AS survival_pct,
       ROUND(AVG(pa.Fare), 2)                                      AS avg_fare,
       ROUND(100.0 * AVG(CASE WHEN pa.Pclass = 1 THEN 1.0 ELSE 0 END), 1) AS first_class_pct
FROM passengers AS pa
JOIN ports      AS po ON po.code = pa.Embarked
GROUP BY po.port_name
ORDER BY survival_pct DESC;


-- name: q3_survival_by_age_band
-- Question 3: Were children really "saved first"? Survival by age band (known ages only).
-- CASE builds the bands; the numeric prefix keeps ORDER BY in life-stage order.
SELECT CASE
           WHEN Age < 13 THEN '1. Child (<13)'
           WHEN Age < 18 THEN '2. Teen (13-17)'
           WHEN Age < 40 THEN '3. Adult (18-39)'
           WHEN Age < 60 THEN '4. Middle (40-59)'
           ELSE               '5. Senior (60+)'
       END                              AS age_band,
       COUNT(*)                         AS passengers,
       ROUND(100.0 * AVG(Survived), 1)  AS survival_pct
FROM passengers
WHERE Age IS NOT NULL
GROUP BY age_band
ORDER BY age_band;
