# DataDNA release 1 model cards

All three champions are CPU estimators with a dictionary vectorizer, seed 42 and temperature
0.5 selected on transit by minimum squared probability error. Validation chose between balanced
logistic regression and an 80-tree balanced random forest. Each task had disjoint fitting families.
[Data sheet](../data_sheet.md) · [Results and errors](../experiments.md)

## type_clf v1

MLflow run `b1429d7c4d324e49b1835abcb0091901`. Forest on retail, library and hotel. Inputs
include header tokens, rule output, physical dtype, pattern and character shares, length,
missingness and distinct ratio. Low confidence below 0.897147 (calibration tenth percentile)
or no observed values triggers abstention. The label remains visible. Decimal sensor readings
can resemble money. Validation macro-F1 0.9307. Test covers only ten classes.

## matcher v1

MLflow run `e8e8753a9782489899404c9de034943d`. Logistic regression on sports and clinic.
Features include exact and fuzzy headers, pinned MiniLM header cosine, observed and compacted
Jaccard, sample MinHash, hashed character histogram cosine, type agreement and distribution gaps.
Threshold 0.5. Equivalence is binary. Partial cases require an additional rule. The compacted
comparison removes spaces, hyphens and underscores and can collide. No independent public result.

## join_scorer v1

MLflow run `d6916b63e31947c898dc45879c38474e`. Logistic regression on music and lab.
Inputs include directional containment, distinct ratios, nulls, overlap, ID agreement and match score.
Threshold 0.5 for binary evaluation. Cardinality is a separate uniqueness rule. No probability
guarantees safe merging. In particular, unrelated sequential IDs can score above genuine keys.
Public Sakila F1 0.60 on nine selected directions. Require human review and check key formats,
nulls, coverage, row multiplication and re-identification risk.

### Post-freeze evidence

The [release audit](../backend_release_checklist.md) adds two external Wikidata matching scenarios
and a separate negative-control suite. At the v1 threshold the join model accepted all nine unrelated
ID pairs and missed nine planted links. Require independent key documentation and review before use.
