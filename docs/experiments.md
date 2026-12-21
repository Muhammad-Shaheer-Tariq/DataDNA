# Experiment summary · 2026-12-22

All figures below come from local CPU runs. Synthetic, public sample and simulated review results
are separate. Model choices and thresholds were frozen before testing. Local links resolve after
running the [reproduction commands](../README.md). Data, weights and run reports remain ignored.

## Development

| Task | Validation observations | Logistic F1 | Forest F1 | Choice |
|---|---:|---:|---:|---|
| Semantic type, macro | 82 | 0.8688 | 0.9307 | Forest |
| Equivalent column | 367 | 1.0000 | 1.0000 | Logistic |
| Join viability | 48 | 1.0000 | 1.0000 | Logistic |

Education and utility selected the candidates. Ties prefer logistic regression. The type forest
misclassified utility kWh as amount instead of other. For example, the logistic model confused
the student locality with a category. On fixed features, refitting selected estimators with seeds
42, 43 and 44 yielded validation means 0.9307, 1.0000 and 1.0000 with population SD zero in
each case. This measures estimator randomness alone. [Diagnostics](../reports/mvp/diagnostics.json)

## Frozen synthetic test

Inventory and rail share transformation machinery with training. Each of easy, medium and hard
had type macro-F1, match F1 and join F1 of 1.0000. These template scores do not establish
generalisation. The model saw all 18 types during fitting but only ten occurred in this test.

| Measure | Type | Matching | Joins |
|---|---:|---:|---:|
| Labelled observations | 85 | 390 | 48 |
| Brier | 0.0200 | 0.0013 | 0.0049 |
| ECE, ten bins | 0.0572 | 0.0084 | 0.0506 |

Type accuracy before abstention was 1.0. Abstention was 10.59%. Header and regex rules alone
reached 0.4823 macro-F1. Masking explicit header tokens and rule at inference yielded 1.0.
Physical dtype still uses some header hints. Match and join precision, recall, PR-AUC, P@3,
recall at truth size and MRR were all 1.0 on labelled candidates. Ranking uses one list per
scenario with reference-order tie breaking. Cardinality accuracy was 1.0 where labelled.
Both partial pairs were identified. Assignment yielded 1.0 F1 for each of the three match kinds.

Match baseline F1 was 0.3000 exact, 0.3000 fuzzy, 0.8667 overlap and 0.4783 header embeddings.
Removing embeddings or direct name scores separately left F1 at 1.0. Removing the value and
distribution group reduced it to 0.7083. This gives no evidence of incremental embedding benefit
here. Join containment at 0.8 scored 0.64. In one diagnostics run, building test features took
8.15 seconds for 85 columns including model loading and upstream predictions. This is not an
API latency estimate. Full [scores, reliability bins and confusion matrix](../reports/mvp/test.json).

## Oracle Sakila public sample

On three documented positive and six designed negative directions the model recovered all positives
and made four false positives. Precision 0.4286, recall 1.0, F1 0.6000 versus 0.5000 containment,
PR-AUC 0.5139, P@3 0.6667, false joins at three 0.3333, MRR 0.5, Brier 0.3587, ECE 0.4470 and
cardinality accuracy 1.0. Film ID to customer ID ranked first at 0.969 despite different entity
domains. A small selected key panel cannot establish retrieval quality over an entire database.
[Pair-level scores](../reports/mvp/sakila.json)

## Feedback simulation

No human participants. A museum fixture supplied 25 decisions per scorer. The separate subscription
fixture supplied 25 holdout pairs. The frozen gate benchmark reuses development validation with
difficulty and family checks. It never uses the final test. Clean votes accepted 5 matches and
1 join, rejecting 20 and 24 respectively. Both challengers tied v1 at F1 1.0 on both checks and
were archived. Holdout P@3 stayed 1.0 and 0.3333 respectively. Nominal noise levels 0/10/20%
flipped 0/2/5 votes after integer rounding. Both noisy join trials dropped development F1 to
0.8889. Match F1 stayed 1.0. This small exercise demonstrates the gate, not a feedback benefit.

[Matcher audit](../reports/mvp/simulation_matcher.json) · [Join audit](../reports/mvp/simulation_join_scorer.json)
· [Champion runs](../reports/mvp/runs.json) · [Release hashes](../reports/mvp/freeze.sha256)

The gate has a ceiling problem. Both incumbent F1 scores already equal 1.0, so a strict gain
is impossible on this panel. Keep the gate closed until a harder, independently labelled development
panel is predeclared and frozen. Do not tune it using Sakila or the synthetic final families.

## Local resource observation

One Linux CPU run with three sample files and 60 rows used 681.5 MiB peak RSS. Loading registry
artifacts took 1.285 s and cold preparation including MiniLM took 7.313 s. With columns in memory,
match, joins and export service calls took 17.2, 14.7 and 14.7 ms. These are single observations
without HTTP serialization or concurrency. [Resource report](../reports/mvp/resources.json)

Independent public schema matching, a real human pilot, larger load tests and frontend
integration remain outstanding. The Valentine metadata request timed out. Do not infer data rights
from the package licence.

### Subsequent release audit

The independent matching gap above was later narrowed using two verified Valentine Wikidata pairs.
The [backend checklist](backend_release_checklist.md) records the independent results, the rejected
mapping files and the harder development-only join panel. No release settings changed.
