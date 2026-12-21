# DataDNA public dataset catalogue

## Week 1, Step 4 · 2026-12-21

This inventory covers eight source families. Only documentation and licence records were reviewed.
No data was downloaded, no release was pinned and no labels were approved. Before use, record the
exact artifact, version, checksum, applicable notices, selected columns, transformations and reviewer.

## Split and label rules

- Assign each family ID to one split before fitting or tuning. All rows, tables, files, projections,
  perturbations and derived views inherit that split. Development/validation eligibility means choose
  one role for the entire family. Keep the assignment fixed across experiments.
- Review semantic labels against source definitions, units and context. Numeric storage alone does
  not imply `quantity`. Record reviewer decisions and leave unresolved labels out of scoring.
- Check proposed positive joins against the pinned schema's foreign keys and referenced keys.
  A missing declaration leaves a pair unlabelled unless independent evidence establishes a negative.
  UCI flat files provide no join ground truth.
- Report natural public tables, public sample or constructed datasets, externally fabricated matching
  benchmarks and DataDNA-generated synthetic data separately. Preserve family-level results and provenance.
  Oracle and Chinook sample databases and the model-derived Car Evaluation data are constructed sources.

## Relational sample databases

### `mysql_sakila` — reserved final join test

Credit Oracle and the MySQL Sakila contributors. [Change history](https://dev.mysql.com/doc/sakila/en/sakila-news.html)
lists version 1.5. [Oracle's licence](https://dev.mysql.com/doc/sakila/en/sakila-license.html)
covers `sakila-schema.sql` and `sakila-data.sql` under New BSD. Preserve the applicable notices,
conditions and disclaimer. The manual and other accompanying material fall outside that grant.

Use only film(film_id), inventory(inventory_id, film_id), rental(rental_id, inventory_id, customer_id)
and customer(customer_id). Exclude all other columns, especially customer details and film text.
The [rental documentation](https://dev.mysql.com/doc/sakila/en/sakila-structure-tables-rental.html)
supports two candidate positives, `rental.inventory_id → inventory.inventory_id` and
`rental.customer_id → customer.customer_id`. Confirm both against the eventual pinned DDL.

**Do not access Sakila rows before final evaluation.** Exclude every table and derivative from training,
calibration, model selection, threshold tuning and feedback retraining. Freeze the model and thresholds
before evaluating join discovery and cardinality.

### `chinook` — development join ground truth

Credit Luis Rocha, © 2008–2024, [Chinook Database](https://github.com/lerocha/chinook-database).
[Releases](https://github.com/lerocha/chinook-database/releases) list v1.4.5.
Retain the copyright and permission notices under the [MIT terms](https://github.com/lerocha/chinook-database/blob/master/LICENSE.md).
The project describes real media metadata. Redistribution rights for that content remain unverified.

Use Invoice(InvoiceId) and InvoiceLine(InvoiceLineId, InvoiceId) for key-only joins.
A non-contact projection may add Quantity and UnitPrice. Omit media text, billing addresses,
contact fields, customer identities and other personal-like fields. Use the upstream data model
for the candidate `InvoiceLine.InvoiceId → Invoice.InvoiceId`. Verify the constraint against the
selected database dialect's DDL before scoring. The exact release SQL has not been inspected.

## UCI semantic profiling candidates

Each family below is eligible for **development or validation**. Each dataset link points to UCI's
official citation, variable definitions and licence statement. All six list
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Attribute the cited creators and UCI Machine
Learning Repository, link the source and licence, retain notices and describe changes including projections.
Column selections are proposals. Exclude unlisted fields.

| Family ID and UCI evidence | Attribution and DOI | Task, selected columns and label evidence | Exclusions |
|---|---|---|---|
| `uci_bike_sharing` · [Bike Sharing](https://archive.ics.uci.edu/dataset/275/bike-sharing-dataset) | H. Fanaee-T (2013), [10.24432/C5W894](https://doi.org/10.24432/C5W894) | Profile dates and counts. UCI defines dteday as the date and casual, registered and cnt as rental counts. Keep hourly and daily files together. | Drop instant, weather and calendar codes. |
| `uci_air_quality` · [Air Quality](https://archive.ics.uci.edu/dataset/360/air+quality) | S. Vito (2008), [10.24432/C59K5F](https://doi.org/10.24432/C59K5F) | Review Date and Time together for timestamps. Compare CO(GT) concentration with PT08.S1(CO) sensor response using UCI's units and sensor descriptions. | Drop other sensors and empty fields. Exclude the documented -200 missing marker from measurement evidence. |
| `uci_wine_quality` · [Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality) | P. Cortez, A. Cerdeira, F. Almeida, T. Matos and J. Reis (2009), [10.24432/C56S3T](https://doi.org/10.24432/C56S3T) | Profile fixed acidity, density and pH as physicochemical measurements per UCI. Keep red and white variants together. | Omit the quality rating and other predictors. |
| `uci_dry_bean` · [Dry Bean](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset) | UCI Dry Bean (2020), introductory paper by M. Köklü and İ. A. Özkan, [10.24432/C50S4B](https://doi.org/10.24432/C50S4B) | Review Area and Perimeter using UCI's geometric definitions and Class as a bean variety category. | Drop other shape features and duplicate representations. |
| `uci_car_evaluation` · [Car Evaluation](https://archive.ics.uci.edu/dataset/19/car-evaluation) | M. Bohanec (1988), [10.24432/C5JP48](https://doi.org/10.24432/C5JP48) | Test categorical typing on buying, maint, doors, persons, lug_boot and safety using UCI's enumerated levels, including numeric-looking levels. | Exclude the acceptability target. |
| `uci_online_retail` · [Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail) | D. Chen (2015), [10.24432/C5BW33](https://doi.org/10.24432/C5BW33) | Review Quantity, InvoiceDate and UnitPrice against UCI's item count, transaction timestamp and sterling price definitions. | Exclude CustomerID, Description, InvoiceNo, StockCode and Country. |

**Air Quality licence conflict.** The [UCI description](https://archive.ics.uci.edu/dataset/360/air+quality)
also limits use to research and expressly excludes commercial purposes. Restrict plans to research.
Seek clarification from UCI or the rights holder before redistribution or any broader use.

## Separate candidate for independent schema matching

[Valentine, Zenodo record 5084605](https://zenodo.org/records/5084605) remains unassigned.
The record and DOI resolver were inaccessible during this review. Verify the exact archive, subset,
attribution, licence, underlying source rights and reference correspondences before use.
The Python package licence cannot establish dataset permissions. Check for shared source families
across splits and report fabricated subsets separately from natural tables and our own generator.
Independent public schema-matching evaluation remains outstanding.

## Week 2, Step 5 — DataDNA synthetic smoke benchmark v1.0

From the repository root, run

```sh
uv run --project backend --locked --extra dev python scripts/tasks.py generate
python -m json.tool data/synthetic/manifest.json
```

The second command displays metadata only. The first rewrites the named benchmark files.
Append `--output-dir data/synthetic/trial` to the first command for an isolated run.
Use ignored directories for generated artifacts. Paths in the manifest resolve from the repository
root. Changing the destination changes those paths. Compare identical configurations with the same
repository-relative destination. No public files or services are used.

In `params.yaml`, seed defaults to 42 and `synthetic.entities` and `synthetic.children` default to
200 and 600 per family (minimum two each). Python 3.11, locked Faker 37.12.0 with en_US locale,
family-specific local seeds and a 2025-01-01 reference date control reproducibility.

| Family | Split | Entity, second view and events |
|---|---|---|
| retail | train | customers, customer_views, orders |
| education | validation | students, student_views, enrolments |
| inventory | test | products, product_views, stock_movements |

All variants share the same parent and child within a family. Keep them together. They are repeated
observations, not independent samples. Three families support smoke tests only. They cannot support
final modelling or generalisation claims. Type coverage is benchmark-wide, not guaranteed per split.

Each manifest scenario points to three input CSVs and a separate `<family>/<difficulty>/labels.json`.
Use only the CSVs as inputs. Inspect `transformations` for actual counts. Easy shuffles the view,
renames fields and uppercases descriptors. Medium abbreviates a header, removes ID hyphens, samples
rows and blanks some descriptors. Hard increases sampling loss and nulls at default sizes, transposes
header letters, adds distractors and expands city into an address. Tiny samples can round counts together.

Label references use `table.column` scoped to one scenario. `semantic_types` covers every header.
`matches` distinguishes equivalent, partial (city/address) and non_match. Unlisted pairs are unknown.
In `joins`, cardinality follows from → to. The two directions of the parent/event join describe one
relationship. For medium and hard 1:1 links, remove hyphens from the parent ID before comparison.
A positive link can have `safe_as_is=false`. Unique view keys may cover only part of the parent.
The repeated group attribute matches semantically but creates a negative N:M join with row explosion.

## Grouped MVP benchmark · release 1

The starter command still writes the original smoke layout. The separate DVC generator uses
`data/synthetic/grouped/manifest.json`. It builds 36 scenarios, 108 CSVs and 36 private label
files. Seeds, missingness and entity/view sizes follow Step 5. Roles apply to whole families.

| Role | Families | Labelled columns | Match pairs | Join directions |
|---|---|---:|---:|---:|
| Training | retail, library, hotel, sports, clinic, music, lab | 299 | 1393 | 168 |
| Validation including calibration | transit, education, utility | 123 | 552 | 72 |
| Frozen synthetic test | inventory, rail | 85 | 390 | 48 |

Type training sees all 18 classes in retail, library and hotel. Sports and clinic train matching.
Music and lab train join viability. Library adds a catalogue URL, book loans and renewals. Hotel
adds room rates, discounts and check-in dates. Fixtures include goals and visiting teams. Clinic
deliveries have lots and doses, with no patients. Concerts include venue capacity and door times.
Lab observations include temperature and humidity. Transit adds accessibility and departure times.
Meter readings include charges and consumption. Rail arrivals include cancellation and passenger counts.

Only the closed grouped generator labels other cross-table pairs as non-matches based on planted
concept identity. It adds a view-to-event key, unrelated key traps and additional non-key negatives.
A join positive denotes a planted relationship even if normalization is needed. Sampling can reduce
coverage. Ratios and keys at inference describe retained rows only. Unlabelled real pairs remain unknown.
Shared perturbation machinery, repeated columns and artificial keys limit external validity. Independent
simulation-only museum and subscription fixtures supply feedback and its holdout. Neither is a human pilot.

### Public evaluation record

After freezing the models, downloaded the [Oracle archive](https://downloads.mysql.com/docs/sakila-db.zip)
to ignored local storage for evaluation. SHA-256
`1374949903c68593e809f369b2de754644f9fd53f8cc13006fe47007c5142821`.
The original [Oracle licence](https://dev.mysql.com/doc/sakila/en/sakila-license.html) applies to
the two SQL files. Preserve their notices. No redistribution of the archive or manual is required.
The script checks the three DDL declarations before parsing the dump as text. It projects only IDs
from film (1,000), customer (599), inventory (4,581) and rental (16,044). Each foreign key's values
were checked against its referenced keys. Positives are inventory to film and rental to inventory
and customer. The six unordered pairs of distinct entity primary-key domains are designed negatives.
Their numeric ranges overlap but equal serial numbers do not establish common entity identity.
See [experiment limits](experiments.md). No Chinook, UCI or Valentine rows were used.

## Release audit addendum · 2026-12-22

The earlier Valentine access issue was resolved for a limited external evaluation. Reserve family
`valentine_wikidata_musicians` exclusively for independent schema matching. This is an externally
prepared, human-curated Wikidata subset. Keep it separate from Sakila, other Valentine sources and
DataDNA synthetic families. No training or threshold selection used it.

Credit Christos Koutras, Georgios Siachamis, Andra Ionescu, Kyriakos Psarakis, Jerry Brons,
Marios Fragkoulis, Christoph Lofi, Angela Bonifati and Asterios Katsifodimos.
[Zenodo record 5084605](https://zenodo.org/records/5084605) and
[DataCite metadata](https://api.datacite.org/dois/10.5281/zenodo.5084605) specify
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) for Valentine-datasets.zip.
The [paper, section V-B](https://arxiv.org/pdf/2010.07386) and
[upstream subset list](https://github.com/delftdata/valentine/blob/master/docs/research.md)
identify [Wikidata contributors' structured data](https://www.wikidata.org/wiki/Wikidata:Licensing)
under CC0. This assessment covers structured data only, no linked sites or media.
The software package licence was not used to establish these rights.

Retrieved only the ZIP central directory and Wikidata/Musicians segment. The published full-archive
MD5 is 98da6d6701806538e5c685f4426b95f6 (not independently computed). The two range SHA-256
pins are in scripts/release_eval.py. ZIP reads also check member CRCs. Kept original headers,
profiled the complete source and target columns locally and compared assigned equivalents to
the published mapping JSON. No value embedding, external inference or row redistribution.
Joinable and semjoinable pass exact reference validation. Exclude unionable and viewunion because
each maps givenName to forename while its source header is givenNameLabel. No mappings were repaired.
Other archive sources are outside this decision. See [release results](backend_release_checklist.md).
