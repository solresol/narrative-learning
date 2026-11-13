# Historical correction: 11 November 2026

## Status and preservation

The 11 November analysis used PostgreSQL 18 in read-only repeatable-read
transactions. The raw records and legacy outputs were preserved. The two CSVs
in [reanalysis-2026-11-11](reanalysis-2026-11-11/) contain aggregate results.
They match the final archived summaries byte for byte. The archived manifests
record the source code and configuration hashes, PostgreSQL snapshots and
artifact hashes. Detailed row-level exports are held in the private archive.

The analysis scripts write versioned CSV and JSON artifacts to a new output
directory. The historical reanalysis reads the configured PostgreSQL database.
The supplemental baseline script fits its three local estimators from the
training partition of each split.

## Evaluation policy

Recomputed 2,451 rounds, 188 eligible selected runs and 30,925 same-cohort
three-way ensembles. Select each investigation's round using the maximum of
minimum train/validation accuracy, considering only complete valid predictions
on those two partitions; break ties by earliest round ID. Never use test results
or missing-test coverage to select another round. Missing selected test results
have no primary accuracy or confidence interval; observed-only results and
pessimistic/optimistic bounds are labeled separately.

The summary selects single runs and ensembles using validation accuracy only,
with deterministic ID ties. Ensemble summaries require three distinct model
configurations, which need not be three distinct underlying model families.
Repeated investigations are retained as replicate runs, not silently removed.
The full ensemble export labels repeated configurations and distinct trainers.
Every member must predict a row validly before its vote is evaluated.

Titanic's two split cohorts are never pooled. All confidence intervals use the
actual test denominator. Legacy baseline values were confidence lower bounds,
not point accuracies, and are not directly substituted for these new metrics.

117,440 predictions outside their round's split were excluded; 3,660 invalid
labels and three orphan rounds/splits were flagged. One investigation/split
had no complete train/validation round. These are record counts, not numbers
of independent model failures. Current split tables have no null/contradictory
flags, missing targets or dangling subject IDs.

## Descriptive results

Correct test predictions, validation-selected single / three-way ensemble:
- Espionage: 17/20 / 17/20.
- Potions: 12/20 / 13/20.
- South German Credit: 82/113 / 71/113.
- Time-travel insurance: 15/20 / 15/20.
- Titanic split 1: 37/51 / 37/51.
- Wisconsin: 55/66 / 61/66.

Supplemental matched-split logistic regression scores respectively:
18/20, 16/20, 84/113, 16/20, 43/51, 62/66. The credit majority-class
baseline is 88/113. Titanic split 2 logistic is 34/44, but there is no eligible
narrative comparison in the selected summary. Majority and tree results are
also exported. Preprocessing is fit using training data only. These three
methods are new reproducible reruns, not an exact replay of the old seven-method
suite; defaults, versions and seed zero are recorded.

Do not interpret small differences as statistical superiority. Old test sets
were already examined, model/executor choice is confounded, and thousands of
combinations were searched on small validation sets. These are exploratory
historical corrections, not fresh confirmatory evidence. The results do not
yet establish that narrative learning generally beats simple models or that
ensembling is consistently necessary.

## Validation and remaining work

The tests cover missing predictions, deterministic round selection, confidence
intervals and training-only preprocessing. The two summary CSVs and the
archived artifacts were checked against the final manifests. Four methods
from the historical baseline suite remain outside this reanalysis.

Release-date trend fitting remains pending joint verification of trainer and
executor release dates and historical aliases. A confirmatory study would
need new or locked holdouts to reduce test-selection bias.
