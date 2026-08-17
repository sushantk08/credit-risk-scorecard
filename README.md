# Credit Risk Scorecard

A probability-of-default model for business lending, built the way a regulated
credit risk team builds one: SQL feature engineering with point-in-time
correctness, weight-of-evidence binning, a logistic scorecard scaled to points,
validation on an out-of-time holdout, and a scoring service that returns
adverse-action reason codes alongside the decision.

The interesting parts are not the model fit. They are the four places this kind
of project usually goes quietly wrong, each of which is handled explicitly and
covered by a test: target leakage through post-origination fields, leakage
through peer-group aggregates that include the future, a random train/test
split that lets the model learn from loans originated after the ones it is
scored on, and features that are predictive in sample but already drifting.

The second of those was, for most of this project's life, an example of the
problem rather than a solution to it. The peer aggregates were target-free —
`AVG(credit_amount) OVER (PARTITION BY purpose)` — so every leakage test passed
while the average quietly included loans originated years after the one being
scored. Target-free is not the same as available-at-origination. They are now
bounded to earlier vintages on the same frame as the target encoding, and there
is a mutant in `scripts/mutate.py` that reverts them to prove the new test
catches it. The German Credit path is the exception and says so in the SQL: that
dataset ships no origination dates, so nothing there can be bounded, which is
also why the German run splits randomly and is never described as out-of-time
validated.

## Running it

The pipeline needs only pandas and numpy. Everything else is optional and
degrades gracefully: without scikit-learn the logistic regression is fitted by a
numpy IRLS solver and the challenger comparison is skipped; without MLflow the
run still writes all its artifacts to disk; without FastAPI the model bundle can
still be loaded and scored in-process.

```bash
pip install -r requirements.txt

python scripts/selftest.py                  # run the tests
python scripts/mutate.py                     # prove the leakage tests actually fail on leakage
make smoke                                   # train on synthetic data, proves the code runs

python scripts/get_data.py german           # download UCI German Credit
make train                                  # train on real data

python scripts/get_data.py sba              # Kaggle instructions for the SBA data
make train-sba                              # the run worth reporting
```

Then serve it:

```bash
uvicorn src.serve:app --port 8000
curl -s localhost:8000/health
docker build -t credit-scorecard . && docker run -p 8000:8000 credit-scorecard
```

## Data

Two real datasets are supported. UCI German Credit (1,000 rows, 20 attributes)
needs no account and is the fastest way to see the pipeline work end to end. SBA
national loan data (~899,000 U.S. Small Business Administration loans,
1987–2014, from Kaggle) is the one to use for a serious run: it is business
lending rather than consumer, and it carries approval dates, which is what makes
a genuine out-of-time split and a vintage analysis possible.

A third "dataset" is a synthetic generator in `src/data.py`. It exists so the
test suite and CI can run without a credentialed download. Metrics computed on
it describe the random generator, not a loan book, and the pipeline labels them
as such: `metrics.json` gains a `FIXTURE_DO_NOT_REPORT` key, and
`scripts/report_metrics.py` exits with an error rather than generate a claim
from them.

German Credit contains `personal_status_sex` and `foreign_worker`. Both are
protected attributes under fair-lending rules, so `load_german` drops them by
default. They can be loaded with `drop_protected=False` if you want to measure
disparate impact, but they are never model inputs.

## How it works

**Feature layer (`sql/`, `src/features.py`).** Features are computed in SQL,
executed by SQLite, using CTEs and window functions. Peer-group comparisons ask
how unusual a loan is for its industry or purpose, against the peer average of
strictly earlier vintages. Historical default rates by sector and state are
computed the same way — `ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING` — so a
loan's own cohort can never feed its own features. Drop the `1 PRECEDING` bound
and the model's backtest improves and its production performance collapses, so
`tests/test_pipeline.py` recomputes the same quantities in pandas from strictly
earlier vintages and compares them exactly.

Those tests are themselves checked by `make mutate`, which corrupts the SQL in a
temporary copy and requires the tests to fail: six mutants, covering widening the
frame to `CURRENT ROW`, shifting it to `1 FOLLOWING`, narrowing it to
`2 PRECEDING`, the same widening on the SBA path, reverting the peer average to an
unbounded cross-sectional mean, and re-ranking the cohort percentile across every
vintage instead of within the loan's own. A test that only fails in one direction
is not pinning the frame down, it is agreeing with it.

That harness paid for itself immediately. On its first run the SBA leakage mutant
**survived** — and the reason was that the SBA test's assertions all sat behind an
`if exp_n < 200: continue` guard, the test fixture was too small for any cohort to
clear 200, and so the test had been passing green while comparing nothing at all. The fixture is now large enough to clear the threshold and the test asserts a
minimum number of comparisons actually happened. A conditional assertion needs to
state how many times it expects to fire, or it will eventually fire zero times and
call that success.

**Binning (`src/woe.py`).** Each feature is quantile-binned and replaced by the
weight of evidence of its bin, `ln((good% in bin)/(bad% in bin))`. Information
Value ranks features; anything under 0.02 carries nothing, and anything over
about 0.6 is treated as a leakage suspect rather than a discovery, because in
credit data an IV that high usually means the feature encodes the outcome. Bins
holding less than 5% of rows are merged — numeric bins into an adjacent bin so
the intervals stay contiguous, categorical levels into the bin with the closest
WOE. Missing values get their own bin when they are common enough, because a
non-response is often predictive in its own right.

**Selection.** After IV screening, features are screened again for stability.
The obvious test — PSI between train and test — would use the test period to
choose features, so the screen runs inside the training window instead: early
half against late half. Features already drifting during training are dropped
before fitting, and test-period PSI stays an honest out-of-sample diagnostic.

On the fixture this drops three of eleven candidates, for two different reasons.
`purpose_prior_default_rate` and `purpose_prior_volume` drift by construction: a
running total over an expanding window is a different distribution early in the
book than late in it, and their in-train PSI comes out at 17.47 and 24.23 against a
threshold of 0.25. Those are the features most likely to look strong in backtest
and decay in production, so the screen earning its place on them is the expected
result.

`amount_vs_peer` is the interesting one, at a PSI of 4.31. Bounding the peer average
to strictly earlier vintages leaves the earliest vintage with no peers at all, so
the ratio is NULL for every loan in it — the missing bin holds a large share of the
early training half and none of the late half, which is drift by any measure. The
change that made the feature point-in-time correct is precisely what made it
unstable inside the training window, and dropping it is right: a feature whose
missingness is a function of calendar position is partly measuring the age of the
book rather than the borrower. Whether it would survive on a longer real history,
where the unpeered vintage is a smaller fraction of the window, is a question for
the SBA run and not one to assume from here.

Nothing else about the screen should be read off these numbers. The fixture is a
random generator, so what it can demonstrate is that the mechanism fires on the
features it was built to catch — not what the screen costs in Gini, which only a
real book can answer.

**Model (`src/scorecard.py`).** Logistic regression on the WOE values, scaled to
points with the standard parameterisation: 600 points at 50:1 good:bad odds, 20
points to double the odds. A gradient-boosting challenger is trained on
identical inputs, so the comparison isolates the cost of the linear constraint
rather than confounding it with a different feature set. If the tree model wins
by very little, the interpretable model is the right one to ship.

**Explanation.** Reason codes need no SHAP. In a linear WOE scorecard each
feature's contribution to the score is exactly `coefficient × WOE`, so the
reasons an application scored down fall directly out of the model and are fully
deterministic. `/score` returns the four largest negative contributions with
each decision.

**Serving (`src/serve.py`).** An application with most fields blank scores near
the portfolio base rate, because missing values map to near-neutral WOE bins.
Returning "approve" on that basis would be wrong — the model has no
information, it is not expressing confidence — so those applications are routed
to `refer` instead.

## Validation

The metrics reported are the ones a credit risk team actually quotes: Gini
rather than AUC, KS for discrimination, Brier score and a decile calibration
table for the level rather than just the ranking, and PSI for stability. All are
implemented from definitions in `src/metrics.py` rather than imported, so each
one can be explained.

Ranking quality is not the deliverable. The approval-rate/bad-rate curve is:
if we approve the best 70% of applicants, what is the bad rate in the approved
book, and what does that do to expected profit given that a default costs
several times what a performing loan earns? That asymmetry is why the
profit-maximising cutoff is far more conservative than the accuracy-maximising
one, and it is the number an underwriting team will argue about.

## Results

**These are fixture numbers, and fixture numbers are not results.** They are
published here for one reason only: so that a reader can see the pipeline
produces a coherent, plausible set of diagnostics end to end, and so the numbers
in this table can be reproduced exactly by anyone who runs `make smoke`. They
describe the random generator in `src/data.py`, not a loan book. Quoting them as
model performance would be meaningless.

| metric | fixture value |
| --- | --- |
| dataset | synthetic fixture (4,000 rows, seed 7) |
| split | out-of-time on `vintage_year` |
| train / test rows | 2,788 / 1,212 |
| test Gini | 0.381 |
| test KS | 0.288 |
| test AUC | 0.690 |
| test Brier | 0.145 |
| train → test Gini | 0.457 → 0.381 |
| features considered → selected | 11 → 8 |
| dropped by drift screen | `purpose_prior_default_rate`, `purpose_prior_volume`, `amount_vs_peer` |
| flagged as leakage suspects | none |
| max feature PSI (train vs test) | 0.019 |
| score PSI (train vs test) | 0.019 |
| baseline bad rate | 19.6% |
| bad rate at 70% approval | 13.2% (−6.4 pts) |
| profit-maximising approval rate | 55.0%, bad rate 11.5% |

Every row of that table is generated from `artifacts/metrics.json` by
`scripts/readme_claims.py`, and `tests/test_readme.py` regenerates it from a fresh
run and fails if this file disagrees. That guard exists because the table drifted
away from the code twice, and both times a reader caught it before the build did.

Two things in it are worth reading even though the data is synthetic, because they
are properties of the *pipeline* rather than of the numbers. The train-to-test Gini
gap (0.457 → 0.381) is the ordinary cost of an out-of-time split, and a pipeline
that showed no gap at all would be the suspicious one. And approving the best 70%
moves the bad rate from 19.6% to 13.2%, while expected profit is maximised by
approving only 55.0% of applicants, at an 11.5% bad rate — that gap between
"accurate" and "profitable" is the asymmetry the whole exercise is about.

For real numbers, run `make train` after `python scripts/get_data.py german`, or
`make train-sba` for the SBA data. `make report` then describes the run in prose,
and closes with a ledger of what the run leaves unestablished - a random split, an
untrained challenger, a missing MLflow record. Pointed at a fixture run it exits
non-zero and describes nothing, unless you pass `--force`, which prints the
summary with every line stamped unreportable.

## Layout

```
sql/          feature engineering, one file per dataset
src/
  data.py       loaders + the synthetic fixture
  features.py   SQLite runner, out-of-time split, feature matrix
  woe.py        WOE binning, IV, leakage screen
  scorecard.py  IRLS logistic regression, points scaling, reason codes
  metrics.py    Gini, KS, Brier, calibration, PSI, approval/profit curves
  train.py      the pipeline
  serve.py      FastAPI scoring service
tests/        leakage, fairness, metric and README-consistency invariants
scripts/
  get_data.py       dataset download, and Kaggle instructions for SBA
  selftest.py       test runner that works with or without pytest installed
  mutate.py         mutation harness for the leakage tests
  report_metrics.py describes a real run; refuses a fixture one
  readme_claims.py  generates and verifies every number quoted in this file
  _pytest_shim/     minimal pytest stand-in for locked-down environments
```

## Continuous integration

CI runs two jobs. The required one installs only pandas, numpy and pytest,
because that is what this README promises the pipeline needs — if the fallbacks
break, the promise is false and the build should say so. It runs the suite twice
(under pytest and under the bundled runner that works without it), then the
mutation harness, then a synthetic training run, and finally asserts the two
honesty guards still fire: that a fixture run labels itself unreportable, and
that the metrics reporter exits non-zero rather than describe fixture numbers as
results.

The second job installs the full `requirements.txt` and trains with both optional
paths switched on — the gradient-boosting challenger and MLflow logging — and is
allowed to fail. A break there means a scikit-learn or MLflow release moved
underneath code the required job never executes, which is worth seeing but is not
a defect in the project: the fallbacks exist so that case stays non-fatal.

## Notes on what this is not

Loss given default and exposure at default are not modelled, so there is no
full expected-loss calculation — the profit curve uses an assumed
loss-to-margin ratio, which you should replace with real unit economics before
quoting any figure from it. There is no reject-inference step, so the model is
fitted on approved loans only and inherits whatever selection the original
underwriting applied. Neither omission is hidden, and `make report` prints both
of them in its own ledger of what a run leaves unestablished.
