-- Feature engineering for the synthetic smoke-test fixture.
--
-- Mirrors the structure of features_sba.sql (including the point-in-time
-- target encoding) so the SQL path is exercised end to end by the test suite.
-- Any metric produced from this fixture describes the random generator, not a
-- real loan book, and must never be reported.

WITH base AS (
    SELECT
        loan_id,
        duration_months,
        credit_amount,
        age_years,
        employment_years,
        purpose,
        checking_status,
        vintage_year,
        is_default
    FROM loans
),

-- PEER GROUP (target-free, but still time-sensitive)
--
-- This block used to read:
--     AVG(credit_amount) OVER (PARTITION BY purpose)
-- which averages over the whole book, including loans originated years after
-- the one being scored. It carries no target information, so it is not target
-- leakage and no leakage test objected to it - which is precisely why it
-- survived review. It is still a feature that could not be computed at
-- origination, and a project that advertises point-in-time discipline does not
-- get to make an exception for the features that happen to be convenient.
--
-- The peer average is now a running mean over strictly earlier vintages, on the
-- same frame as the target encoding below. The percentile is ranked within the
-- loan's own cohort rather than across all time: same-cohort information is
-- contemporaneous rather than future, which is a materially weaker claim than
-- ranking a 2001 loan against the 2006 book.
peer_agg AS (
    SELECT purpose, vintage_year,
           SUM(credit_amount) AS amt_sum,
           COUNT(*)           AS n
    FROM base
    GROUP BY purpose, vintage_year
),

peer_prior AS (
    SELECT
        purpose,
        vintage_year,
        SUM(amt_sum) OVER (
            PARTITION BY purpose ORDER BY vintage_year
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ) AS prior_amt_sum,
        SUM(n) OVER (
            PARTITION BY purpose ORDER BY vintage_year
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ) AS prior_amt_n
    FROM peer_agg
),

peer AS (
    SELECT
        b.loan_id,
        pp.prior_amt_sum * 1.0 / NULLIF(pp.prior_amt_n, 0) AS peer_avg_amount,
        PERCENT_RANK() OVER (
            PARTITION BY b.purpose, b.vintage_year ORDER BY b.credit_amount
        ) AS amount_pctile_in_cohort
    FROM base b
    LEFT JOIN peer_prior pp
           ON pp.purpose = b.purpose AND pp.vintage_year = b.vintage_year
),

-- POINT-IN-TIME TARGET ENCODING
-- Aggregate the target by (purpose, vintage), then take a running total that
-- excludes the current vintage entirely:
--     ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
-- Without the "1 PRECEDING" bound, a row's own outcome feeds its own feature
-- and the model scores beautifully in backtest and fails in production.
-- The earliest vintage has no history, so the feature is NULL there; the WOE
-- encoder treats that as its own bin rather than imputing it away.
vintage_agg AS (
    SELECT purpose, vintage_year, SUM(is_default) AS bads, COUNT(*) AS n
    FROM base
    GROUP BY purpose, vintage_year
),

vintage_prior AS (
    SELECT
        purpose,
        vintage_year,
        SUM(bads) OVER (
            PARTITION BY purpose ORDER BY vintage_year
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ) AS prior_bads,
        SUM(n) OVER (
            PARTITION BY purpose ORDER BY vintage_year
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ) AS prior_n
    FROM vintage_agg
)

SELECT
    b.*,
    ROUND(b.credit_amount * 1.0 / NULLIF(b.duration_months, 0), 2) AS amount_per_month,
    ROUND(b.credit_amount * 1.0 / NULLIF(p.peer_avg_amount, 0), 4) AS amount_vs_peer,
    ROUND(p.amount_pctile_in_cohort, 4)                            AS amount_pctile_in_cohort,
    CASE WHEN v.prior_n >= 50
         THEN ROUND(v.prior_bads * 1.0 / v.prior_n, 5)
         ELSE NULL
    END                                                            AS purpose_prior_default_rate,
    v.prior_n                                                      AS purpose_prior_volume
FROM base b
JOIN peer p          ON p.loan_id = b.loan_id
LEFT JOIN vintage_prior v
       ON v.purpose = b.purpose AND v.vintage_year = b.vintage_year;
