-- Feature engineering for the German Credit table.
--
-- Run against SQLite via src/features.py. Everything here is deliberately
-- expressed in SQL rather than pandas, because that is how feature layers are
-- built when the data lives in a warehouse and does not fit in memory.
--
-- LEAKAGE NOTE
-- German Credit has no date column, so there is no way to compute a
-- point-in-time peer-group default rate: any target aggregate would include
-- the row's own outcome and every future outcome. So this file computes only
-- target-free features. The peer-group target encoding lives in
-- features_sba.sql, where approval dates make it safe.

WITH base AS (
    SELECT
        loan_id,
        checking_status,
        duration_months,
        credit_history,
        purpose,
        credit_amount,
        savings_status,
        employment_since,
        installment_rate_pct,
        other_debtors,
        residence_since,
        property_type,
        age_years,
        other_installment_plans,
        housing,
        existing_credits,
        job,
        dependents,
        telephone,
        is_default
    FROM loans
),

-- Peer group = loans taken for the same purpose. A EUR 8,000 loan is
-- unremarkable for a car and large for furniture; the ratio carries that.
--
-- These aggregates are cross-sectional, and unlike the fixture and SBA versions
-- they are NOT bounded to earlier vintages - because German Credit has no
-- origination date. There is no vintage column to bound them with. That is also
-- why the German run splits randomly rather than out of time, and why the
-- metrics reporter refuses to describe a German run as out-of-time
-- validated. The limitation is the dataset's, and the honest move is to say so
-- rather than to imply a discipline the data cannot support. Use the SBA dataset
-- if you want the point-in-time story end to end.
peer AS (
    SELECT
        loan_id,
        AVG(credit_amount)  OVER (PARTITION BY purpose) AS peer_avg_amount,
        AVG(duration_months) OVER (PARTITION BY purpose) AS peer_avg_duration,
        COUNT(*)            OVER (PARTITION BY purpose) AS peer_volume,
        PERCENT_RANK()      OVER (PARTITION BY purpose ORDER BY credit_amount)
            AS amount_pctile_in_peer
    FROM base
),

-- Same idea across the whole book, used for the affordability proxies.
book AS (
    SELECT
        loan_id,
        NTILE(5) OVER (ORDER BY credit_amount)   AS amount_quintile,
        NTILE(5) OVER (ORDER BY duration_months) AS duration_quintile
    FROM base
)

SELECT
    b.*,

    -- exposure per month: the crude monthly obligation
    ROUND(b.credit_amount * 1.0 / NULLIF(b.duration_months, 0), 2) AS amount_per_month,

    -- installment_rate_pct is the share of disposable income, so this inverts
    -- to an implied income scale. Not a true DTI, but monotonic in one.
    ROUND(
        (b.credit_amount * 1.0 / NULLIF(b.duration_months, 0))
        / NULLIF(b.installment_rate_pct, 0), 2
    ) AS implied_monthly_income_proxy,

    -- how unusual is this loan for its stated purpose
    ROUND(b.credit_amount * 1.0 / NULLIF(p.peer_avg_amount, 0), 4)  AS amount_vs_peer,
    ROUND(b.duration_months * 1.0 / NULLIF(p.peer_avg_duration, 0), 4) AS duration_vs_peer,
    ROUND(p.amount_pctile_in_peer, 4)                               AS amount_pctile_in_peer,
    p.peer_volume                                                   AS peer_volume,

    -- thin-file / experience proxies
    CASE WHEN b.existing_credits > 1 THEN 1 ELSE 0 END              AS has_multiple_credits,
    CASE WHEN b.checking_status = 'A14' THEN 1 ELSE 0 END           AS no_checking_account,
    CASE WHEN b.age_years < 26 THEN 1 ELSE 0 END                    AS is_young_borrower,
    b.age_years - b.duration_months / 12                            AS age_at_origination_less_term,

    k.amount_quintile,
    k.duration_quintile

FROM base b
JOIN peer p ON p.loan_id = b.loan_id
JOIN book k ON k.loan_id = b.loan_id;
