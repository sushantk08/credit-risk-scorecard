-- Feature engineering for the SBA national loan table.
--
-- Run against SQLite via src/features.py, after src/data.py:load_sba() has
-- cleaned the currency columns and dropped the charge-off fields.
--
-- Two things in here are the whole point of the file:
--
-- 1. POINT-IN-TIME TARGET ENCODING. Sector and bank default history are
--    genuinely predictive, and are also the easiest way to leak the future
--    into the past. Every target aggregate below is a running total over
--    STRICTLY EARLIER approval years:
--        ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
--    The current year is excluded, so a loan's own outcome and its cohort's
--    outcomes can never reach its own features.
--
-- 2. NO POST-ORIGINATION FIELDS. Anything only knowable after the loan is
--    live cannot be an input to the approve/decline decision. ChgOffDate,
--    ChgOffPrinGr and BalanceGross are dropped upstream in data.py; nothing
--    here reintroduces them.

WITH base AS (
    SELECT
        loan_id,
        State                                            AS state,
        BankState                                        AS bank_state,
        naics_sector,
        approval_year,
        Term                                             AS term_months,
        NoEmp                                            AS n_employees,
        CASE WHEN NewExist = 2 THEN 1 ELSE 0 END         AS is_new_business,
        CASE WHEN UrbanRural = 1 THEN 'urban'
             WHEN UrbanRural = 2 THEN 'rural'
             ELSE 'unknown' END                          AS urban_rural,
        CASE WHEN FranchiseCode IN (0, 1) THEN 0 ELSE 1 END AS is_franchise,
        TRIM(UPPER(COALESCE(RevLineCr, 'U')))            AS revolving_line,
        TRIM(UPPER(COALESCE(LowDoc, 'U')))               AS low_doc,
        CreateJob                                        AS jobs_created,
        RetainedJob                                      AS jobs_retained,
        GrAppv                                           AS gross_approved,
        SBA_Appv                                         AS sba_approved,
        DisbursementGross                                AS disbursed,
        guaranteed_share,
        amount_per_employee,
        is_default
    FROM loans
    WHERE approval_year IS NOT NULL
      AND GrAppv > 0
),

-- ---------------------------------------------------------------- ratios
derived AS (
    SELECT
        b.*,
        ROUND(b.gross_approved * 1.0 / NULLIF(b.term_months, 0), 2)   AS approved_per_month,
        ROUND(b.disbursed * 1.0 / NULLIF(b.gross_approved, 0), 4)     AS disbursed_share,
        b.jobs_created + b.jobs_retained                              AS jobs_total,
        CASE WHEN b.term_months >= 240 THEN 1 ELSE 0 END               AS is_real_estate_term,
        CASE WHEN b.n_employees = 0 THEN 1 ELSE 0 END                  AS is_zero_employee
    FROM base b
),

-- ------------------------------------------------- peer group (no target)
--
-- Target-free, but not time-free. These used to be
--     AVG(gross_approved) OVER (PARTITION BY naics_sector)
-- i.e. averaged across every vintage in the file, so a 1995 loan was compared
-- against a sector average that included 2010. No leakage test caught it because
-- the target is not involved - but the feature is still unavailable at
-- origination, which is the actual standard.
--
-- Sector averages are now running means over strictly earlier approval years, on
-- the same frame as the sector default history below. The percentile is ranked
-- within the loan's own approval year.
peer_agg AS (
    SELECT naics_sector, approval_year,
           SUM(gross_approved) AS appv_sum,
           SUM(term_months)    AS term_sum,
           COUNT(*)            AS n
    FROM derived
    GROUP BY naics_sector, approval_year
),

peer_prior AS (
    SELECT
        naics_sector,
        approval_year,
        SUM(appv_sum) OVER (
            PARTITION BY naics_sector ORDER BY approval_year
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ) AS prior_appv_sum,
        SUM(term_sum) OVER (
            PARTITION BY naics_sector ORDER BY approval_year
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ) AS prior_term_sum,
        SUM(n) OVER (
            PARTITION BY naics_sector ORDER BY approval_year
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ) AS prior_peer_n
    FROM peer_agg
),

peer AS (
    SELECT
        d.loan_id,
        pp.prior_appv_sum * 1.0 / NULLIF(pp.prior_peer_n, 0) AS sector_avg_approved,
        pp.prior_term_sum * 1.0 / NULLIF(pp.prior_peer_n, 0) AS sector_avg_term,
        PERCENT_RANK() OVER (
            PARTITION BY d.naics_sector, d.approval_year ORDER BY d.gross_approved
        ) AS approved_pctile_in_cohort
    FROM derived d
    LEFT JOIN peer_prior pp
           ON pp.naics_sector = d.naics_sector
          AND pp.approval_year = d.approval_year
),

-- ------------------------------------ point-in-time sector default history
sector_year AS (
    SELECT naics_sector, approval_year,
           SUM(is_default) AS bads, COUNT(*) AS n
    FROM derived
    GROUP BY naics_sector, approval_year
),
sector_prior AS (
    SELECT
        naics_sector,
        approval_year,
        SUM(bads) OVER (
            PARTITION BY naics_sector ORDER BY approval_year
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ) AS prior_bads,
        SUM(n) OVER (
            PARTITION BY naics_sector ORDER BY approval_year
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ) AS prior_n
    FROM sector_year
),

-- -------------------------------------- point-in-time state default history
state_year AS (
    SELECT state, approval_year,
           SUM(is_default) AS bads, COUNT(*) AS n
    FROM derived
    GROUP BY state, approval_year
),
state_prior AS (
    SELECT
        state,
        approval_year,
        SUM(bads) OVER (
            PARTITION BY state ORDER BY approval_year
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ) AS prior_bads,
        SUM(n) OVER (
            PARTITION BY state ORDER BY approval_year
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ) AS prior_n
    FROM state_year
),

-- ---------------------------------------------------- book-level context
book AS (
    SELECT
        loan_id,
        COUNT(*) OVER (PARTITION BY approval_year) AS cohort_size,
        -- Ranked within the approval year. An unpartitioned NTILE places a 1995
        -- loan in a decile defined by the 2010 book, which is the same
        -- future-information problem as the peer averages above, just quieter.
        NTILE(10) OVER (
            PARTITION BY approval_year ORDER BY gross_approved
        ) AS approved_decile_in_cohort
    FROM derived
)

SELECT
    d.*,

    ROUND(d.gross_approved * 1.0 / NULLIF(p.sector_avg_approved, 0), 4) AS approved_vs_sector,
    ROUND(d.term_months * 1.0 / NULLIF(p.sector_avg_term, 0), 4)        AS term_vs_sector,
    ROUND(p.approved_pctile_in_cohort, 4)                               AS approved_pctile_in_cohort,

    -- shrunk toward NULL when the history is too thin to trust
    CASE WHEN sp.prior_n >= 200
         THEN ROUND(sp.prior_bads * 1.0 / sp.prior_n, 5) END            AS sector_prior_default_rate,
    sp.prior_n                                                          AS sector_prior_volume,

    CASE WHEN stp.prior_n >= 200
         THEN ROUND(stp.prior_bads * 1.0 / stp.prior_n, 5) END          AS state_prior_default_rate,
    stp.prior_n                                                         AS state_prior_volume,

    bk.cohort_size,
    bk.approved_decile_in_cohort

FROM derived d
JOIN peer  p  ON p.loan_id  = d.loan_id
JOIN book  bk ON bk.loan_id = d.loan_id
LEFT JOIN sector_prior sp
       ON sp.naics_sector = d.naics_sector AND sp.approval_year = d.approval_year
LEFT JOIN state_prior stp
       ON stp.state = d.state AND stp.approval_year = d.approval_year;
