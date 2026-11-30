-- =====================================================================
-- Credit Risk & Loan Default Analysis — SQL queries
-- Database: data/credit_risk.db (SQLite)
-- Tables: loans (cleaned applications + features), bureau, previous_applications
-- ("default" is a reserved word, so it is quoted)
-- =====================================================================

-- 1) PORTFOLIO KPIs
SELECT COUNT(*)                                   AS loans,
       ROUND(100.0 * AVG("default"), 2)           AS default_rate_pct,
       ROUND(SUM(loan_amount) / 1e6, 1)           AS exposure_m,
       ROUND(SUM(loan_amount * "default") / 1e6, 1) AS defaulted_exposure_m,
       ROUND(100.0 * SUM(loan_amount * "default") / SUM(loan_amount), 2) AS loss_exposure_pct
FROM loans;

-- 2) DEFAULT RATE BY EDUCATION, with comparison to portfolio average
SELECT education,
       COUNT(*)                                    AS loans,
       ROUND(100.0 * AVG("default"), 2)            AS default_rate_pct,
       ROUND(100.0 * AVG("default") - (SELECT 100.0 * AVG("default") FROM loans), 2) AS vs_portfolio_pp
FROM loans
GROUP BY education
ORDER BY default_rate_pct DESC;

-- 3) DEFAULT RATE BY INCOME TYPE x CONTRACT TYPE (segments with at least 200 loans)
SELECT income_type, contract_type, COUNT(*) AS loans,
       ROUND(100.0 * AVG("default"), 2) AS default_rate_pct
FROM loans
GROUP BY income_type, contract_type
HAVING COUNT(*) >= 200
ORDER BY default_rate_pct DESC;

-- 4) MULTI-TABLE: default rate by bureau history (JOIN loans + bureau)
WITH b AS (
    SELECT customer_id,
           MAX(days_overdue)                              AS worst_overdue,
           SUM(CASE WHEN credit_status = 'Active' THEN 1 ELSE 0 END) AS active_credits,
           SUM(credit_debt)                               AS total_debt
    FROM bureau GROUP BY customer_id
)
SELECT CASE WHEN b.worst_overdue IS NULL THEN 'No bureau record'
            WHEN b.worst_overdue = 0     THEN 'Never overdue'
            WHEN b.worst_overdue <= 30   THEN 'Overdue 1-30 days'
            ELSE 'Overdue 30+ days' END AS bureau_status,
       COUNT(*) AS loans,
       ROUND(100.0 * AVG(l."default"), 2) AS default_rate_pct
FROM loans l
LEFT JOIN b ON b.customer_id = l.customer_id
GROUP BY bureau_status
ORDER BY default_rate_pct DESC;

-- 5) MULTI-TABLE: previous refusals vs. default (JOIN loans + previous_applications)
WITH p AS (
    SELECT customer_id,
           SUM(CASE WHEN prev_status = 'Refused'  THEN 1 ELSE 0 END) AS refused,
           SUM(CASE WHEN prev_status = 'Approved' THEN 1 ELSE 0 END) AS approved
    FROM previous_applications GROUP BY customer_id
)
SELECT MIN(COALESCE(p.refused, 0), 3) AS previous_refusals_capped_at_3,
       COUNT(*) AS loans,
       ROUND(100.0 * AVG(l."default"), 2) AS default_rate_pct
FROM loans l
LEFT JOIN p ON p.customer_id = l.customer_id
GROUP BY previous_refusals_capped_at_3
ORDER BY previous_refusals_capped_at_3;

-- 6) CREDIT SCORE DECILES (NTILE): default rate and lift per decile
WITH scored AS (
    SELECT "default", loan_amount,
           NTILE(10) OVER (ORDER BY credit_score) AS decile    -- decile 1 = lowest scores
    FROM loans WHERE credit_score IS NOT NULL
)
SELECT decile, COUNT(*) AS loans,
       ROUND(100.0 * AVG("default"), 2) AS default_rate_pct,
       ROUND(AVG("default") / (SELECT AVG("default") FROM scored), 2) AS lift_vs_avg
FROM scored GROUP BY decile ORDER BY decile;

-- 7) DEBT-TO-INCOME BANDS
SELECT dti_band, COUNT(*) AS loans,
       ROUND(100.0 * AVG("default"), 2) AS default_rate_pct,
       ROUND(AVG(loan_amount), 0)       AS avg_loan
FROM loans
GROUP BY dti_band
ORDER BY MIN(dti);

-- 8) HIGHEST-RISK PROFILES: combined risk segments with at least 150 loans
SELECT age_band, score_band, dti_band, COUNT(*) AS loans,
       ROUND(100.0 * AVG("default"), 2) AS default_rate_pct,
       ROUND(SUM(loan_amount * "default") / 1e6, 1) AS defaulted_exposure_m
FROM loans
GROUP BY age_band, score_band, dti_band
HAVING COUNT(*) >= 150
ORDER BY default_rate_pct DESC
LIMIT 10;

-- 9) REGIONAL RISK RANKING
SELECT RANK() OVER (ORDER BY AVG("default") DESC) AS risk_rank,
       region, COUNT(*) AS loans,
       ROUND(100.0 * AVG("default"), 2) AS default_rate_pct,
       ROUND(SUM(loan_amount * "default") / 1e6, 1) AS defaulted_exposure_m
FROM loans GROUP BY region ORDER BY risk_rank;

-- 10) QUARTERLY TREND + CHANGE VS PREVIOUS QUARTER
WITH q AS (
    SELECT quarter, COUNT(*) AS loans, 100.0 * AVG("default") AS default_rate
    FROM loans GROUP BY quarter
)
SELECT quarter, loans, ROUND(default_rate, 2) AS default_rate_pct,
       ROUND(default_rate - LAG(default_rate) OVER (ORDER BY quarter), 2) AS change_pp
FROM q ORDER BY quarter;

-- 11) EXPOSURE CONCENTRATION: share of defaulted amount by loan-size quartile
WITH s AS (
    SELECT loan_amount, "default", NTILE(4) OVER (ORDER BY loan_amount) AS size_quartile FROM loans
)
SELECT size_quartile, COUNT(*) AS loans,
       ROUND(100.0 * AVG("default"), 2) AS default_rate_pct,
       ROUND(100.0 * SUM(loan_amount * "default") / SUM(SUM(loan_amount * "default")) OVER (), 2) AS pct_of_defaulted_amount
FROM s GROUP BY size_quartile ORDER BY size_quartile;

-- 12) HIGH-RISK WATCHLIST: current applicants with 3+ warning flags
SELECT loan_id, customer_id, credit_score, ROUND(dti, 2) AS dti, prev_refused, max_days_overdue,
       (CASE WHEN credit_score < 0.3 THEN 1 ELSE 0 END
      + CASE WHEN dti > 0.5 THEN 1 ELSE 0 END
      + CASE WHEN prev_refused >= 2 THEN 1 ELSE 0 END
      + CASE WHEN max_days_overdue > 30 THEN 1 ELSE 0 END) AS warning_flags
FROM loans
WHERE (CASE WHEN credit_score < 0.3 THEN 1 ELSE 0 END
     + CASE WHEN dti > 0.5 THEN 1 ELSE 0 END
     + CASE WHEN prev_refused >= 2 THEN 1 ELSE 0 END
     + CASE WHEN max_days_overdue > 30 THEN 1 ELSE 0 END) >= 3
ORDER BY warning_flags DESC, dti DESC
LIMIT 20;

-- 13) VIEW for reporting / BI tools
CREATE VIEW IF NOT EXISTS vw_loan_risk AS
SELECT loan_id, quarter, contract_type, education, income_type, region, age_band, score_band, dti_band,
       loan_amount, annual_income, "default", defaulted_amount, prev_refused, max_days_overdue
FROM loans;
