-- Analytical layer: views and functions built on the clean tables.
-- Study window tokens ({{analysis_start}} etc.) are filled in from src/config.py.

CREATE OR REPLACE VIEW analytics.v_sales AS
SELECT *
FROM clean.sales_lines
WHERE invoice_date >= TIMESTAMP '{{analysis_start}}'
  AND invoice_date <  TIMESTAMP '{{analysis_end}}';

-- One row per calendar day, including days without trading (revenue 0).
CREATE OR REPLACE VIEW analytics.v_daily_revenue AS
SELECT g.d::date                                   AS day,
       COALESCE(SUM(s.line_revenue), 0)::numeric(18,2) AS sales_revenue,
       COUNT(DISTINCT s.invoice)                   AS invoices,
       COUNT(DISTINCT s.customer_id)               AS customers
FROM generate_series(DATE '{{analysis_start}}', DATE '{{analysis_end}}' - 1, INTERVAL '1 day') AS g(d)
LEFT JOIN analytics.v_sales s
       ON s.invoice_date >= g.d AND s.invoice_date < g.d + INTERVAL '1 day'
GROUP BY g.d
ORDER BY g.d;

-- Complete Monday-Sunday weeks only (weeks 1..N_WEEKS from the week origin).
CREATE OR REPLACE VIEW analytics.v_weekly_revenue AS
SELECT ((day - DATE '{{week_origin}}') / 7 + 1)::int                  AS week_no,
       (DATE '{{week_origin}}' + ((day - DATE '{{week_origin}}') / 7) * 7) AS week_start,
       SUM(sales_revenue)::numeric(18,2)                               AS sales_revenue,
       SUM(invoices)::int                                              AS invoices,
       COUNT(*) FILTER (WHERE sales_revenue > 0)::int                  AS trading_days
FROM analytics.v_daily_revenue
WHERE day >= DATE '{{week_origin}}'
  AND day <  DATE '{{week_origin}}' + {{n_weeks}} * 7
GROUP BY 1, 2
ORDER BY 1;

CREATE OR REPLACE VIEW analytics.v_invoices AS
SELECT invoice,
       MIN(invoice_date)                AS invoice_date,
       MAX(customer_id)                 AS customer_id,
       MAX(country)                     AS country,
       COUNT(DISTINCT stock_code)       AS n_products,
       SUM(quantity)                    AS units,
       SUM(line_revenue)::numeric(18,2) AS invoice_value
FROM analytics.v_sales
GROUP BY invoice;

CREATE OR REPLACE VIEW analytics.v_baskets AS
SELECT DISTINCT invoice, stock_code
FROM analytics.v_sales;

-- Customer features computed only from data before the cut-off (no leakage).
CREATE OR REPLACE FUNCTION analytics.fn_customer_features(cutoff timestamp)
RETURNS TABLE (
    customer_id        integer,
    recency_days       integer,
    frequency          integer,
    monetary           numeric,
    tenure_days        integer,
    purchases_last_90d integer,
    avg_basket_value   numeric,
    avg_basket_items   numeric,
    return_rate        numeric,
    n_products         integer,
    is_uk              integer
)
LANGUAGE sql STABLE AS $fn$
WITH inv AS (
    SELECT s.customer_id AS cid, s.invoice,
           MIN(s.invoice_date)            AS inv_date,
           SUM(s.line_revenue)            AS inv_value,
           COUNT(DISTINCT s.stock_code)   AS items
    FROM clean.sales_lines s
    WHERE s.customer_id IS NOT NULL AND s.invoice_date < cutoff
    GROUP BY s.customer_id, s.invoice
), rets AS (
    SELECT r.customer_id AS cid, SUM(ABS(r.line_revenue)) AS ret_value
    FROM clean.return_lines r
    WHERE r.customer_id IS NOT NULL AND r.invoice_date < cutoff
    GROUP BY r.customer_id
), prod AS (
    SELECT s.customer_id AS cid,
           COUNT(DISTINCT s.stock_code) AS n_products,
           MAX((s.country = 'United Kingdom')::int) AS is_uk
    FROM clean.sales_lines s
    WHERE s.customer_id IS NOT NULL AND s.invoice_date < cutoff
    GROUP BY s.customer_id
)
SELECT i.cid,
       (cutoff::date - MAX(i.inv_date)::date)::integer,
       COUNT(*)::integer,
       SUM(i.inv_value),
       (cutoff::date - MIN(i.inv_date)::date)::integer,
       (COUNT(*) FILTER (WHERE i.inv_date >= cutoff - INTERVAL '90 days'))::integer,
       AVG(i.inv_value),
       AVG(i.items),
       COALESCE(MAX(r.ret_value), 0) / NULLIF(SUM(i.inv_value), 0),
       MAX(p.n_products)::integer,
       MAX(p.is_uk)::integer
FROM inv i
LEFT JOIN rets r ON r.cid = i.cid
JOIN prod p      ON p.cid = i.cid
GROUP BY i.cid
$fn$;

-- Spend of identified customers in the window [cutoff, cutoff + days).
CREATE OR REPLACE FUNCTION analytics.fn_window_spend(cutoff timestamp, days integer)
RETURNS TABLE (customer_id integer, window_spend numeric, window_invoices integer)
LANGUAGE sql STABLE AS $fn$
SELECT s.customer_id, SUM(s.line_revenue), COUNT(DISTINCT s.invoice)::integer
FROM clean.sales_lines s
WHERE s.customer_id IS NOT NULL
  AND s.invoice_date >= cutoff
  AND s.invoice_date <  cutoff + make_interval(days => days)
GROUP BY s.customer_id
$fn$;
