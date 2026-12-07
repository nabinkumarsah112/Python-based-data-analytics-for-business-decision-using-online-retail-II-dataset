# Cleaning rules (Chapter 4)

Rules run in this order on `staging.lines`. A rule only touches lines that no earlier rule has claimed, so each
raw line ends in exactly one place. After every rule the remaining lines, invoices, customers and line value are
written to `audit.cleaning_log`.

| # | Reason code | Rule | Destination |
|---|---|---|---|
| 1 | `SHEET_OVERLAP_DUPLICATE` | Second-sheet lines dated on or before the last date of the first sheet (1-9 Dec 2010). A validation check proves each has an identical twin in the first sheet. | quarantine |
| 2 | `EXACT_DUPLICATE` | Lines identical in all eight source columns to an earlier line; the first occurrence is kept. | quarantine |
| 3 | `NONPOSITIVE_PRICE` | Unit price of zero or less (free items, adjustments, bad-debt entries). | quarantine |
| 4 | `NON_PRODUCT_CODE` | Stock codes that are not merchandise: POST, DOT, M, C2, D, S, B, CRUK, ADJUST, ADJUST2, AMAZONFEE, BANK CHARGES, TEST*, gift vouchers. Regex in `src/config.py`. | quarantine |
| 5 | `CANCELLATION` | Invoice number starting with C. Kept for return analysis. | `clean.return_lines` |
| 6 | `NONPOSITIVE_QUANTITY` | Remaining lines with zero or negative quantity on non-cancellation invoices. | quarantine |

Not removed, only flagged in the analysis: lines without a customer ID (kept for product and revenue analysis,
excluded from customer-level analysis) and the partial last day (9 Dec 2011, excluded from the study window).

## Assumptions to state in the thesis

* Exact duplicates are treated as double entries. A legitimately repeated identical line on one invoice would also
  be removed; the effect is quantified in the cleaning log (rule 2).
* The non-product code list is explicit (see the regex), not inferred. Products with non-numeric codes such as
  `DCGS*`, `PADS` and `SP1002` are real merchandise and are kept.
* Rule 6 removes no lines in this dataset, because every non-cancellation line with a non-positive quantity already
  has a zero price and is removed by rule 3. The rule stays in the pipeline as a safeguard.
