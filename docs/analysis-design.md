# Analysis design (Chapter 3, Section 3.5 to 3.7)

All dates are defined in `src/config.py`.

| Module | Build / training | Evaluation |
|---|---|---|
| Exploratory (H1) | whole period | descriptive; bootstrap interval for the top-20% share |
| Segmentation (H2) | customers with a purchase before 5 Sep 2011 | spend in the next 91 days (5 Sep - 4 Dec 2011) |
| Basket analysis (H3) | invoices before 1 Dec 2010 | invoices from 1 Dec 2010 |
| Forecasting (H4a) | tuning on weeks 1-78; refit at each origin | rolling origin, weeks 79-104, horizon 4 weeks |
| Repeat purchase (H4b) | cut-off 6 Jun 2011, label 6 Jun - 4 Sep 2011 | cut-off 5 Sep 2011, label 5 Sep - 4 Dec 2011 |

## Decision rules (fixed before the evaluation)

* **H1** supported if the top-20% revenue share and the lower bound of its 95% bootstrap interval both exceed 0.50.
* **H2** supported if the Kruskal-Wallis test on later spend has p < 0.05.
* **H3** supported if rules with lift >= 1.2 exist and more than half of the top 20 rules (by lift, one rule per
  item combination) remain valid in period B (same minimum support, lift >= 1.2).
* **H4a** supported if the model selected on weeks 1-78 has a lower 4-week-ahead RMSE than seasonal naive and the
  two-sided Diebold-Mariano p-value is below 0.05.
* **H4b** supported if the AUC of the best model (chosen by cross-validation on the training cut-off) is >= 0.70
  and the 95% bootstrap interval of its AUC gain over the recency-only baseline lies above zero.

## Implementation choices not stated elsewhere

* Number of segments: highest silhouette among k >= 3 (k = 2 is computed but cannot support differentiated actions).
* Basket analysis: maximum itemset length 3, minimum confidence 0.3, minimum support 1% (lowered stepwise only if
  fewer than 20 rules were found).
* Forecasting regression: trend-free and trend variants are compared on weeks 1-78 only; Holt-Winters is fitted to
  daily revenue with a weekly cycle (additive) and summed to weeks. A weekly model with an annual cycle cannot be
  fitted because the library needs two full cycles (104 weeks), which no test origin reaches.
* Repeat purchase: logistic regression (C tuned) and random forest (depth and leaf size tuned) by stratified
  5-fold cross-validation on the training cut-off; the test cut-off is scored once.
* Sensitivity (`src/analysis/sensitivity.py`): invoices whose every line is reversed by a cancellation within one day
  (same customer, product and quantity) are removed from the daily and weekly series, and the forecast comparison
  is repeated with the model variants selected in the primary run. The primary result is not changed.
