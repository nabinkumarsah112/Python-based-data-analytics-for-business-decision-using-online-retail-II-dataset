"""Run the complete workflow: pipeline (ETL + cleaning + validation) and all analysis modules.

    python run_all.py --init      # first run (creates the database objects)
    python run_all.py             # re-run everything on the data already loaded
    python run_all.py --skip-etl  # only re-run the analysis modules

Outputs: reports/tables (CSV), reports/figures (PNG), reports/results (JSON), and
reports/tables/hypothesis_summary.csv with the decision on every hypothesis.
"""
from __future__ import annotations

import argparse
import logging
import sys
import time

import pandas as pd

from src import config, pipeline
from src.analysis import basket, decisions, eda, forecasting, repeat_purchase, segmentation, sensitivity, utils

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("run_all")


def hypothesis_summary() -> pd.DataFrame:
    e, s, b = utils.load_json("eda")["h1"], utils.load_json("segmentation")["h2"], utils.load_json("basket")["h3"]
    f, r = utils.load_json("forecasting")["h4a"], utils.load_json("repeat_purchase")["h4b"]
    rows = [
        ("H1", "Top 20% of identified customers generate more than 50% of revenue",
         f"share {e['top20_share']:.3f}, 95% CI [{e['top20_ci95'][0]:.3f}, {e['top20_ci95'][1]:.3f}]", e["supported"]),
        ("H2", "Segments differ in later spend (Kruskal-Wallis)",
         f"H = {s['kruskal_h']:.1f}, p {"< 0.001" if s["p_value"] < 0.001 else "= " + format(s["p_value"], ".3f")}, epsilon^2 = {s['epsilon_squared']:.3f}", s["supported"]),
        ("H3", "Rules with lift >= 1.2 exist and more than half of the top 20 stay valid",
         f"{b['top_n_valid_in_period_b']} of {b['top_n']} valid ({b['share_top_n_valid']:.0%})", b["supported"]),
        ("H4a", "Selected forecasting model beats seasonal naive (4-week RMSE, Diebold-Mariano)",
         f"RMSE {f['rmse_change_pct']:+.1f}% vs baseline, p = {f['p_two_sided']:.3f}", f["supported"]),
        ("H4b", "AUC >= 0.70 and gain over recency-only baseline",
         f"AUC {r['auc_best']:.3f} [{r['auc_best_ci95'][0]:.3f}, {r['auc_best_ci95'][1]:.3f}]; "
         f"gain {r['auc_difference_vs_recency']:+.3f} [{r['auc_difference_ci95'][0]:+.3f}, {r['auc_difference_ci95'][1]:+.3f}]", r["supported"]),
    ]
    df = pd.DataFrame(rows, columns=["hypothesis", "statement", "result", "supported"])
    utils.save_table(df, "hypothesis_summary")
    return df


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", action="store_true", help="create schemas and load the workbook first")
    ap.add_argument("--skip-etl", action="store_true", help="skip the pipeline, run only the analysis modules")
    args = ap.parse_args(argv)
    t0 = time.time()

    if not args.skip_etl:
        code = pipeline.main(["--init"] if args.init else [])
        if code != 0:
            return code

    for name, module in [("exploratory analysis", eda), ("segmentation", segmentation), ("basket analysis", basket),
                         ("forecasting", forecasting), ("sensitivity (reversed orders)", sensitivity),
                         ("repeat purchase", repeat_purchase), ("decisions", decisions)]:
        t = time.time()
        log.info("Running %s", name)
        module.run()
        log.info("  done in %.0f s", time.time() - t)

    summary = hypothesis_summary()
    log.info("\n%s", summary.to_string(index=False))
    log.info("All done in %.0f s. Outputs are in %s", time.time() - t0, config.REPORTS_DIR)
    return 0


if __name__ == "__main__":
    sys.exit(main())
