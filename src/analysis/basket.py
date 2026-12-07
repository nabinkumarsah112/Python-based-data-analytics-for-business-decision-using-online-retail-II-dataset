"""Market basket analysis (Chapter 7): FP-Growth on period A, validation on period B (H3)."""
from __future__ import annotations

import inspect
import textwrap

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mlxtend.frequent_patterns import association_rules, fpgrowth
from scipy import sparse

from src import config, db
from src.analysis import utils


def load_baskets() -> tuple[pd.DataFrame, dict]:
    df = db.query_df(
        """SELECT b.invoice, i.invoice_date, b.stock_code
           FROM analytics.v_baskets b JOIN analytics.v_invoices i USING (invoice)""")
    sizes = df.groupby("invoice")["stock_code"].transform("size")
    df = df[sizes >= 2].copy()
    names = db.query_df("SELECT stock_code, description FROM clean.product_names").set_index("stock_code")["description"].to_dict()
    return df, names


def to_matrix(df: pd.DataFrame, items: list[str] | None = None, all_invoices=None) -> pd.DataFrame:
    """Boolean invoice x product matrix (optionally restricted to the given products).

    all_invoices must list EVERY basket of the period, so that baskets without any of the selected products stay
    in the matrix as empty rows. Otherwise supports and lifts would be computed on too few baskets.
    """
    if items is not None:
        df = df[df["stock_code"].isin(items)]
    if all_invoices is None:
        inv_codes, inv_idx = np.unique(df["invoice"].to_numpy(), return_inverse=True)
    else:
        inv_codes = np.asarray(all_invoices)
        inv_idx = pd.Index(inv_codes).get_indexer(df["invoice"].to_numpy())
    item_codes, item_idx = np.unique(df["stock_code"].to_numpy(), return_inverse=True)
    m = sparse.csr_matrix((np.ones(len(df), dtype=np.int8), (inv_idx, item_idx)), shape=(len(inv_codes), len(item_codes)))
    m.data[:] = 1  # a product counted once per invoice
    return pd.DataFrame.sparse.from_spmatrix(m.astype(bool), index=inv_codes, columns=item_codes)


def frequent_items(df: pd.DataFrame, min_support: float) -> list[str]:
    n = df["invoice"].nunique()
    support = df.groupby("stock_code")["invoice"].nunique() / n
    return support[support >= min_support].index.tolist()


def mine_rules(a: pd.DataFrame, min_support: float) -> pd.DataFrame:
    items = frequent_items(a, min_support)
    mat = to_matrix(a, items, a["invoice"].unique()).sparse.to_dense().astype(bool)
    freq = fpgrowth(mat, min_support=min_support, use_colnames=True, max_len=config.BASKET_MAX_LEN)
    # single-item sets are kept: association_rules needs their support to compute confidence and lift
    if not (freq["itemsets"].apply(len) >= 2).any():
        return pd.DataFrame()
    kwargs = {"metric": "confidence", "min_threshold": config.BASKET_MIN_CONFIDENCE}
    if "num_itemsets" in inspect.signature(association_rules).parameters:
        kwargs["num_itemsets"] = len(mat)
    # restrict the (large) metric list to what the thesis uses
    rules = association_rules(freq, **kwargs)
    rules = rules[rules["lift"] >= config.BASKET_MIN_LIFT].copy()
    return rules


def dedupe_by_itemset(rules: pd.DataFrame) -> pd.DataFrame:
    """Keep one rule per item combination (the direction with the higher confidence)."""
    rules = rules.copy()
    rules["itemset"] = rules.apply(lambda r: frozenset(r["antecedents"]) | frozenset(r["consequents"]), axis=1)
    rules = rules.sort_values(["confidence", "lift"], ascending=False).drop_duplicates("itemset")
    return rules.sort_values(["lift", "support"], ascending=False).reset_index(drop=True)


def label(items, names: dict) -> str:
    return " + ".join(sorted((names.get(i) or i).title().replace("'S", "'s") for i in items))


def validate_rules(rules: pd.DataFrame, b: pd.DataFrame, min_support: float) -> pd.DataFrame:
    """Recompute support, confidence and lift of each rule on period B."""
    items = sorted({i for _, r in rules.iterrows() for i in (set(r["antecedents"]) | set(r["consequents"]))})
    mat = to_matrix(b, items, b["invoice"].unique()).sparse.to_dense().astype(bool)
    n = len(mat)
    cols = set(mat.columns)
    out = []
    for _, r in rules.iterrows():
        ant, con = list(r["antecedents"]), list(r["consequents"])
        if not set(ant + con) <= cols:
            out.append({"support_b": 0.0, "confidence_b": np.nan, "lift_b": np.nan, "consequent_support_b": np.nan, "valid": False})
            continue
        a_m = mat[ant].all(axis=1); c_m = mat[con].all(axis=1)
        s_a, s_c, s_ac = a_m.mean(), c_m.mean(), (a_m & c_m).mean()
        conf = s_ac / s_a if s_a > 0 else np.nan
        lift = conf / s_c if s_c > 0 and conf == conf else np.nan
        out.append({"support_b": s_ac, "confidence_b": conf, "lift_b": lift, "consequent_support_b": s_c,
                    "valid": bool(s_ac >= min_support and lift >= config.BASKET_MIN_LIFT)})
    return pd.concat([rules.reset_index(drop=True), pd.DataFrame(out)], axis=1)


def run() -> dict:
    utils.setup_style()
    df, names = load_baskets()
    a = df[df["invoice_date"] < config.BASKET_SPLIT]
    b = df[df["invoice_date"] >= config.BASKET_SPLIT]
    res: dict = {"baskets_period_a": int(a["invoice"].nunique()), "baskets_period_b": int(b["invoice"].nunique()),
                 "split_date": str(config.BASKET_SPLIT.date()), "min_confidence": config.BASKET_MIN_CONFIDENCE,
                 "min_lift": config.BASKET_MIN_LIFT, "max_itemset_length": config.BASKET_MAX_LEN}

    rules = pd.DataFrame(); used = None; trace = []
    for ms in config.BASKET_MIN_SUPPORT_STEPS:
        raw_rules = mine_rules(a, ms)
        rules = dedupe_by_itemset(raw_rules) if not raw_rules.empty else raw_rules
        trace.append({"min_support": ms, "frequent_items": len(frequent_items(a, ms)), "rules_lift_ge_threshold": int(len(rules))})
        used = ms
        if len(rules) >= config.BASKET_MIN_RULES:
            break
    res["support_search"] = trace
    res["min_support_used"] = used
    res["rules_found"] = int(len(rules))
    if rules.empty:
        res["h3"] = {"supported": False, "reason": "no rules with lift above the threshold"}
        utils.save_json(res, "basket"); return res

    rules["rule"] = [label(r["antecedents"], names) + "  →  " + label(r["consequents"], names) for _, r in rules.iterrows()]
    rules["antecedent_items"] = rules["antecedents"].apply(lambda s: ",".join(sorted(s)))
    rules["consequent_items"] = rules["consequents"].apply(lambda s: ",".join(sorted(s)))
    valid_all = validate_rules(rules, b, used)
    cols = ["rule", "antecedent_items", "consequent_items", "support", "confidence", "lift",
            "support_b", "confidence_b", "lift_b", "consequent_support_b", "valid"]
    top = valid_all.head(config.BASKET_TOP_N)
    utils.save_table(valid_all[cols].rename(columns={"support": "support_a", "confidence": "confidence_a", "lift": "lift_a"}), "basket_rules_all_validated")
    utils.save_table(top[cols].rename(columns={"support": "support_a", "confidence": "confidence_a", "lift": "lift_a"}), "basket_rules_top20_validated")

    n_valid_top = int(top["valid"].sum())
    res["h3"] = {
        "rules_with_lift_ge_threshold": int(len(rules)), "top_n": int(len(top)), "top_n_valid_in_period_b": n_valid_top,
        "share_top_n_valid": float(n_valid_top / len(top)),
        "all_rules_valid_share": float(valid_all["valid"].mean()),
        "median_lift_top_n_period_a": float(top["lift"].median()),
        "median_lift_top_n_period_b": float(top["lift_b"].median(skipna=True)),
        # supplementary, descriptive only (does not change the H3 decision): which half of the validity rule fails?
        "supplementary_top_n_lift_ge_threshold_in_b": int((top["lift_b"] >= config.BASKET_MIN_LIFT).sum()),
        "supplementary_top_n_support_ge_min_in_b": int((top["support_b"] >= used).sum()),
        "supported": bool(len(rules) > 0 and n_valid_top / len(top) > 0.5),
        "rule": "supported if rules with lift >= 1.2 exist and more than half of the top 20 remain valid in period B",
    }

    # --- decision inputs: how often would a suggestion fit a real later basket? ---
    vr = valid_all[valid_all["valid"]]
    if not vr.empty:
        items = sorted({i for _, r in vr.iterrows() for i in (set(r["antecedents"]) | set(r["consequents"]))})
        mat = to_matrix(b, items, b["invoice"].unique()).sparse.to_dense().astype(bool)
        has_opportunity = pd.Series(False, index=mat.index)
        for _, r in vr.iterrows():
            ant, con = list(r["antecedents"]), list(r["consequents"])
            has_opportunity |= mat[ant].all(axis=1) & ~mat[con].all(axis=1)
        res["decision_inputs"] = {
            "valid_rules": int(len(vr)),
            "baskets_with_open_suggestion_b": int(has_opportunity.sum()),
            "share_baskets_with_open_suggestion_b": float(has_opportunity.mean()),
            "mean_hit_rate_valid_rules_b": float(vr["confidence_b"].mean()),
            "mean_base_rate_consequent_b": float(vr["consequent_support_b"].mean()),
            "mean_lift_valid_rules_b": float(vr["lift_b"].mean()),
        }

    # --- figures ---------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6, 4))
    sc = ax.scatter(rules["support"], rules["confidence"], c=rules["lift"], cmap="viridis", s=18)
    plt.colorbar(sc, label="Lift"); ax.set_xlabel("Support (period A)"); ax.set_ylabel("Confidence")
    ax.set_title("Association rules in period A")
    utils.save_fig(fig, "fig_basket_support_confidence")

    fig, ax = plt.subplots(figsize=(5, 4.4))
    ax.scatter(top["lift"], top["lift_b"], color=utils.PALETTE[0])
    lim = float(np.nanmax([top["lift"].max(), top["lift_b"].max()])) * 1.05
    ax.plot([1, lim], [1, lim], "--", color="grey", label="Same lift in both periods")
    ax.axhline(config.BASKET_MIN_LIFT, color=utils.PALETTE[1], lw=0.8, label=f"Validity threshold ({config.BASKET_MIN_LIFT})")
    ax.set_xlabel("Lift in period A (mining)"); ax.set_ylabel("Lift in period B (validation)")
    ax.set_title("Do the top 20 rules hold in the later period?"); ax.legend()
    utils.save_fig(fig, "fig_basket_validation")

    fig, ax = plt.subplots(figsize=(8.5, 6.2))
    t10 = top.head(10).iloc[::-1]
    labels = [textwrap.fill(r, 46) for r in t10["rule"]]
    ax.barh(labels, t10["lift"], color=utils.PALETTE[2], label="Period A")
    ax.scatter(t10["lift_b"], labels, color=utils.PALETTE[1], zorder=3, label="Period B")
    ax.set_xlabel("Lift"); ax.set_title("Ten strongest rules by lift"); ax.legend()
    utils.save_fig(fig, "fig_basket_top_rules")

    utils.save_json(res, "basket")
    return res
