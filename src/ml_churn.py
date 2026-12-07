"""
STEP 3a: CHURN PREDICTION  (supervised machine learning)

QUESTION WE ANSWER
    "Which customers are likely to STOP buying in the next 90 days?"
    -> the business can then send them an offer BEFORE they leave.

HOW SUPERVISED ML WORKS (read this once, it is the core idea)
    1. Pick a past date (a "snapshot"/cutoff), e.g. 1 March 2024.
    2. FEATURES: describe each customer using ONLY data before that date
       (days since last order, number of orders, money spent, ...).
    3. LABEL: look at what happened AFTER that date: did the customer order
       within the next 90 days?  no order -> churned = 1, otherwise 0.
    4. Repeat for many cutoff dates to get lots of (features -> label) examples.
    5. TRAIN a model on the older examples, TEST it on the newest examples it has
       never seen. If it predicts the test labels well, it has learned real patterns.
    6. Finally, compute features for "today" and let the model predict the future.

IMPORTANT ML RULES USED HERE
    * Split by TIME, not randomly (we must not train on the future to predict the past).
    * Features never look past the cutoff (otherwise "data leakage" = fake accuracy).
    * Training cutoffs are kept >= 90 days before the test cutoffs, so no training label
      peeks into the test period ("purging").

MODELS
    * Logistic Regression  - simple baseline.
    * Gradient Boosting    - a more powerful tree model (sklearn HistGradientBoosting).
    Both run on a normal CPU in seconds. NO GPU / PyTorch needed: for table-shaped
    data like this, tree models are as good as or better than deep learning.

METRICS
    * ROC-AUC: 0.5 = random guessing, 1.0 = perfect. (0.7-0.85 is good in real retail.)
    * Lift@20%: among the 20% of customers the model flags as riskiest, how many times
      more churners are there than average? (2.0 = twice as many as picking at random.)

OUTPUTS: table 'churn_scores' in the database, outputs/churn_*.csv, figures/churn_*.png
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sqlalchemy import create_engine
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import (CHURN_HORIZON_DAYS, DB_URL, FIG_DIR, OUT_DIR,
                    RANDOM_STATE, TOP_RISK_SHARE)

HORIZON = pd.Timedelta(days=CHURN_HORIZON_DAYS)
STEP_DAYS = 30            # one snapshot every 30 days
MIN_HISTORY_DAYS = 180    # first snapshot needs this much history before it
N_TEST_SNAPSHOTS = 3      # the newest 3 snapshots are the test set

FEATURES = ["recency", "frequency", "monetary", "avg_order_value", "avg_items",
            "tenure", "avg_gap", "overdue_ratio",
            "orders_last_30d", "orders_last_90d", "orders_last_180d"]


def load_orders(engine) -> pd.DataFrame:
    """One row per ORDER (invoice) instead of one row per product line."""
    tx = pd.read_sql("SELECT invoice_no, invoice_date, customer_id, quantity, line_total "
                     "FROM transactions", engine, parse_dates=["invoice_date"])
    return (tx.groupby(["invoice_no", "customer_id"], as_index=False)
              .agg(order_date=("invoice_date", "min"),
                   order_value=("line_total", "sum"),
                   items=("quantity", "sum")))


def snapshot_features(orders: pd.DataFrame, cutoff: pd.Timestamp, with_label: bool) -> pd.DataFrame:
    """Describe every customer as of `cutoff`, using ONLY orders before it."""
    past = orders[orders["order_date"] < cutoff]
    f = past.groupby("customer_id").agg(
        last_order=("order_date", "max"), first_order=("order_date", "min"),
        frequency=("order_value", "size"), monetary=("order_value", "sum"),
        avg_items=("items", "mean"))
    f["recency"] = (cutoff - f["last_order"]).dt.days          # days since last order
    f["tenure"] = (cutoff - f["first_order"]).dt.days          # days since first order
    f["avg_order_value"] = f["monetary"] / f["frequency"]
    f["avg_gap"] = f["tenure"] / f["frequency"]                # typical days between orders
    # "Overdue ratio": how long since the last order compared with the customer's OWN
    # normal rhythm. A weekly buyer silent for 30 days is a bigger alarm than a
    # yearly buyer silent for 30 days.
    f["overdue_ratio"] = f["recency"] / (f["avg_gap"] + 1)
    for days in (30, 90, 180):                                  # recent activity trend
        recent = past[past["order_date"] >= cutoff - pd.Timedelta(days=days)]
        f[f"orders_last_{days}d"] = recent.groupby("customer_id").size()
    f[["orders_last_30d", "orders_last_90d", "orders_last_180d"]] = \
        f[["orders_last_30d", "orders_last_90d", "orders_last_180d"]].fillna(0)

    if with_label:
        future = orders[(orders["order_date"] >= cutoff) & (orders["order_date"] < cutoff + HORIZON)]
        f["churned"] = (~f.index.isin(future["customer_id"].unique())).astype(int)
    f["cutoff"] = cutoff
    return f.drop(columns=["last_order", "first_order"])


def build_dataset(orders: pd.DataFrame):
    first, last = orders["order_date"].min().normalize(), orders["order_date"].max()
    cutoffs = pd.date_range(first + pd.Timedelta(days=MIN_HISTORY_DAYS),
                            last - HORIZON, freq=f"{STEP_DAYS}D")
    if len(cutoffs) < N_TEST_SNAPSHOTS + 2:
        raise SystemExit("Not enough history for churn modelling (need roughly > 1 year of data).")
    data = pd.concat([snapshot_features(orders, c, True) for c in cutoffs]).reset_index()
    test_cutoffs = cutoffs[-N_TEST_SNAPSHOTS:]
    train_cutoffs = cutoffs[cutoffs <= test_cutoffs[0] - HORIZON]      # purge overlap
    train = data[data["cutoff"].isin(train_cutoffs)]
    test = data[data["cutoff"].isin(test_cutoffs)]
    return data, train, test


def lift_at_top(y_true, prob, share=TOP_RISK_SHARE) -> float:
    """Churn rate among the riskiest `share` of customers / overall churn rate."""
    k = max(1, int(len(prob) * share))
    top = np.argsort(-prob)[:k]
    return float(y_true[top].mean() / max(y_true.mean(), 1e-9))


def main():
    engine = create_engine(DB_URL)
    orders = load_orders(engine)
    data, train, test = build_dataset(orders)
    print(f"Training examples: {len(train):,}   Test examples: {len(test):,}   "
          f"Churn rate (test): {test['churned'].mean():.1%}")

    models = {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "Gradient Boosting": HistGradientBoostingClassifier(
            max_depth=4, learning_rate=0.05, max_iter=200, l2_regularization=1.0,
            early_stopping=False, random_state=RANDOM_STATE),
    }
    Xtr, ytr = train[FEATURES], train["churned"].to_numpy()
    Xte, yte = test[FEATURES], test["churned"].to_numpy()

    rows, fitted = [], {}
    for name, model in models.items():
        model.fit(Xtr, ytr)
        p = model.predict_proba(Xte)[:, 1]
        fitted[name] = model
        rows.append({"model": name,
                     "roc_auc": roc_auc_score(yte, p),
                     "avg_precision": average_precision_score(yte, p),
                     f"lift@{int(TOP_RISK_SHARE*100)}%": lift_at_top(yte, p)})
    metrics = pd.DataFrame(rows).round(3)
    print("\n", metrics.to_string(index=False))
    metrics.to_csv(OUT_DIR / "churn_metrics.csv", index=False)

    best_name = metrics.sort_values("roc_auc", ascending=False).iloc[0]["model"]
    best_auc = metrics["roc_auc"].max()
    print(f"\nBest model: {best_name} (ROC-AUC {best_auc:.3f})")
    if best_auc < 0.6:
        print("NOTE: AUC close to 0.5 = the model finds almost no pattern. That is NORMAL for "
              "randomly generated dummy data (every customer behaves the same). Run on real "
              "Kaggle data for meaningful results.")

    # Which features matter? Shuffle one feature at a time and see how much accuracy drops.
    imp = permutation_importance(fitted[best_name], Xte, yte, scoring="roc_auc",
                                 n_repeats=5, random_state=RANDOM_STATE)
    imp = pd.Series(imp.importances_mean, index=FEATURES).sort_values()
    ax = imp.plot.barh(figsize=(7, 4.5))
    ax.set_title(f"Churn model: feature importance ({best_name})")
    ax.set_xlabel("Drop in ROC-AUC when the feature is shuffled")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "churn_feature_importance.png", dpi=150)
    plt.close()

    # ---- Final step: retrain on ALL labelled data, then score customers "today" ----
    final = models[best_name].fit(data[FEATURES], data["churned"])
    asof = orders["order_date"].max() + pd.Timedelta(days=1)
    now = snapshot_features(orders, asof, with_label=False)
    now["churn_probability"] = final.predict_proba(now[FEATURES])[:, 1].round(4)

    # Probabilities from a small dataset are not perfectly calibrated, so we rank customers
    # and flag the top X% as High risk. (Matches a limited marketing budget.)
    rank_share = now["churn_probability"].rank(ascending=False, pct=True)
    now["risk_band"] = np.select([rank_share <= TOP_RISK_SHARE, rank_share <= 0.5],
                                 ["High", "Medium"], default="Low")
    scores = now.reset_index()[["customer_id", "churn_probability", "risk_band"]]
    scores.to_sql("churn_scores", engine, if_exists="replace", index=False)
    scores.sort_values("churn_probability", ascending=False).to_csv(OUT_DIR / "churn_scores.csv", index=False)
    print(scores["risk_band"].value_counts().to_string())
    print("Saved table 'churn_scores' and outputs/churn_*.csv")


if __name__ == "__main__":
    main()
