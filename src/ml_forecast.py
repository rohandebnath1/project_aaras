"""
STEP 3b: DEMAND FORECASTING  (supervised machine learning, regression)

QUESTION WE ANSWER
    "How many units of each product will we sell in the next 4 weeks,
     and how much stock should we hold to avoid running out?"

APPROACH: ONE "global" model for ALL products
    Single products sell few units per week (lots of zeros), so a separate model per
    product would have too little data. Instead we stack every (product, week) pair
    into one big table and train a single model on it.

    For each product and each week W ("origin"):
      FEATURES = units sold in the last 1, 4, 8, 13, 26 weeks, product price,
                 product age, and the calendar week of the period being forecast
      TARGET   = units sold in the NEXT 4 weeks (W+1 ... W+4)

    Model: HistGradientBoostingRegressor with loss="poisson". Poisson loss is made for
    COUNT data (0, 1, 2, ... units): it never predicts negative sales.

HOW WE JUDGE IT (baselines matter!)
    A fancy model is only useful if it beats simple rules:
      * "Naive"      : next 4 weeks = the last 4 weeks.
      * "13-wk avg"  : next 4 weeks = average weekly sales of the last 13 weeks x 4.
    Metrics: MAE (average error in units) and WAPE = total absolute error / total sales
    (lower is better; 0.30 means the forecast is off by 30% of sales on average).

CHAMPION RULE
    The restock plan uses whichever method had the lowest WAPE on the held-out test weeks.
    If the ML model wins, it is used; if a simple baseline wins, THAT is used. (On very
    regular demand a plain average is genuinely hard to beat, and that is a valid result.)

FROM FORECAST TO DECISION (inventory theory)
    safety_stock   = Z x (std of weekly demand) x sqrt(lead time in weeks)
    order_up_to    = forecast for the lead time + safety stock
    Z = 1.65 gives a 95% chance of not running out. This table is the "restock_plan".

OUTPUTS: table 'restock_plan', outputs/restock_plan.csv, outputs/forecast_metrics.csv,
         figures/forecast_*.png
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sqlalchemy import create_engine
from sklearn.ensemble import HistGradientBoostingRegressor

from config import (DB_URL, FIG_DIR, FORECAST_HORIZON_WEEKS as H, OUT_DIR,
                    RANDOM_STATE, SERVICE_Z)

WINDOWS = sorted({1, 4, 8, 13, 26, H})   # "units sold in the last w weeks" features
TEST_WEEKS = 26                          # the newest 26 origin weeks are the test set


def weekly_units(tx: pd.DataFrame) -> pd.DataFrame:
    """Table: one row per week, one column per product, value = units sold."""
    tx = tx.copy()
    tx["week"] = tx["invoice_date"].dt.to_period("W-SUN").dt.start_time   # weeks Mon-Sun
    # Drop the first/last week if the data does not cover it fully (would look like a dip).
    if tx["invoice_date"].min().dayofweek != 0:
        tx = tx[tx["week"] > tx["week"].min()]
    if tx["invoice_date"].max().dayofweek != 6:
        tx = tx[tx["week"] < tx["week"].max()]
    w = tx.pivot_table(index="week", columns="product_id", values="quantity",
                       aggfunc="sum", fill_value=0)
    return w.reindex(pd.date_range(w.index.min(), w.index.max(), freq="7D"), fill_value=0)


def build_table(weekly: pd.DataFrame, price: pd.Series) -> pd.DataFrame:
    parts = {f"units_last_{w}w": weekly.rolling(w, min_periods=1).sum() for w in WINDOWS}
    # TARGET: units in the next H weeks. (Reverse time, rolling sum, reverse back, shift.)
    target = weekly.iloc[::-1].rolling(H).sum().iloc[::-1].shift(-1)
    sold_before = weekly.cumsum() > 0                       # has the product started selling?
    parts["age_weeks"] = sold_before.cumsum()               # weeks since first sale
    parts["target"] = target
    parts["sold_before"] = sold_before
    df = pd.concat({k: v.stack() for k, v in parts.items()}, axis=1)
    df.index.names = ["week", "product_id"]
    df = df.reset_index()
    df["avg_price"] = df["product_id"].map(price)
    # Seasonality: calendar week of the middle of the forecast period.
    df["week_of_year"] = (df["week"] + pd.Timedelta(weeks=H // 2 + 1)).dt.isocalendar().week.astype(int)
    df = df[df["sold_before"].astype(bool)].drop(columns="sold_before")
    return df


def main():
    engine = create_engine(DB_URL)
    tx = pd.read_sql("SELECT invoice_date, product_id, quantity, unit_price FROM transactions",
                     engine, parse_dates=["invoice_date"])
    names = pd.read_sql("SELECT product_id, product_name FROM products", engine).set_index("product_id")["product_name"]
    price = tx.groupby("product_id")["unit_price"].mean()

    weekly = weekly_units(tx)
    df = build_table(weekly, price)
    FEATURES = [f"units_last_{w}w" for w in WINDOWS] + ["age_weeks", "avg_price", "week_of_year"]

    labelled = df.dropna(subset=["target"])
    origins = np.sort(labelled["week"].unique())
    if len(origins) < TEST_WEEKS + H + 20:
        raise SystemExit("Not enough weekly history for forecasting (need ~ 1 year of data).")
    test_start = origins[-TEST_WEEKS]
    # Time split + purge: training targets must end before the test period starts.
    train = labelled[labelled["week"] <= test_start - np.timedelta64(7 * H, "D")]
    test = labelled[labelled["week"] >= test_start].copy()
    print(f"Products: {weekly.shape[1]}  Weeks: {weekly.shape[0]}  "
          f"Training rows: {len(train):,}  Test rows: {len(test):,}")

    model = HistGradientBoostingRegressor(
        loss="poisson", max_depth=5, learning_rate=0.05, max_iter=300,
        min_samples_leaf=20, early_stopping=False, random_state=RANDOM_STATE)
    model.fit(train[FEATURES], train["target"])

    test["pred_model"] = model.predict(test[FEATURES])
    test["pred_naive"] = test[f"units_last_{H}w"]
    test["pred_avg13"] = test["units_last_13w"] / 13 * H

    rows = []
    for label, col in [("Naive (last 4 wks)", "pred_naive"), ("13-week average", "pred_avg13"),
                       ("Gradient Boosting", "pred_model")]:
        err = (test[col] - test["target"]).abs()
        rows.append({"model": label, "MAE_units": err.mean(), "WAPE": err.sum() / max(test["target"].sum(), 1e-9)})
    metrics = pd.DataFrame(rows).round(3)
    print("\n", metrics.to_string(index=False))
    metrics.to_csv(OUT_DIR / "forecast_metrics.csv", index=False)
    champion = metrics.sort_values("WAPE").iloc[0]["model"]
    print(f"\nChampion method (lowest WAPE on test weeks): {champion}")
    if champion != "Gradient Boosting":
        print("NOTE: a simple baseline beat the ML model, so the baseline is used for the restock "
              "plan. Report this honestly: it means demand has no extra pattern the model can learn "
              "(typical for random dummy data or very stable demand).")
    if metrics["WAPE"].min() > 0.8:
        print("NOTE: errors are large because each product sells only a few units per week "
              "(sparse demand). Real best-selling products are much easier to forecast.")

    # Figure: total units, actual vs forecast, summed over all products per origin week.
    agg = test.groupby("week")[["target", "pred_naive", "pred_model"]].sum()
    ax = agg.plot(figsize=(9, 4))
    ax.set_title(f"Next-{H}-week demand, all products (test period)")
    ax.set_ylabel("Units")
    ax.legend(["Actual", "Naive baseline", "Gradient Boosting"])
    plt.tight_layout()
    plt.savefig(FIG_DIR / "forecast_test_total.png", dpi=150)
    plt.close()

    # ---- Final forecast from the most recent week, for products that still sell ----
    last = df[df["week"] == weekly.index.max()].set_index("product_id")
    model.fit(labelled[FEATURES], labelled["target"])               # retrain on everything
    ml_forecast = model.predict(last[FEATURES])
    last["forecast_units"] = {"Gradient Boosting": ml_forecast,
                              "Naive (last 4 wks)": last[f"units_last_{H}w"].to_numpy(),
                              "13-week average": (last["units_last_13w"] / 13 * H).to_numpy()}[champion]
    recent_std = weekly.tail(26).std()                               # weekly demand variability
    plan = pd.DataFrame({
        "product_name": names.reindex(last.index),
        "avg_price": last["avg_price"].round(2),
        f"units_last_{H}w": last[f"units_last_{H}w"],
        "forecast_units": last["forecast_units"].round(1),
        "method": champion,
    })
    plan = plan[last["units_last_26w"] > 0]                          # active products only
    plan["trend"] = np.select(
        [plan["forecast_units"] > 1.2 * plan[f"units_last_{H}w"],
         plan["forecast_units"] < 0.8 * plan[f"units_last_{H}w"]],
        ["Increasing", "Decreasing"], default="Stable")
    plan["safety_stock"] = np.ceil(SERVICE_Z * recent_std.reindex(plan.index) * np.sqrt(H)).astype(int)
    plan["order_up_to_level"] = np.ceil(plan["forecast_units"] + plan["safety_stock"]).astype(int)
    plan["forecast_revenue"] = (plan["forecast_units"] * plan["avg_price"]).round(2)
    plan = plan.sort_values("forecast_revenue", ascending=False).reset_index()

    plan.to_sql("restock_plan", engine, if_exists="replace", index=False)
    plan.to_csv(OUT_DIR / "restock_plan.csv", index=False)

    top = plan.head(10).iloc[::-1]
    ax = top.plot.barh(x="product_name", y=["units_last_%dw" % H, "forecast_units"], figsize=(8, 5))
    ax.set_title(f"Top 10 products by forecast revenue: last {H} weeks vs next {H} weeks")
    ax.set_xlabel("Units")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "forecast_top_products.png", dpi=150)
    plt.close()
    print(plan.head(8).to_string(index=False))
    print("\nSaved table 'restock_plan' and outputs/restock_plan.csv")


if __name__ == "__main__":
    main()
