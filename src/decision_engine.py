"""
STEP 4: DECISION SUPPORT ENGINE  (turns model outputs into business actions)

Machine-learning models only give NUMBERS (a churn probability, a demand forecast).
A Decision Support System (DSS) converts the numbers into clear ACTIONS a manager can
follow. This script combines the earlier steps:

    customer_segments  (step 2: who is the customer?)
    churn_scores       (step 3a: will they leave?)
    recommendations    (step 3c: what to offer?)
    restock_plan       (step 3b: how much stock to hold?)

CUSTOMER DECISIONS
    1. revenue_at_risk = churn probability x expected spend in the next 90 days
       (expected spend = what the customer spent in the last 365 days, scaled to 90 days).
       This ranks customers by MONEY we could lose, not just by probability.
    2. A transparent IF-THEN rule picks the action from risk band + segment
       (easy to explain to examiners and managers, unlike a black box).
    3. Marketing can only contact a limited number of customers (budget), so the
       `contact_now` flag marks the customers with the highest revenue at risk.

PRODUCT DECISIONS
    The restock plan (order-up-to levels) is printed as a short management report.

OUTPUTS: table 'customer_actions', outputs/customer_actions.csv,
         outputs/management_summary.txt
"""
import numpy as np
import pandas as pd
from sqlalchemy import create_engine

from config import CHURN_HORIZON_DAYS, CONTACT_BUDGET_SHARE, DB_URL, OUT_DIR

HIGH_VALUE_SEGMENTS = {"Champions", "Loyal"}


def choose_action(row) -> str:
    """Simple, explainable business rules."""
    valuable = row["segment"] in HIGH_VALUE_SEGMENTS
    if row["risk_band"] == "High" and valuable:
        return "PRIORITY win-back: personal offer / call from account manager"
    if row["risk_band"] == "High":
        return "Win-back email with discount coupon"
    if row["risk_band"] == "Medium" and valuable:
        return "Loyalty reward / early access to new products"
    if row["segment"] == "Champions":
        return "Reward + ask for review or referral"
    if row["segment"] == "Low Value":
        return "Cross-sell email with recommended products"
    return "Regular newsletter with recommended products"


def main():
    engine = create_engine(DB_URL)
    seg = pd.read_sql("SELECT customer_id, segment, recency, frequency, monetary FROM customer_segments", engine)
    churn = pd.read_sql("SELECT * FROM churn_scores", engine)
    recs = pd.read_sql("SELECT * FROM recommendations WHERE rank <= 2", engine)
    tx = pd.read_sql("SELECT customer_id, invoice_date, line_total FROM transactions",
                     engine, parse_dates=["invoice_date"])

    # Spend in the last 365 days (the customer's recent "value").
    asof = tx["invoice_date"].max()
    spend_365 = (tx[tx["invoice_date"] > asof - pd.Timedelta(days=365)]
                 .groupby("customer_id")["line_total"].sum().rename("spend_last_365d"))

    df = seg.merge(churn, on="customer_id").merge(spend_365, on="customer_id", how="left")
    df["spend_last_365d"] = df["spend_last_365d"].fillna(0)
    df["expected_spend_next_period"] = df["spend_last_365d"] * CHURN_HORIZON_DAYS / 365
    df["revenue_at_risk"] = (df["churn_probability"] * df["expected_spend_next_period"]).round(2)

    # Add the top-2 recommended products as text, e.g. "Mug 162; Gift Wrap 175".
    rec_text = (recs.sort_values(["customer_id", "rank"]).groupby("customer_id")["product_name"]
                .apply(lambda s: "; ".join(s)).rename("recommended_products"))
    df = df.merge(rec_text, on="customer_id", how="left")

    df["action"] = df.apply(choose_action, axis=1)

    # Budget rule: contact only the customers with the highest revenue at risk, and only
    # if they are not "Low" risk.
    n_contact = int(len(df) * CONTACT_BUDGET_SHARE)
    ranked = df[df["risk_band"] != "Low"].sort_values("revenue_at_risk", ascending=False)
    df["contact_now"] = df["customer_id"].isin(ranked.head(n_contact)["customer_id"])

    df = df.sort_values("revenue_at_risk", ascending=False).reset_index(drop=True)
    df.to_sql("customer_actions", engine, if_exists="replace", index=False)
    df.to_csv(OUT_DIR / "customer_actions.csv", index=False)

    # ---------- Management summary ----------
    lines = ["MANAGEMENT SUMMARY", "=" * 60, ""]
    lines.append(f"Customers analysed: {len(df):,}")
    lines.append(f"Total revenue at risk (next {CHURN_HORIZON_DAYS} days): {df['revenue_at_risk'].sum():,.0f}")
    contact = df[df["contact_now"]]
    lines.append(f"Contact list (budget = top {CONTACT_BUDGET_SHARE:.0%}): {len(contact)} customers "
                 f"covering {contact['revenue_at_risk'].sum():,.0f} "
                 f"({contact['revenue_at_risk'].sum() / max(df['revenue_at_risk'].sum(), 1e-9):.0%}) of revenue at risk")
    lines += ["", "Customers per recommended action:"]
    lines.append(df["action"].value_counts().to_string())
    lines += ["", "Top 5 customers to contact now:"]
    lines.append(contact.head(5)[["customer_id", "segment", "churn_probability", "revenue_at_risk",
                                  "action"]].to_string(index=False))

    try:
        plan = pd.read_sql("SELECT * FROM restock_plan", engine)
        lines += ["", "Top 8 products to stock up on (by forecast revenue):"]
        lines.append(plan.head(8)[["product_id", "product_name", "forecast_units", "trend",
                                   "order_up_to_level"]].to_string(index=False))
        inc = (plan["trend"] == "Increasing").sum()
        dec = (plan["trend"] == "Decreasing").sum()
        lines.append(f"\nProducts with rising demand: {inc}   falling demand: {dec}")
    except Exception:
        lines.append("\n(Run ml_forecast.py first to include the restock plan.)")

    text = "\n".join(lines)
    (OUT_DIR / "management_summary.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
