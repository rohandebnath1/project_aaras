"""
Read from the SQL database, run analysis queries, make charts,
and segment customers using RFM + KMeans.

Outputs: charts in /figures, and a 'customer_segments' table in the database.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sqlalchemy import create_engine
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

DB_URL = "sqlite:///retail.db"   # same as step 1
N_CLUSTERS = 4
os.makedirs("figures", exist_ok=True)
engine = create_engine(DB_URL)




monthly_revenue = pd.read_sql(
    """
    SELECT strftime('%Y-%m', invoice_date) AS month,
           ROUND(SUM(line_total), 2)       AS revenue
    FROM transactions
    GROUP BY month
    ORDER BY month
    """,
    engine,
)

top_products = pd.read_sql(
    """
    SELECT p.product_name,
           SUM(t.quantity)             AS units_sold,
           ROUND(SUM(t.line_total), 2) AS revenue
    FROM transactions t
    JOIN products p ON p.product_id = t.product_id
    GROUP BY p.product_name
    ORDER BY revenue DESC
    LIMIT 10
    """,
    engine,
)

print(monthly_revenue.head(), "\n")
print(top_products, "\n")

ax = monthly_revenue.plot(x="month", y="revenue", marker="o", legend=False, figsize=(9, 4))
ax.set_title("Monthly Revenue")
ax.set_ylabel("Revenue")
plt.xticks(rotation=60)
plt.tight_layout()
plt.savefig("figures/monthly_revenue.png", dpi=150)
plt.close()

ax = top_products.sort_values("revenue").plot.barh(
    x="product_name", y="revenue", legend=False, figsize=(7, 4)
)
ax.set_title("Top 10 Products by Revenue")
plt.tight_layout()
plt.savefig("figures/top_products.png", dpi=150)
plt.close()


# ---------- Part B: RFM features ----------
transactions = pd.read_sql("SELECT * FROM transactions", engine, parse_dates=["invoice_date"])
snapshot = transactions["invoice_date"].max() + pd.Timedelta(days=1)

rfm = (
    transactions.groupby("customer_id")
    .agg(
        recency=("invoice_date", lambda d: (snapshot - d.max()).days),
        frequency=("invoice_no", "nunique"),
        monetary=("line_total", "sum"),
    )
    .reset_index()
)

# ---------- Part C: KMeans clustering ----------
# log1p reduces the effect of a few very large customers; scaling puts R, F, M on one scale.
X = StandardScaler().fit_transform(np.log1p(rfm[["recency", "frequency", "monetary"]]))

km = KMeans(n_clusters=N_CLUSTERS, n_init=10, random_state=42)
rfm["cluster"] = km.fit_predict(X)

profile = rfm.groupby("cluster").agg(
    customers=("customer_id", "count"),
    avg_recency=("recency", "mean"),
    avg_frequency=("frequency", "mean"),
    avg_monetary=("monetary", "mean"),
).round(1)

# Give clusters readable names by ranking them on spend and recency.
# Check the profile table and adjust these labels so they make sense for YOUR data.
order = profile.sort_values("avg_monetary", ascending=False).index.tolist()
labels = ["Champions", "Loyal", "At Risk", "Low Value"]
name_map = {c: labels[i] if i < len(labels) else f"Segment {i}" for i, c in enumerate(order)}
rfm["segment"] = rfm["cluster"].map(name_map)
profile["segment"] = profile.index.map(name_map)

print(profile, "\n")

rfm.to_sql("customer_segments", engine, if_exists="replace", index=False)
profile.to_csv("figures/segment_profile.csv")

ax = rfm["segment"].value_counts().plot.bar(figsize=(6, 4))
ax.set_title("Customers per Segment")
plt.tight_layout()
plt.savefig("figures/segments.png", dpi=150)
plt.close()

print("Saved charts to ./figures and table 'customer_segments' to the database.")