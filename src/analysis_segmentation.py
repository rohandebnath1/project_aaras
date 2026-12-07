"""
STEP 2: Read from the SQL database, run analysis queries, make charts,
and segment customers using RFM + KMeans (unsupervised machine learning).

RFM = Recency (days since last purchase), Frequency (number of orders),
      Monetary (total money spent).  KMeans groups customers with similar RFM.

Outputs: charts in /figures, and a 'customer_segments' table in the database.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sqlalchemy import create_engine
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from config import DB_URL, FIG_DIR, RANDOM_STATE

N_CLUSTERS = 4
engine = create_engine(DB_URL)

# ---------- Part A: SQL analysis + charts ----------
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
plt.savefig(FIG_DIR / "monthly_revenue.png", dpi=150)
plt.close()

ax = top_products.sort_values("revenue").plot.barh(
    x="product_name", y="revenue", legend=False, figsize=(7, 4)
)
ax.set_title("Top 10 Products by Revenue")
plt.tight_layout()
plt.savefig(FIG_DIR / "top_products.png", dpi=150)
plt.close()

# ---------- Part B: RFM features ----------
transactions = pd.read_sql("SELECT * FROM transactions", engine, parse_dates=["invoice_date"])
snapshot = transactions["invoice_date"].max() + pd.Timedelta(days=1)   # "today" for the data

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

km = KMeans(n_clusters=N_CLUSTERS, n_init=10, random_state=RANDOM_STATE)
rfm["cluster"] = km.fit_predict(X)

profile = rfm.groupby("cluster").agg(
    customers=("customer_id", "count"),
    avg_recency=("recency", "mean"),
    avg_frequency=("frequency", "mean"),
    avg_monetary=("monetary", "mean"),
).round(1)

# Give clusters readable names. KMeans numbers (0,1,2,3) are arbitrary, so we rank the
# clusters with a simple "customer value score": buys often + spends a lot + bought RECENTLY.
# (Ranking by spend alone would ignore how recently the customer bought.)
means = profile[["avg_recency", "avg_frequency", "avg_monetary"]]
z = (means - means.mean()) / means.std(ddof=0).replace(0, 1)       # z-score each column
score = z["avg_frequency"] + z["avg_monetary"] - z["avg_recency"]  # low recency is GOOD
order = score.sort_values(ascending=False).index.tolist()
labels = ["Champions", "Loyal", "At Risk", "Low Value"]
name_map = {c: labels[i] if i < len(labels) else f"Segment {i}" for i, c in enumerate(order)}
rfm["segment"] = rfm["cluster"].map(name_map)
profile["segment"] = profile.index.map(name_map)

print(profile, "\n")

rfm.to_sql("customer_segments", engine, if_exists="replace", index=False)
profile.to_csv(FIG_DIR / "segment_profile.csv")

ax = rfm["segment"].value_counts().plot.bar(figsize=(6, 4))
ax.set_title("Customers per Segment")
plt.tight_layout()
plt.savefig(FIG_DIR / "segments.png", dpi=150)
plt.close()

print("Saved charts to ./figures and table 'customer_segments' to the database.")
