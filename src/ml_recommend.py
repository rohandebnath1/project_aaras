"""
STEP 3c: PRODUCT RECOMMENDATIONS  (market-basket analysis + collaborative filtering)

QUESTIONS WE ANSWER
    1. "Which products are bought TOGETHER?"          -> bundles, shelf placement
    2. "What should we recommend to each customer?"   -> personalised cross-selling

PART 1 - ASSOCIATION RULES ("customers who buy A also buy B")
    For every pair of products (A, B) bought in the same order:
      support    = share of all orders that contain both
      confidence = P(B in order | A in order)
      lift       = confidence / P(B)      <-- the key number
    lift = 1 -> A and B are unrelated (they appear together only by chance)
    lift > 1 -> bought together MORE than chance (e.g. lift 4 = 4x more likely)

PART 2 - ITEM-BASED COLLABORATIVE FILTERING
    Build a customer x product table (1 = bought). Two products are "similar" if
    the same customers buy both (cosine similarity). To recommend for a customer:
    add up the similarity to everything they already bought and pick the top
    products they have NOT bought yet.

HOW WE CHECK IT (offline evaluation, no live users needed)
    Pretend today is 90 days ago. Recommend using only older data, then check whether
    customers really bought a recommended product in the last 90 days.
    HitRate@10 = share of customers for whom at least one of the 10 recommendations
    was bought. We compare with a "most popular products" baseline.
    (Pure random dummy data: expect no gain over popularity.)

OUTPUTS: tables 'recommendations' and 'product_rules' in the database,
         outputs/recommendations.csv, outputs/product_rules.csv,
         outputs/recommender_metrics.csv
"""
import numpy as np
import pandas as pd
from scipy import sparse
from sqlalchemy import create_engine
from sklearn.metrics.pairwise import cosine_similarity

from config import DB_URL, OUT_DIR, RECS_PER_CUSTOMER

# A pair must appear in at least this many orders to be reported. Too low a value gives
# fake "strong" rules (a pair seen in 3 orders can show lift 9 purely by luck).
# On the big real Kaggle data raise this to 20 or more.
MIN_PAIR_COUNT = 5
HOLDOUT_DAYS = 90         # evaluation: the last 90 days are hidden
EVAL_K = 10


def binary_matrix(rows, cols, n_rows, n_cols):
    """Sparse 0/1 matrix (a 'table' that only stores the 1s, so it stays small)."""
    m = sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n_rows, n_cols))
    m.data[:] = 1.0       # if a customer bought the same product twice it is still just 1
    return m


def association_rules(tx, products):
    inv_codes, inv_labels = pd.factorize(tx["invoice_no"])
    B = binary_matrix(inv_codes, tx["prod_idx"].to_numpy(), len(inv_labels), len(products))
    n_orders = B.shape[0]
    item_count = np.asarray(B.sum(axis=0)).ravel()           # orders containing each product
    co = (B.T @ B).tocoo()                                    # co-occurrence counts of all pairs
    keep = (co.row != co.col) & (co.data >= MIN_PAIR_COUNT)
    r = pd.DataFrame({"a": co.row[keep], "b": co.col[keep], "orders_together": co.data[keep].astype(int)})
    r["support"] = r["orders_together"] / n_orders
    r["confidence"] = r["orders_together"] / item_count[r["a"]]
    r["lift"] = r["confidence"] / (item_count[r["b"]] / n_orders)
    r["if_customer_buys"] = products[r["a"].to_numpy()]
    r["also_recommend"] = products[r["b"].to_numpy()]
    return (r[r["lift"] > 1].sort_values("lift", ascending=False)
             .drop(columns=["a", "b"]).round(4).reset_index(drop=True))


def recommend(U: sparse.csr_matrix, k: int):
    """Top-k unseen products per customer using item-item cosine similarity."""
    S = cosine_similarity(U.T, dense_output=True).astype(np.float32)   # product x product
    np.fill_diagonal(S, 0)
    scores = U @ S                                                       # customer x product
    scores = np.asarray(scores)
    scores[U.toarray() > 0] = -np.inf                                    # never re-recommend owned items
    top = np.argsort(-scores, axis=1)[:, :k]
    return top, np.take_along_axis(scores, top, axis=1)


def evaluate(tx, n_cust, n_prod):
    cutoff = tx["invoice_date"].max() - pd.Timedelta(days=HOLDOUT_DAYS)
    old, new = tx[tx["invoice_date"] < cutoff], tx[tx["invoice_date"] >= cutoff]
    U = binary_matrix(old["cust_idx"], old["prod_idx"], n_cust, n_prod)
    bought = U.toarray() > 0
    # Customers' NEW products in the hidden period (products they never bought before).
    future = binary_matrix(new["cust_idx"], new["prod_idx"], n_cust, n_prod).toarray() > 0
    future &= ~bought
    eligible = bought.any(axis=1) & future.any(axis=1)
    top_cf, _ = recommend(U, EVAL_K)
    pop = np.asarray(U.sum(axis=0)).ravel().astype(float)
    hits_cf, hits_pop = [], []
    for c in np.where(eligible)[0]:
        hits_cf.append(future[c, top_cf[c]].any())
        cand = np.where(~bought[c])[0]
        hits_pop.append(future[c, cand[np.argsort(-pop[cand])[:EVAL_K]]].any())
    return pd.DataFrame({"model": ["Most popular (baseline)", "Item-based CF"],
                         f"HitRate@{EVAL_K}": [np.mean(hits_pop), np.mean(hits_cf)],
                         "customers_evaluated": len(hits_cf)}).round(3)


def main():
    engine = create_engine(DB_URL)
    tx = pd.read_sql("SELECT invoice_no, invoice_date, customer_id, product_id FROM transactions",
                     engine, parse_dates=["invoice_date"])
    names = pd.read_sql("SELECT product_id, product_name FROM products", engine).set_index("product_id")["product_name"]
    cust_ids = np.sort(tx["customer_id"].unique())
    prod_ids = np.sort(tx["product_id"].unique())
    tx["cust_idx"] = pd.Index(cust_ids).get_indexer(tx["customer_id"])      # id -> row number
    tx["prod_idx"] = pd.Index(prod_ids).get_indexer(tx["product_id"])
    prod_names = names.reindex(prod_ids).fillna("").to_numpy()

    # Part 1: association rules
    rules = association_rules(tx, prod_names)
    rules.head(100).to_sql("product_rules", engine, if_exists="replace", index=False)
    rules.head(100).to_csv(OUT_DIR / "product_rules.csv", index=False)
    print(f"Association rules found (lift > 1, >= {MIN_PAIR_COUNT} orders): {len(rules)}")
    print(rules.head(5).to_string(index=False), "\n")

    # Part 2: offline evaluation, then final recommendations from ALL data
    metrics = evaluate(tx, len(cust_ids), len(prod_ids))
    print(metrics.to_string(index=False))
    metrics.to_csv(OUT_DIR / "recommender_metrics.csv", index=False)

    U = binary_matrix(tx["cust_idx"], tx["prod_idx"], len(cust_ids), len(prod_ids))
    top, sc = recommend(U, RECS_PER_CUSTOMER)
    rec = pd.DataFrame({
        "customer_id": np.repeat(cust_ids, RECS_PER_CUSTOMER),
        "rank": np.tile(np.arange(1, RECS_PER_CUSTOMER + 1), len(cust_ids)),
        "product_id": prod_ids[top.ravel()],
        "product_name": prod_names[top.ravel()],
        "score": sc.ravel().round(4),
    })
    rec = rec[np.isfinite(rec["score"])]       # customers who already own nearly everything
    rec.to_sql("recommendations", engine, if_exists="replace", index=False)
    rec.to_csv(OUT_DIR / "recommendations.csv", index=False)
    print(f"\nSaved {len(rec):,} recommendations to table 'recommendations'")


if __name__ == "__main__":
    main()
