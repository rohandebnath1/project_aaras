"""
STEP 1: Clean the retail CSV and load it into a SQL database (SQLite).

Works with BOTH:
  * our dummy data from dummy_data_generator (columns: NetUnitPrice, Customer ID ...)
  * the real Kaggle / UCI "Online Retail II" file (columns: Price, Customer ID ...)

Result: data/retail.db with tables  customers, products, transactions.
"""
import pandas as pd
from sqlalchemy import create_engine, text

from config import RAW_CSV, DB_URL

# CSV column name -> clean database column name
COLUMN_MAP = {
    "Invoice": "invoice_no",
    "InvoiceDate": "invoice_date",
    "Customer ID": "customer_id",
    "StockCode": "product_id",
    "Description": "product_name",
    "Quantity": "quantity",
}
# The price column has a different name in each dataset; we use the first one found.
# (NetUnitPrice = price after discount in our generator; Kaggle only has Price.)
PRICE_CANDIDATES = ["NetUnitPrice", "Price"]

# Stock codes in Online Retail II that are fees/postage, not real products.
NON_PRODUCT_CODES = {"POST", "D", "M", "DOT", "BANK CHARGES", "C2", "CRUK",
                     "S", "B", "AMAZONFEE", "ADJUST", "ADJUST2", "PADS"}


def clean(df: pd.DataFrame) -> pd.DataFrame:
    price_col = next(c for c in PRICE_CANDIDATES if c in df.columns)
    df = df.rename(columns={**COLUMN_MAP, price_col: "unit_price"})
    df = df[list(COLUMN_MAP.values()) + ["unit_price"]].copy()
    print(f"Rows read: {len(df)}")

    df["invoice_date"] = pd.to_datetime(df["invoice_date"], errors="coerce")
    df = df.dropna(subset=["invoice_date", "customer_id", "product_id"])

    # Returns (negative quantity / invoice starting with 'C') and free items are
    # removed here; they could be analysed separately later.
    df = df[(df["quantity"] > 0) & (df["unit_price"] > 0)]

    # IDs must stay TEXT ("C000384", "85123A"). Kaggle stores customer ids as
    # numbers like 13085.0, so we strip the trailing ".0".
    df["customer_id"] = df["customer_id"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    df["product_id"] = df["product_id"].astype(str).str.strip()
    df["invoice_no"] = df["invoice_no"].astype(str).str.strip()

    is_fee = df["product_id"].str.upper().isin(NON_PRODUCT_CODES) | df["product_id"].str.upper().str.startswith("GIFT")
    df = df[~is_fee].drop_duplicates()

    df["line_total"] = (df["quantity"] * df["unit_price"]).round(2)
    print(f"Rows after cleaning: {len(df)}")
    return df


def read_raw(path) -> pd.DataFrame:
    dtypes = {"Invoice": str, "StockCode": str}
    try:
        return pd.read_csv(path, dtype=dtypes, encoding="utf-8-sig")  # utf-8-sig strips the BOM
    except UnicodeDecodeError:
        return pd.read_csv(path, dtype=dtypes, encoding="latin-1")     # some Kaggle files


def main():
    df = clean(read_raw(RAW_CSV))
    engine = create_engine(DB_URL)

    customers = df[["customer_id"]].drop_duplicates()
    products = df[["product_id", "product_name"]].drop_duplicates(subset="product_id")
    transactions = df[["invoice_no", "invoice_date", "customer_id",
                       "product_id", "quantity", "unit_price", "line_total"]]

    customers.to_sql("customers", engine, if_exists="replace", index=False)
    products.to_sql("products", engine, if_exists="replace", index=False)
    transactions.to_sql("transactions", engine, if_exists="replace", index=False, chunksize=50_000)

    with engine.begin() as conn:
        # Indexes make the JOIN / GROUP BY queries fast on large (1M row) data.
        conn.execute(text("CREATE INDEX IF NOT EXISTS ix_tx_customer ON transactions(customer_id)"))
        conn.execute(text("CREATE INDEX IF NOT EXISTS ix_tx_product ON transactions(product_id)"))
        for t in ["customers", "products", "transactions"]:
            n = conn.execute(text(f"SELECT COUNT(*) FROM {t}")).scalar()
            print(f"{t}: {n} rows")
    print("Done. Database created.")


if __name__ == "__main__":
    main()
