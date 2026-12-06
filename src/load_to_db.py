"""
STEP 1: Clean the retail CSV and load it into a SQL database.
Edit the CONFIG section so it matches YOUR generator's column names.
"""
import pandas as pd
from sqlalchemy import create_engine, text

# ---------------- CONFIG (edit these) ----------------
CSV_PATH = "data/transactions.csv"

# Mapping the column names

COLUMN_MAP = {
    "Invoice": "invoice_no",
    "InvoiceDate": "invoice_date",
    "Customer ID": "customer_id",
    "StockCode": "product_id",
    "Description": "product_name",
    "Quantity": "quantity",
    "NetUnitPrice": "unit_price",
}

DB_URL = "sqlite:///retail.db"
# -----------------------------------------------------


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns=COLUMN_MAP)[list(COLUMN_MAP.values())].copy()
    print(f"Rows read: {len(df)}")

    df["invoice_date"] = pd.to_datetime(df["invoice_date"], errors="coerce")
    df = df.dropna(subset=["invoice_date", "customer_id", "product_id"])
    df = df[(df["quantity"] > 0) & (df["unit_price"] > 0)]
    df = df.drop_duplicates()

    df["customer_id"] = df["customer_id"].astype(str).str.strip()
    df["product_id"] = df["product_id"].astype(str).str.strip()
    df["line_total"] = (df["quantity"] * df["unit_price"]).round(2)
    print(f"Rows after cleaning: {len(df)}")
    return df


def main():
    df = clean(pd.read_csv(CSV_PATH, encoding="utf-8-sig"))
    engine = create_engine(DB_URL)

    customers = df[["customer_id"]].drop_duplicates()
    products = (
        df[["product_id", "product_name"]]
        .drop_duplicates(subset="product_id")
    )
    transactions = df[
        ["invoice_no", "invoice_date", "customer_id",
         "product_id", "quantity", "unit_price", "line_total"]
    ]

    customers.to_sql("customers", engine, if_exists="replace", index=False)
    products.to_sql("products", engine, if_exists="replace", index=False)
    transactions.to_sql("transactions", engine, if_exists="replace", index=False)

    # Quick sanity check using real SQL
    with engine.connect() as conn:
        for t in ["customers", "products", "transactions"]:
            n = conn.execute(text(f"SELECT COUNT(*) FROM {t}")).scalar()
            print(f"{t}: {n} rows")
    print("Done. Database created.")


if __name__ == "__main__":
    main()