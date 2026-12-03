#!/usr/bin/env python3
"""
Synthetic retail dataset generator for a Retail Analysis System with AI.

Creates:
  transactions.csv  - invoice line items (Online Retail II-like structure + useful features)
  products.csv      - product catalogue
  customers.csv     - customer profile table

No external packages are required. All records are synthetic.
"""
import argparse
import csv
import random
from datetime import datetime, timedelta
from pathlib import Path

COUNTRIES = [
    ("United Kingdom", 52), ("Germany", 8), ("France", 7), ("EIRE", 5),
    ("Spain", 4), ("Netherlands", 4), ("Belgium", 3), ("Switzerland", 3),
    ("Portugal", 2), ("Norway", 2), ("Italy", 2), ("Australia", 2),
    ("USA", 2), ("Sweden", 2), ("Other", 2)
]
CATEGORIES = {
    "Home Decor": ["Cushion", "Wall Art", "Candle Holder", "Photo Frame", "Vase"],
    "Kitchen": ["Mug", "Tea Towel", "Storage Jar", "Cutlery Set", "Apron"],
    "Stationery": ["Notebook", "Greeting Card", "Pen Set", "Calendar", "Gift Wrap"],
    "Accessories": ["Keyring", "Tote Bag", "Scarf", "Wallet", "Umbrella"],
    "Toys & Gifts": ["Puzzle", "Soft Toy", "Gift Box", "Mini Game", "Novelty Gift"],
    "Seasonal": ["Christmas Ornament", "Easter Decoration", "Party Banner", "LED Lights"]
}
ADJECTIVES = ["Classic", "Modern", "Vintage", "Floral", "Bright", "Rustic", "Elegant",
              "Colourful", "Minimal", "Festive", "Handmade", "Premium"]
CHANNELS = ["Online", "Mobile App", "Marketplace", "In-Store"]
PAYMENT = ["Card", "PayPal", "Bank Transfer", "Cash", "Digital Wallet"]

def weighted_choice(items):
    values, weights = zip(*items)
    return random.choices(values, weights=weights, k=1)[0]

def make_products(n):
    products = []
    categories = list(CATEGORIES)
    for i in range(1, n + 1):
        cat = random.choice(categories)
        noun = random.choice(CATEGORIES[cat])
        name = f"{random.choice(ADJECTIVES)} {noun} {i:03d}"
        price = round(random.uniform(1.25, 75.0), 2)
        products.append({
            "StockCode": f"P{i:05d}", "Description": name, "Category": cat,
            "UnitPrice": price, "CostPrice": round(price * random.uniform(.35, .72), 2),
            "Supplier": f"SUP{random.randint(1, 25):03d}"
        })
    return products

def make_customers(n):
    first = ["Aarav", "Ishita", "Roshan", "Ananya", "Vivaan", "Maya", "Arjun", "Diya",
             "Kabir", "Saanvi", "Liam", "Olivia", "Noah", "Amelia", "Ethan", "Ava",
             "Lucas", "Mia", "Leo", "Sophia"]
    last = ["Sharma", "Das", "Roy", "Sen", "Patel", "Khan", "Smith", "Brown",
            "Wilson", "Taylor", "Martin", "Clark", "Lee", "Walker", "Thomas"]
    customers = []
    for i in range(1, n + 1):
        country = weighted_choice(COUNTRIES)
        signup = datetime(2021, 1, 1) + timedelta(days=random.randint(0, 1400))
        customers.append({
            "CustomerID": f"C{i:06d}",
            "CustomerName": f"{random.choice(first)} {random.choice(last)}",
            "Email": f"customer{i:06d}@example.com",
            "Country": country,
            "SignupDate": signup.strftime("%Y-%m-%d"),
            "Age": random.randint(18, 75),
            "Gender": random.choice(["Female", "Male", "Non-binary", "Prefer not to say"]),
            "LoyaltySegment": random.choices(["New", "Regular", "VIP"], [35, 50, 15])[0]
        })
    return customers

def generate(outdir, rows, customer_count, product_count, seed):
    random.seed(seed)
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    products = make_products(product_count)
    customers = make_customers(customer_count)

    with (out / "products.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(products[0]))
        w.writeheader(); w.writerows(products)
    with (out / "customers.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(customers[0]))
        w.writeheader(); w.writerows(customers)

    product_by_code = {p["StockCode"]: p for p in products}
    customer_by_id = {c["CustomerID"]: c for c in customers}
    start = datetime(2022, 1, 1)
    end = datetime(2025, 12, 31, 23, 59)
    invoice_no = 100000
    records = []
    while len(records) < rows:
        invoice_no += 1
        # Customers with higher loyalty have a greater chance of repeat purchasing.
        cust = random.choice(customers)
        invoice_date = start + timedelta(seconds=random.randint(0, int((end-start).total_seconds())))
        channel = random.choices(CHANNELS, [48, 25, 17, 10])[0]
        payment = random.choice(PAYMENT)
        n_lines = min(random.choices([1, 2, 3, 4, 5], [45, 28, 16, 8, 3])[0], rows-len(records))
        invoice_id = f"{invoice_no}"
        is_return = random.random() < 0.035
        for _ in range(n_lines):
            p = random.choice(products)
            qty = random.choices([1, 2, 3, 4, 5, 6, 10, 12], [40, 23, 14, 8, 6, 4, 3, 2])[0]
            if is_return:
                qty = -qty
            unit_price = p["UnitPrice"]
            discount = random.choices([0, .05, .10, .15, .20], [55, 15, 15, 10, 5])[0]
            net_unit_price = round(unit_price * (1-discount), 2)
            records.append({
                "Invoice": ("C" + invoice_id) if is_return else invoice_id,
                "StockCode": p["StockCode"],
                "Description": p["Description"],
                "Quantity": qty,
                "InvoiceDate": invoice_date.strftime("%Y-%m-%d %H:%M:%S"),
                "Price": unit_price,
                "Customer ID": cust["CustomerID"],
                "Country": cust["Country"],
                "Category": p["Category"],
                "Discount": discount,
                "NetUnitPrice": net_unit_price,
                "LineTotal": round(qty * net_unit_price, 2),
                "Channel": channel,
                "PaymentMethod": payment,
                "IsReturn": "Yes" if is_return else "No"
            })

    fields = list(records[0])
    with (out / "transactions.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(records)

    print(f"Generated {len(records):,} transaction rows, {len(customers):,} customers, "
          f"and {len(products):,} products in: {out.resolve()}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic retail CSV datasets.")
    parser.add_argument("--rows", type=int, default=10000, help="Number of transaction line items")
    parser.add_argument("--customers", type=int, default=500)
    parser.add_argument("--products", type=int, default=200)
    parser.add_argument("--out", default="../data", help="Output folder (default: ../data, one level above the current working directory)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible output")
    args = parser.parse_args()
    generate(args.out, args.rows, args.customers, args.products, args.seed)
