# project_aaras
B.Tech Final Year Project 
AI - Assisted Retail Analytics and Decision Support System

# Retail AI Dummy Data Generator

A reproducible Python generator for synthetic retail data.
It produces CSV files with an Online Retail II-like
transaction-line structure and additional fields useful for the analytics.

## Files
- `transactions.csv`: invoice line items, quantities, prices, customer, country, channel,
  discount, category, payment method, and return indicator.
- `customers.csv`: synthetic customer profiles and loyalty segments.
- `products.csv`: synthetic product catalogue with category, selling price, cost price, and supplier.

## Run
Requires Python 3.8+; no third-party packages required.

```bash
python generate_retail_data.py
```

Custom dataset:
```bash
python generate_retail_data.py --rows 50000 --customers 2000 --products 500 --out my_data --seed 7
```

`--rows` means transaction **line items**, not distinct invoices. The same seed and
arguments reproduce the same data.

## Important
All records are randomly generated dummy data! Customer emails use the reserved `example.com` domain. Returns are
represented by a `C` prefix on the invoice number and negative quantities, similar to common retail transaction datasets.
