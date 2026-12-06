# project_aaras

**AI-Assisted Retail Analytics and Decision Support System**
B.Tech Final Year Project

A Python + SQL system that turns retail transaction data into forecasts, customer segments, and actionable recommendations for a store manager.

> **Note:** All data in this project is synthetic as of now. Results demonstrate that the pipeline works, not real-world accuracy.

---

## Overview

Most retail analytics work focuses on one task in isolation, usually forecast accuracy. This project combines several modules in a single SQL-backed pipeline and adds a decision layer on top, so the output is not just numbers but recommendations (what to reorder, which customers to retain).

The design follows the classic Decision Support System architecture:

| DSS component | In this project |
|---|---|
| Data management | SQL database (SQLite, PostgreSQL-ready) and Python ETL |
| Model management | RFM + KMeans segmentation, demand forecasting, market basket analysis |
| Knowledge base | Business rules (reorder point / EOQ, churn-risk flags) |
| User interface | Streamlit dashboard |

## Project Status

| Stage | Description | Status |
|---|---|---|
| Data generator | Synthetic retail dataset | Done |
| Step 1 | Clean data and load into SQL | Done |
| Step 2 | SQL analysis, charts, RFM + KMeans segmentation | Done |
| Step 3 | Demand forecasting (baseline vs Prophet/ARIMA) | Planned |
| Step 4 | Decision rules (reorder alerts, churn flags) | Planned |
| Step 5 | Streamlit dashboard | Planned |
| Optional | Market basket analysis; natural-language query assistant | Future work |

## Project Structure

```
project_aaras/
├── data/
│   ├── transactions.csv        # generated data
│   ├── customers.csv
│   ├── products.csv
│   └── retail.db               # created by step 1 (not committed)
├── src/
│   ├── generate_retail_data.py
│   ├── step1_load_to_db.py
│   └── step2_analysis_and_segmentation.py
├── figures/                    # charts and segment profile (created by step 2)
└── README.md
```

Adjust paths to match your repository if they differ.

## Setup

Requires Python 3.8+.

```bash
pip install pandas scikit-learn sqlalchemy matplotlib
```

## Usage

Run all commands from the project root.

**1. Generate data** (see the next section)

```bash
python src/generate_retail_data.py --out data
```

**2. Clean and load into the database**

Before the first run, open `src/step1_load_to_db.py` and set `CSV_PATH`, `COLUMN_MAP`, and `DB_URL = "sqlite:///data/retail.db"` to match your files. Set the same `DB_URL` in step 2.

```bash
python src/step1_load_to_db.py
```

This removes rows with missing dates, customers, or products, and rows with non-positive quantity or price (which includes returns), then creates the `customers`, `products`, and `transactions` tables.

**3. Analyse and segment customers**

```bash
python src/step2_analysis_and_segmentation.py
```

This runs SQL queries (monthly revenue, top products), saves charts to `figures/`, computes Recency/Frequency/Monetary values per customer, clusters them with KMeans, and stores the result in a `customer_segments` table. Check the printed segment profile and rename the segment labels so they match each cluster's actual behaviour.

## Data Generator

`generate_retail_data.py` creates reproducible, Online Retail II-style dummy data using only the Python standard library.

- **Outputs:** `transactions.csv` (invoice line items), `customers.csv`, `products.csv`
- **Options:** `--rows`, `--customers`, `--products`, `--out`, `--seed` (same seed and arguments give the same data)
- **Note:** `--rows` counts line items, not invoices. Returns use a `C` invoice prefix and negative quantities.

```bash
python src/generate_retail_data.py --rows 50000 --customers 2000 --products 500 --out data --seed 7
```

## Switching to PostgreSQL

Install the driver (`pip install psycopg2-binary`) and change `DB_URL` in the scripts:

```python
DB_URL = "postgresql+psycopg2://USER:PASSWORD@localhost:5432/retail_db"
```

The SQL queries in step 2 use SQLite's `strftime`. For PostgreSQL, replace it with `to_char(invoice_date, 'YYYY-MM')`.

## Limitations

- Data is synthetic, so models mostly recover patterns built into the generator.
- Returns are excluded during cleaning rather than analysed.
- Segment names are assigned from cluster statistics and need manual review.

## Tech Stack

Python, pandas, scikit-learn, SQLAlchemy, matplotlib, SQLite/PostgreSQL. Planned: Prophet/statsmodels, Streamlit.

## Team

Rohan Debnath
Anuradha Kumari
Athar Usmani
Pratham Raj

