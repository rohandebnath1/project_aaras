"""
Shared settings used by EVERY script in src/.

Why a config file?
  * Paths are built from this file's location, so the scripts work no matter
    which folder you run them from (project root, src/, Google Colab, ...).
  * Every tunable number lives here, so for the report you can say
    "we used a 90-day churn horizon" and change it in ONE place.
"""
from pathlib import Path

# ---------------- Paths ----------------
ROOT = Path(__file__).resolve().parent.parent      # .../project_aaras
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "figures"
OUT_DIR = ROOT / "outputs"
for _d in (DATA_DIR, FIG_DIR, OUT_DIR):
    _d.mkdir(exist_ok=True)

# The raw CSV that step 1 loads.
# To use the REAL Kaggle "Online Retail II" data, download its CSV, put it in
# data/ and change the file name below, e.g.  DATA_DIR / "online_retail_II.csv"
RAW_CSV = DATA_DIR / "transactions.csv"

# SQLite database file (a single file, no server needed).
DB_URL = "sqlite:///" + (DATA_DIR / "retail.db").as_posix()

# ---------------- ML / decision settings ----------------
RANDOM_STATE = 42            # makes results reproducible (same numbers every run)

# Churn: a customer is "churned" if they place NO order in the next N days.
CHURN_HORIZON_DAYS = 90
TOP_RISK_SHARE = 0.20        # the riskiest 20% of customers are labelled "High" risk
CONTACT_BUDGET_SHARE = 0.10  # marketing can only contact 10% of customers per campaign

# Demand forecasting: how many weeks ahead we plan stock for (supplier lead time).
FORECAST_HORIZON_WEEKS = 4
SERVICE_Z = 1.65             # 1.65 = 95% "service level" (95% chance of not running out)

# Recommendations
RECS_PER_CUSTOMER = 5
