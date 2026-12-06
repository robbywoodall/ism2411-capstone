import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ── 1. LOAD ───────────────────────────────────────────────────

df = pd.read_csv("data/capstone_retail.csv")
print(df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe())

# ── 2. CLEAN ──────────────────────────────────────────────────

# Order Date (17), Region (134), and Quantity Sold (107) all have null entries
# and need cleaning. Column names contain spaces and capital letters and will
# need to be replaced with lower-case letters and underscores. Order date is a
# string and needs to be converted to datetime. There are multiple formats used
# and invalid entries that need to be addressed. Unit Price is a string and needs
# to be stored as a float64. Dollar signs and commas will need to be removed
# before conversion. Product category contains 41 unique values, but it is really
# only 8 due to inconsistent use of product names. Quantity sold has a mean of
# 9.56 and median of 2 suggesting outliers are affecting the data. Quantity sold
# has entries of 9999 and 0 which are both suspicious. 

# Standardize column names
df.columns = df.columns.str.lower().str.replace(" ", "_")
print(df.columns)
# Drop rows missing essential identifiers
# Reason: cannot attribute revenue without an order date
df = df.dropna(subset=["order_date"])
# Parse order_date — coerce bad dates to NaT
df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")
print(df["order_date"].isnull().sum())

# Fix unit_price: strip "$" and ",", convert to float
df["unit_price"] = df["unit_price"].str.replace("$", "", regex=False)
df["unit_price"] = df["unit_price"].str.replace(",", "", regex=False).astype(float)
print("Unit price type:", df["unit_price"].dtype)
print(df["unit_price"].head())

# Exclude returns (negative unit_price)
# Reason: question focuses on forward sales; returns analyzed separately
print("Negative prices before cleaning:", (df["unit_price"] < 0).sum())
df = df[df["unit_price"] >= 0]
print("Negative prices after cleaning:", (df["unit_price"] < 0).sum())

# Remove impossible values that describe() reveals
# Reason: a quantity of 9999 is a placeholder someone typed, not a real order
df = df[df["quantity_sold"] != 9999]
print("Maximum quantity sold:", df["quantity_sold"].max())

# Fill missing quantity_sold with median (low %, aggregate impact minimal)
df["quantity_sold"] = df["quantity_sold"].fillna(df["quantity_sold"].median())
print("Median quantity:", df["quantity_sold"].median())
print("Missing quantities:", df["quantity_sold"].isnull().sum())

# Fix category typos: case and spaces first, then the misspellings
# that value_counts() shows
df["product_category"] = df["product_category"].str.strip().str.title()
df["product_category"] = df["product_category"].replace(
    {"Electronix": "Electronics", "Furnitu Re": "Furniture"}
)
print(df["product_category"].value_counts())

# Fill missing regions with "Unknown" so that valid sales are retained
# without assigning them to the wrong region.
df["region"] = df["region"].fillna("Unknown")
print("Missing regions:", df["region"].isnull().sum())
print(df["region"].value_counts())

# Remove duplicates
print("Duplicates before cleaning:", df.duplicated().sum())
df = df.drop_duplicates()
print("Duplicates after cleaning:", df.duplicated().sum())
print("Clean shape:", df.shape)

# ── 3. DERIVED COLUMNS ────────────────────────────────────────
df["revenue"] = df["unit_price"] * df["quantity_sold"]
df["month"] = df["order_date"].dt.month
df["quarter"] = df["order_date"].dt.quarter