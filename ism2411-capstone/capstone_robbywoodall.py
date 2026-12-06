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
print(df["Product Category"].value_counts())
print(df["Product Category"].nunique())
print(df["Region"].value_counts())
print(df["Customer Segment"].value_counts())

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
df["order_date"] = pd.to_datetime(df["order_date"], format="mixed", errors="coerce")
print("Invalid dates after conversion:", df["order_date"].isnull().sum())
# Remove remaining invalid dates because they cannot be attributed to a specific time
df=df.dropna(subset=["order_date"])
print("Missing dates after cleaning:", df["order_date"].isnull().sum())

# Fix unit_price: strip "$" and ",", convert to float
df["unit_price"] = df["unit_price"].str.replace("$", "", regex=False)
df["unit_price"] = df["unit_price"].str.replace(",", "", regex=False).astype(float)
print("Unit price type:", df["unit_price"].dtype)
print(df["unit_price"].head())

# Preserve returns for separate analysis due to question 2.
returns_df = df[df["unit_price"] < 0].copy()
# Exclude returns (negative unit_price)
# Reason: question focuses on forward sales; returns analyzed separately
print("Negative prices before cleaning:", (df["unit_price"] < 0).sum())
df = df[df["unit_price"] >= 0]
print("Negative prices after cleaning:", (df["unit_price"] < 0).sum())

# Remove impossible values that describe() reveals
# Reason: a quantity of 9999 is a placeholder someone typed, not a real order
# Retaining quantities of zero because they may be a canceled order.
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

# Remove duplicates to prevent double counting of sales and revenue
print("Duplicates before cleaning:", df.duplicated().sum())
df = df.drop_duplicates()
print("Duplicates after cleaning:", df.duplicated().sum())
print("Clean shape:", df.shape)

print("\n--- RETURNS DATA ---")
print("Returns shape:", returns_df.shape)
print(returns_df.isnull().sum())
print(returns_df.describe())
print(returns_df["product_category"].value_counts())
print("Duplicate returns:", returns_df.duplicated().sum())
# Fill missing return quantities with the median
# Reason: median represents a typical return quantity
returns_df["quantity_sold"] = returns_df["quantity_sold"].fillna(
    returns_df["quantity_sold"].median())
print("Missing return quantities:", returns_df["quantity_sold"].isnull().sum())

# Fix category typos for consistent grouping
returns_df["product_category"] = returns_df["product_category"].str.strip().str.title()
returns_df["product_category"] = returns_df["product_category"].replace(
    {"Electronix": "Electronics", "Furnitu Re": "Furniture"})
print(returns_df["product_category"].value_counts())

# Fill missing regions with Unknown to retain return records
returns_df["region"] = returns_df["region"].fillna("Unknown")
print("Missing return regions:", returns_df["region"].isnull().sum())

# Remove any potential duplicates after standardizing data
returns_df = returns_df.drop_duplicates()
print("Duplicate returns after cleaning:", returns_df.duplicated().sum())

# Verify cleaned returns
print("Clean returns shape:", returns_df.shape)
print(returns_df.isnull().sum())
# ── 3. DERIVED COLUMNS ────────────────────────────────────────
df["revenue"] = df["unit_price"] * df["quantity_sold"]
df["month"] = df["order_date"].dt.month
df["quarter"] = df["order_date"].dt.quarter
# Calculate the dollar value of returned merchandise
# Use absolute value to represent returns as positive dollar amounts
returns_df["return_value"] = returns_df["unit_price"].abs() * returns_df["quantity_sold"]

print("\nReturn values:")
print(returns_df["return_value"].head())
# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────
print("\nDescriptive stats (clean):")
print(df.describe())
print("\nRevenue by region:")
print(df.groupby("region")["revenue"].sum().sort_values(ascending=False))

# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# Which category drives the most revenue, and is it the same in every region?
# Calculate total revenue by product category
category_revenue = df.groupby("product_category")["revenue"].sum().sort_values(ascending=False)

print("\nRevenue by product category:")
print(category_revenue)

# Calculate each category's percentage of total revenue
category_percentage = category_revenue / category_revenue.sum() * 100

print("\nPercentage of total revenue by category:")
print(category_percentage.round(2))

# Exclude unknown regions from geographic comparisons
known_regions = df[df["region"] != "Unknown"]

# Calculate revenue by region and product category
regional_category_revenue = known_regions.groupby(
    ["region", "product_category"]
)["revenue"].sum()

print("\nRevenue by region and product category:")
print(regional_category_revenue)

# Identify the highest revenue category in each region
top_category_by_region = regional_category_revenue.groupby("region").idxmax()

print("\nTop revenue category by region:")
print(top_category_by_region)
plt.figure(figsize=(12, 6))

sns.barplot(
    data=regional_category_revenue.reset_index(),
    x="product_category",
    y="revenue",
    hue="region",
    order=category_revenue.index,
    errorbar=None
)

plt.title("Electronics Leads Revenue in Every Region")
plt.xlabel("Product Category")
plt.ylabel("Total Revenue ($)")
plt.xticks(rotation=45, ha="right")
plt.legend(title="Region")
plt.tight_layout()
plt.savefig("charts/category_revenue.png", dpi=300)
plt.show()
# [Write a one-sentence finding in a comment]

# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# Which categories get returned most, and what do returns cost?
# [Analysis + chart]

# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# Do corporate customers place bigger orders than Consumers?
# [Analysis + chart]