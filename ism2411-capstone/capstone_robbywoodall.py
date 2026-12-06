"""
ISM2411 Capstone — Retail Store Sales Analysis
Author: Robby Woodall
Date:   December 6th, 2026

Business Questions:
  1. Which category drives the most revenue, and is it the same in every region?
  2. Which categories get returned most, and what do returns cost?
  3. Do Corporate customers place bigger orders than Consumers?

AI Disclosure: ChatGPT (Explainer, Debugger, and Generator; assisted with understanding Python and pandas syntax, troubleshooting errors, generating code, reviewing cleaning decisions, discussing visualization choices and findings, and reviewing code against the capstone rubric).
"""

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

# Drop rows missing essential identifiers
# Remove remaining invalid dates because they cannot be attributed to a specific time
df = df.dropna(subset=["order_date"])
# Parse order_date — coerce bad dates to NaT
df["order_date"] = pd.to_datetime(df["order_date"], format="mixed", errors="coerce")
print("Invalid dates after conversion:", df["order_date"].isnull().sum())
df = df.dropna(subset=["order_date"])
print("Missing dates after cleaning:", df["order_date"].isnull().sum())

# Fix unit_price: strip "$" and ",", convert to float
df["unit_price"] = df["unit_price"].str.replace("$", "", regex=False)
df["unit_price"] = df["unit_price"].str.replace(",", "", regex=False).astype(float)

# Preserve returns for separate analysis due to question 2.
returns_df = df[df["unit_price"] < 0].copy()
# Exclude returns (negative unit_price)
# Reason: question focuses on forward sales; returns analyzed separately
print("Negative prices before cleaning:", (df["unit_price"] < 0).sum())
df = df[df["unit_price"] >= 0]

# Remove impossible values that describe() reveals
# Reason: a quantity of 9999 is a placeholder someone typed, not a real order
# Retaining quantities of zero because they may be a canceled order.
df = df[df["quantity_sold"] != 9999]

# Fill missing quantity_sold with median (low %, aggregate impact minimal)
# Using the median is a better idea here to reduce the effect of any outliers
# on the data.
df["quantity_sold"] = df["quantity_sold"].fillna(df["quantity_sold"].median())

# Fix category typos: case and spaces first, then the misspellings
# that value_counts() shows
df["product_category"] = df["product_category"].str.strip().str.title()
df["product_category"] = df["product_category"].replace(
    {"Electronix": "Electronics", "Furnitu Re": "Furniture"}
)

# Fill missing regions with "Unknown" so that valid sales are retained
# without assigning them to the wrong region.
df["region"] = df["region"].fillna("Unknown")

# Remove duplicates to prevent double counting of sales and revenue if they exist.
# Identical records may not be the result of duplicate transactions. It is difficult
# to support since there are no unique transaction identifiers.
print("Duplicates before cleaning:", df.duplicated().sum())
df = df.drop_duplicates()

# Fill missing return quantities with the median
# Reason: median represents a typical return quantity
returns_df["quantity_sold"] = returns_df["quantity_sold"].fillna(
    returns_df["quantity_sold"].median())

# Fix category typos for consistent grouping
returns_df["product_category"] = returns_df["product_category"].str.strip().str.title()
returns_df["product_category"] = returns_df["product_category"].replace(
    {"Electronix": "Electronics", "Furnitu Re": "Furniture"})

# Fill missing regions with Unknown to retain return records
returns_df["region"] = returns_df["region"].fillna("Unknown")

# Remove any potential duplicates after standardizing data
returns_df = returns_df.drop_duplicates()

# Verify cleaned sales and returns datasets
print("\n--- CLEANED SALES DATA ---")
print("Clean sales shape:", df.shape)
print("Missing values:")
print(df.isnull().sum())
print("Remaining duplicates:", df.duplicated().sum())

print("\n--- CLEANED RETURNS DATA ---")
print("Clean returns shape:", returns_df.shape)
print("Missing values:")
print(returns_df.isnull().sum())
print("Remaining duplicates:", returns_df.duplicated().sum())

# ── 3. DERIVED COLUMNS ────────────────────────────────────────

df["revenue"] = df["unit_price"] * df["quantity_sold"]
df["month"] = df["order_date"].dt.month
df["quarter"] = df["order_date"].dt.quarter
# Calculate the dollar value of returned merchandise
# Use absolute value to represent returns as positive dollar amounts
returns_df["return_value"] = returns_df["unit_price"].abs() * returns_df["quantity_sold"]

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

# Identify the highest revenue category in each region
top_category_by_region = regional_category_revenue.groupby("region").idxmax()

print("\nTop revenue category by region:")
print(top_category_by_region)

# Chart 1: Revenue by product category and region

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
# Electronics leads the way in all four regions with $830,518.13 in total sales revenue, 
# accounting for 40.97% of sales revenue.

# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# Which categories get returned most, and what do returns cost?
# Calculate return count, quantity, and dollar value by category
returns_by_category = returns_df.groupby("product_category").agg(
    return_count=("return_value", "count"),
    units_returned=("quantity_sold", "sum"),
    total_return_value=("return_value", "sum")
)

# Calculate the total dollar value of all returns
total_returns = returns_df["return_value"].sum()
print("\nTotal dollar value of returns:")
print(f"${total_returns:,.2f}")

# Calculate each category's percentage of total return value
returns_by_category["percentage_of_return_value"] = (
    returns_by_category["total_return_value"] / total_returns * 100
)

# Rank categories by total dollar value of returns
returns_by_value = returns_by_category.sort_values(
    "total_return_value", ascending=False
)

print("\nCategories ranked by dollar value of returns:")
print(returns_by_value.round(2))

# Chart 2: Total return value by product category

plt.figure(figsize=(10, 6))

sns.barplot(
    data=returns_by_value.reset_index(),
    x="total_return_value",
    y="product_category",
    errorbar=None
)

plt.title("Furniture Accounts for 57% of Total Return Value")
plt.xlabel("Total Return Value ($)")
plt.ylabel("Product Category")
plt.tight_layout()
plt.savefig("charts/returns_by_category.png", dpi=300)
plt.show()

# Furniture accounts for 55 of the 147 total returns (37.41%).
# The value of those returns was $21,678.54 which represents 56.79%
# of the value of all return records.
# 
# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# Do corporate customers place bigger orders than Consumers?
# Filter data to include only Corporate and Consumer customers
customer_comparison = df[df["customer_segment"].isin(
    ["Corporate", "Consumer"]
)]

# Calculate purchase statistics by customer segment
segment_summary = customer_comparison.groupby("customer_segment").agg(
    order_count=("revenue", "count"),
    total_units=("quantity_sold", "sum"),
    total_revenue=("revenue", "sum"),
    average_quantity=("quantity_sold", "mean"),
    average_order_value=("revenue", "mean")
)

print("\nCustomer segment comparison:")
print(segment_summary.round(2))

# Calculate the percentage difference in average order value
consumer_average = float(segment_summary.at["Consumer", "average_order_value"])
corporate_average = float(segment_summary.at["Corporate", "average_order_value"])

value_difference = (
    (corporate_average - consumer_average) / consumer_average * 100
)

print("\nCorporate vs. Consumer average order value difference:")
print(f"{value_difference:.2f}%")

# Calculate the percentage difference in average quantity
consumer_quantity = float(segment_summary.at["Consumer", "average_quantity"])
corporate_quantity = float(segment_summary.at["Corporate", "average_quantity"])

quantity_difference = (
    (corporate_quantity - consumer_quantity) / consumer_quantity * 100
)

print("\nCorporate vs. Consumer average quantity difference:")
print(f"{quantity_difference:.2f}%")

# Chart 3: Average purchase value by customer segment

plt.figure(figsize=(8, 6))

ax = sns.barplot(
    data=segment_summary.reset_index(),
    x="customer_segment",
    y="average_order_value",
    errorbar=None
)

# Add dollar-value labels above each bar
ax.bar_label(ax.containers[0], fmt="$%.2f", padding=3)

plt.title("Corporate Customers Spend Twice as Much per Purchase")
plt.xlabel("Customer Segment")
plt.ylabel("Average Purchase Value ($)")
plt.ylim(0, 800)
plt.tight_layout()
plt.savefig("charts/customer_segment.png", dpi=300)
plt.show()

# Corporate customers spent an average of $648.67 per purchase compared to
# $317.53 for Consumers. While Consumer order count was higher, Corporate
# average quantities and order values were over double those of Consumers.
# ── 8. SAVE CLEAN DATA ────────────────────────────────────────

df.to_csv("data/clean_data.csv", index=False)
print("\nClean sales data saved to data/clean_data.csv")