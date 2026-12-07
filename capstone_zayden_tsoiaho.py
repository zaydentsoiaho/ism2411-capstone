"""
ISM2411 Capstone - Retail Sales Analysis
Author: Zayden Tsoiaho
Date: December 6, 2026

Business Questions:
1. Which product categories rely most on Corporate customers
   for their positive-sales revenue?

2. Which region has the highest return dollars relative to
   positive sales revenue, and does it also have the largest
   total dollar value of returns?

3. Which customer segment buys the most units per sales line,
   on average?

AI Disclosure:
I used ChatGPT to help with debugging the code lines when I ran into trouble
and Claude to help ensure that my graphs looked accurate 

"""
import pandas as pd
import matplotlib.pyplot as plt

# ── 1. LOAD ───────────────────────────────────────────────────

DATA_FILE = "data/capstone_retail.csv"
df = pd.read_csv(DATA_FILE)

print("Raw shape:", df.shape)
print(df.head())
df.info()

print("\nMissing values:")
print(df.isnull().sum())

print("\nNumeric summary:")
print(df.describe())

print("\nProduct categories:")
print(df["Product Category"].value_counts())

print("\nExact duplicate rows:")
print(df.duplicated().sum())

# ── 2. CLEAN ──────────────────────────────────────────────────

#Inital Observations: 
# The dataset has 5,000 rows of data and 6 columns of information 
# There are 40 exact duplicate rows.
# There are 17 missing dates, 134 missing regions, and 107 missing quanties pre-cleaning.
# Some dates are invalid or written in different formats.
# Prices contain dollar signs and commas and negatives mean returns.
# Cateogies have inconsistant capitalization, spaces, and typos
# Quanties have 24 zeros and 3 placeholder values at 9999

# Standardize column names for consistent references.
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Remove exact duplicates before changing values so the duplicated
# records don't inflate the sales or return totals.
df = df.drop_duplicates().copy()

#Parse the different valid date formats and invalid dates turn into NaT
df["order_date"] = pd.to_datetime(
    df["order_date"],
    format="mixed",
    errors="coerce"
)

# Keep the dated 2025 records to difine the reporting timeline.
#The results descdibe the sample and not every original row. 
df = df.dropna(subset=["order_date"]).copy()
df = df[df["order_date"].dt.year == 2025].copy()

#Convert the currency text to numbers and keep minus signs (if needed).
df["unit_price"] = df["unit_price"].str.replace(
    "$", "", regex=False
)

df["unit_price"] = df["unit_price"].str.replace(
    ",", "", regex=False
).astype(float)

# Remove the issing quantities instead of estimating since 
# Question 3 measures the actual units purchased per sales line.
# The limitation is rows with missing quantities may differ from the others.

df = df.dropna(subset=["quantity_sold"]).copy()

#Remove the zero quantties and the assignment's 9999 placeholder.
#Neither represents a valid completed sale or return quantity. 
df = df[
    (df["quantity_sold"] > 0)
    & (df["quantity_sold"] != 9999)
].copy()

#Standardize category case and spaces, then fix the typos 
df["product_category"] = (
    df["product_category"].str.strip().str.title()
)

df["product_category"] = df["product_category"].replace(
    {
        "Electronix": "Electronics",
        "Furnitu Re": "Furniture"
    }
)

# Retaining missing regions records for nonregional questions.
# Do not guess locations and exclude Unknown from Question 2 only.
df["region"] = df["region"].fillna("Unknown")

# Keep negative prices because returns are factored for Question 2.

print("\nClean shape:", df.shape)

print("\nMissing values after cleaning:")
print(df.isnull().sum())

# ── 3. DERIVED COLUMNS ────────────────────────────────────────

df["revenue"] = df["unit_price"] * df["quantity_sold"]
df["month"] = df["order_date"].dt.month
df["quarter"] = df["order_date"].dt.quarter

# Separate sales and returns without deleting valid returns.
sales = df[df["unit_price"] > 0].copy()
returns = df[df["unit_price"] < 0].copy()

# Express refunds as positive dollar amounts for comparison.
returns["return_dollars"] = -returns["revenue"]

# ── 4. DESCRIPTIVE SUMMARY ────────────────────────────────────────

print("\nDescriptive statistics after cleaning:")
print(df.describe())

print("\nNet revenue by region, including Unknown:")
print(
    df.groupby("region")["revenue"]
    .sum()
    .sort_values(ascending=False)
)

print("\nPositive-sales revenue:")
print(round(sales["revenue"].sum(), 2))

print("\nReturn dollars:")
print(round(returns["return_dollars"].sum(), 2))

print("\nNet revenue:")
print(round(df["revenue"].sum(), 2))

# ── 5. BUSINESS QUESTION #1 ────────────────────────────────────────

# Which product categories rely most on Corporate customers for their positive-sales revenue?

category_sales = (
    sales.groupby("product_category")["revenue"].sum()
)

corporate_sales = sales[
    sales["customer_segment"] == "Corporate"
]

corporate_by_category = (
    corporate_sales.groupby("product_category")["revenue"].sum()
)

# Divide the corporate sales by the total positive sales in each category.
corporate_share = (
    corporate_by_category / category_sales
) * 100

corporate_share = corporate_share.sort_values(ascending=False)

print("\nQ1: Corporate share of category sales revenue (%):")
print(corporate_share.round(2))

corporate_share.plot(
    kind="bar",
    figsize=(10, 6),
    color="steelblue"
)

plt.title("Corporate Share of Sales Revenue by Product Category")
plt.xlabel("Product category")
plt.ylabel("Corporate share of positive-sales revenue (%)")
plt.xticks(rotation=45, ha="right")
plt.ylim(0, 100)
plt.tight_layout()

plt.savefig(
    "charts/q1_corporate_share.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
plt.close()

# Results: Appliances receives 51.56% of its positive-sales revenue from Corporate customers, the highest portion among the categories.

# ── 6. BUSINESS QUESTION #2 ────────────────────────────────────────

# Which region has the highest return dollars relative to positive sales revenue, 
# and does it also have the largest total dollar value of returns?

# The unknown regions cannot be assigned to a specific area like North, South, East, or West.
regional_sales = sales[sales["region"] != "Unknown"]
regional_returns = returns[returns["region"] != "Unknown"]

sales_by_region = (
    regional_sales.groupby("region")["revenue"].sum()
)

returns_by_region = (
    regional_returns.groupby("region")["return_dollars"].sum()
)

return_share = (
    returns_by_region / sales_by_region
) * 100

return_share = return_share.sort_values(ascending=False)

print("\nQ2: Return dollars as a percentage of positive-sales revenue:")
print(return_share.round(2))

# This compares the recorded refund dollars with the sales dollars.
# It is not the percentage of orders returned, since the dataset
# does not connect returns to their original orders.
return_share.plot(
    kind="bar",
    figsize=(8, 5),
    color="darkorange"
)

plt.title("Return Dollars Relative to Sales by Region")
plt.xlabel("Region (known locations only)")
plt.ylabel("Return dollars / positive-sales revenue (%)")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    "charts/q2_return_share.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
plt.close()

# Results show that the South has the highest refund to sales dollar ratio at 2.27%.

# The second chart shows absolute dollar impact for the same question.
returns_by_region = returns_by_region.sort_values(ascending=False)

print("\nQ2: Total return dollars by region:")
print(returns_by_region.round(2))

returns_by_region.plot(
    kind="bar",
    figsize=(8, 5),
    color="indianred"
)

plt.title("Total Return Dollars by Region")
plt.xlabel("Region (known locations only)")
plt.ylabel("Return dollars (USD)")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    "charts/q2_return_dollars.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
plt.close()

# Finding: South also has the largest refund total with a refund of $13,792.53.

# ── 7. BUSINESS QUESTION #3 ────────────────────────────────────────

#Which customer segment buys the most units per sales line, on average?

# We use positive sales only so returns are not counted as purchases.
average_quantity = (
    sales.groupby("customer_segment")["quantity_sold"].mean()
)

average_quantity = average_quantity.sort_values(ascending=False)

print("\nQ3: Average units purchased per sales line:")
print(average_quantity.round(2))

average_quantity.plot(
    kind="bar",
    figsize=(8, 5),
    color="seagreen"
)

plt.title("Average Units Purchased per Sales Line by Customer Segment")
plt.xlabel("Customer segment (positive sales only)")
plt.ylabel("Average units per sales line")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    "charts/q3_average_quantity.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
plt.close()

# Results ahow that corporate customers average 5.43 units per sales line,
# In comparison with 2.77 for Home Office and 2.59 for Consumer customers.
# Each row is an order line, so these aren't whole order averages.

# ── 8. SAVE THE CLEANED DATA ────────────────────────────────────────

df.to_csv("data/clean_data.csv", index=False)

print("\nClean data saved to data/clean_data.csv.")
print("Four PNG charts saved to charts/.")
print("Script finished successfully.")