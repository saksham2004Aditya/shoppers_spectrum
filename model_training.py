# =====================================================
# IMPORTING LIBRARIES
# =====================================================

import warnings
warnings.filterwarnings("ignore")

import os
import joblib
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity
 # creating folder automatically
os.makedirs("models", exist_ok=True)
os.makedirs("plots", exist_ok=True)

# =====================================================
# LOADING DATASET
# =====================================================

DATA_PATH = "data/online_retail.csv"

df = pd.read_csv(DATA_PATH, encoding="ISO-8859-1")

print("=" * 50)
print("Dataset Loaded Successfully")
print("=" * 50)

print(df.head())

print("\nDataset Shape :", df.shape)


# =====================================================
# DATA CLEANING
# =====================================================

print("\n" + "=" * 50)
print("DATA CLEANING STARTED")
print("=" * 50)

# Shape before cleaning
print(f"\nOriginal Shape : {df.shape}")

# Remove rows with missing CustomerID
df = df.dropna(subset=["CustomerID"])

print(f"\nAfter Removing Missing CustomerID : {df.shape}")

# Remove rows with missing Description
df = df.dropna(subset=["Description"])

print(f"After Removing Missing Description : {df.shape}")

# Remove cancelled invoices
df = df[~df["InvoiceNo"].astype(str).str.startswith("C")]

print(f"After Removing Cancelled Invoices : {df.shape}")

# Remove zero or negative quantities
df = df[df["Quantity"] > 0]

print(f"After Removing Invalid Quantity : {df.shape}")

# Remove zero or negative prices
df = df[df["UnitPrice"] > 0]

print(f"After Removing Invalid Prices : {df.shape}")

# Remove duplicates
duplicates = df.duplicated().sum()
print(f"\nDuplicate Rows Found : {duplicates}")

df = df.drop_duplicates()

print(f"After Removing Duplicates : {df.shape}")

# Convert CustomerID into integer
df["CustomerID"] = df["CustomerID"].astype(int)

# Convert InvoiceDate into datetime
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

# Create Total Amount column
df["TotalPrice"] = df["Quantity"] * df["UnitPrice"]

print("\nCleaning Completed Successfully!")

print("\nFinal Dataset Shape :", df.shape)

# Save cleaned dataset
df.to_csv("data/cleaned_dataset.csv", index=False)

print("\nCleaned Dataset Saved Successfully!")
# =====================================================
#CHECKING MISSING VALUES, DUPLICATES, COLUMN NAMES AND DATASET INFO
# =====================================================
print("\nmissing values in each column:\n", df.isnull().sum())


print("\nDuplicate Rows :", df.duplicated().sum())


print("\nColumn Names")
print(df.columns)

print("\nDataset Info:")
print(df.info())

# =====================================================
# HELPER FUNCTION TO SAVE PLOTS
# =====================================================

def save_plot(filename):
    plt.tight_layout()
    plt.savefig(f"plots/{filename}", dpi=300)
    plt.close()

# =====================================================
# DATASET OVERVIEW
# =====================================================

print("\n" + "="*50)
print("DATASET OVERVIEW")
print("="*50)

print(f"Total Transactions : {len(df):,}")
print(f"Unique Customers   : {df['CustomerID'].nunique():,}")
print(f"Unique Products    : {df['Description'].nunique():,}")
print(f"Countries          : {df['Country'].nunique():,}")
print(f"Total Revenue      : £{df['TotalPrice'].sum():,.2f}")

# =====================================================
# TOP COUNTRIES
# =====================================================

country_sales = (
    df.groupby("Country")["TotalPrice"]
      .sum()
      .sort_values(ascending=False)
      .head(10)
)

plt.figure(figsize=(10,6))
country_sales.plot(kind="bar", color="skyblue")
plt.title("Top 10 Countries by Revenue")
plt.xlabel("Country")
plt.ylabel("Revenue (£)")
plt.xticks(rotation=45)

save_plot("top_countries.png")

# =====================================================
# TOP PRODUCTS
# =====================================================

top_products = (
    df.groupby("Description")["Quantity"]
      .sum()
      .sort_values(ascending=False)
      .head(10)
)

plt.figure(figsize=(12,6))
top_products.plot(kind="bar", color="orange")

plt.title("Top 10 Selling Products")
plt.xlabel("Product")
plt.ylabel("Quantity Sold")

save_plot("top_products.png")

# =====================================================
# MONTHLY SALES
# =====================================================

df["Month"] = df["InvoiceDate"].dt.to_period("M").astype(str)

monthly_sales = (
    df.groupby("Month")["TotalPrice"]
      .sum()
)

plt.figure(figsize=(14,6))

monthly_sales.plot(marker="o")

plt.title("Monthly Revenue Trend")
plt.xlabel("Month")
plt.ylabel("Revenue (£)")

plt.xticks(rotation=45)

save_plot("monthly_sales.png")

# =====================================================
# REVENUE DISTRIBUTION
# =====================================================

plt.figure(figsize=(8,6))

plt.hist(df["TotalPrice"], bins=60)

plt.title("Revenue Distribution")

plt.xlabel("Total Price")

plt.ylabel("Frequency")

save_plot("revenue_distribution.png")

# =====================================================
# QUANTITY DISTRIBUTION
# =====================================================

plt.figure(figsize=(8,6))

plt.hist(df["Quantity"], bins=50)

plt.title("Quantity Distribution")

plt.xlabel("Quantity")

plt.ylabel("Frequency")

save_plot("quantity_distribution.png")


# =====================================================
# TOP CUSTOMERS
# =====================================================

top_customers = (
    df.groupby("CustomerID")["TotalPrice"]
      .sum()
      .sort_values(ascending=False)
      .head(10)
)

plt.figure(figsize=(12,6))

top_customers.plot(kind="bar", color="green")

plt.title("Top 10 Customers")

plt.xlabel("Customer ID")

plt.ylabel("Total Spend (£)")

save_plot("top_customers.png")

# =====================================================
# HEATMAP
# =====================================================

import seaborn as sns

plt.figure(figsize=(8,6))

sns.heatmap(
    df[["Quantity","UnitPrice","TotalPrice"]].corr(),
    annot=True,
    cmap="Blues"
)

plt.title("Correlation Heatmap")

save_plot("heatmap.png")

print("\nEDA Completed Successfully!")
print("Graphs saved inside plots/ folder.")

# ==========================================================
# RFM FEATURE ENGINEERING
# ==========================================================

print("\n" + "="*60)
print("RFM FEATURE ENGINEERING")
print("="*60)

# Latest purchase date in dataset
snapshot_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

# Create RFM Table
rfm = df.groupby("CustomerID").agg({
    "InvoiceDate": lambda x: (snapshot_date - x.max()).days,
    "InvoiceNo": "nunique",
    "TotalPrice": "sum"
})

# Rename Columns
rfm.rename(columns={
    "InvoiceDate": "Recency",
    "InvoiceNo": "Frequency",
    "TotalPrice": "Monetary"
}, inplace=True)

print("\nRFM Dataset Created Successfully!")

print(rfm.head())

print("\nRFM Shape :", rfm.shape)

# Save RFM Dataset
rfm.to_csv("data/rfm_dataset.csv")

print("\nRFM Dataset Saved!")



# ==========================================================
# STANDARDIZATION
# ==========================================================

print("\n" + "="*60)
print("STANDARDIZING RFM FEATURES")
print("="*60)

scaler = StandardScaler()

rfm_scaled = scaler.fit_transform(rfm)

print("Scaling Completed!")

# Save Scaler
joblib.dump(scaler, "models/scaler.pkl")

print("Scaler Saved Successfully!")

# ==========================================================
# ELBOW METHOD
# ==========================================================

print("\n" + "="*60)
print("FINDING OPTIMAL NUMBER OF CLUSTERS")
print("="*60)

inertia = []

K = range(2,11)

for k in K:

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    model.fit(rfm_scaled)

    inertia.append(model.inertia_)

plt.figure(figsize=(8,5))

plt.plot(K,inertia,marker='o')

plt.title("Elbow Method")

plt.xlabel("Number of Clusters")

plt.ylabel("Inertia")

save_plot("elbow_curve.png")

print("Elbow Curve Saved!")



# ==========================================================
# SILHOUETTE SCORE
# ==========================================================

print("\nCalculating Silhouette Scores...\n")

best_score = -1

best_k = 2

for k in range(2,11):

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(rfm_scaled)

    score = silhouette_score(rfm_scaled,labels)

    print(f"K = {k}  --->  Score = {score:.4f}")

    if score > best_score:

        best_score = score

        best_k = k

print("\nBest K :",best_k)

print("Best Score :",best_score)



# ==========================================================
# FINAL KMEANS MODEL
# ==========================================================

print("\nTraining Final KMeans Model...")

kmeans = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)
rfm["Cluster"] = kmeans.fit_predict(rfm_scaled)

print("Model Training Completed!")

joblib.dump(kmeans,"models/kmeans.pkl")

print("KMeans Model Saved!")


# ==========================================================
# CLUSTER SUMMARY
# ==========================================================

cluster_summary = rfm.groupby("Cluster").mean()

print("\nCluster Summary")

print(cluster_summary)



# ==========================================================
# CLUSTER LABELS
# ==========================================================

sorted_clusters = cluster_summary.sort_values(
    by="Monetary",
    ascending=False
).index

labels = {}

labels[sorted_clusters[0]] = "High Value"

labels[sorted_clusters[1]] = "Regular"

labels[sorted_clusters[2]] = "Occasional"

if len(sorted_clusters)==4:

    labels[sorted_clusters[3]] = "At Risk"

elif len(sorted_clusters)==5:

    labels[sorted_clusters[3]] = "Low Value"

    labels[sorted_clusters[4]] = "At Risk"



rfm["Customer Segment"] = rfm["Cluster"].map(labels)

print("\nCustomer Segments Assigned!")



# ==========================================================
# SAVE CUSTOMER SEGMENTS
# ==========================================================

rfm.to_csv("data/customer_segments.csv")

print("Customer Segments Saved!")



# ==========================================================
# CLUSTER VISUALIZATION
# ==========================================================

plt.figure(figsize=(10,7))

sns.scatterplot(

    data=rfm,

    x="Recency",

    y="Monetary",

    hue="Customer Segment",

    palette="Set2",

    s=80

)

plt.title("Customer Segments")

save_plot("customer_clusters.png")

print("Cluster Plot Saved!")



# ==========================================================
# FINAL OUTPUT
# ==========================================================

print("\n"+"="*60)

print("CUSTOMER SEGMENT COUNTS")

print("="*60)

print(rfm["Customer Segment"].value_counts())

print("\n")

print(rfm.head())

print("\nEverything Completed Successfully!")

# ==========================================================
# PRODUCT RECOMMENDATION SYSTEM
# ==========================================================

print("\n" + "="*60)
print("BUILDING PRODUCT RECOMMENDATION SYSTEM")
print("="*60)

# Create Customer-Product Matrix
customer_product_matrix = df.pivot_table(
    index="CustomerID",
    columns="Description",
    values="Quantity",
    aggfunc="sum",
    fill_value=0
)

print("\nCustomer Product Matrix Created Successfully!")
print("Matrix Shape :", customer_product_matrix.shape)

print("\nCalculating Product Similarity...")

product_similarity = cosine_similarity(customer_product_matrix.T)

print("Similarity Calculation Completed!")

similarity_df = pd.DataFrame(
    product_similarity,
    index=customer_product_matrix.columns,
    columns=customer_product_matrix.columns
)

print("Similarity DataFrame Created!")

# Save Product Similarity Model
joblib.dump(
    similarity_df,
    "models/product_similarity.pkl"
)

# Save Customer Product Matrix
joblib.dump(
    customer_product_matrix,
    "models/customer_product_matrix.pkl"
)

print("\nModels Saved Successfully!")
print("product_similarity.pkl")
print("customer_product_matrix.pkl")

# ==========================================================
# PRODUCT RECOMMENDATION FUNCTION
# ==========================================================

def recommend_products(product_name, top_n=5):

    product_name = product_name.upper()

    products_upper = similarity_df.index.str.upper()

    if product_name not in products_upper:
        return ["Product Not Found"]

    actual_product = similarity_df.index[
        products_upper == product_name
    ][0]

    recommendations = (
        similarity_df[actual_product]
        .sort_values(ascending=False)
        .iloc[1:top_n+1]
    )

    return recommendations.index.tolist()

print("\n" + "="*60)
print("TESTING RECOMMENDATION SYSTEM")
print("="*60)

sample_product = df["Description"].iloc[0]

print("Sample Product :", sample_product)

recommendations = recommend_products(sample_product)

print("\nRecommended Products:")

for i, product in enumerate(recommendations, start=1):
    print(f"{i}. {product}")

    print("\n" + "="*60)
print("MODEL TRAINING COMPLETED SUCCESSFULLY")
print("="*60)