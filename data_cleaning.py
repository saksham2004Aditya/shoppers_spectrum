import pandas as pd

# Loading  dataset
df = pd.read_csv("online_retail.csv")

# Remove rows with missing CustomerID
df = df.dropna(subset=["CustomerID"])

# Remove cancelled invoices
df = df[~df["InvoiceNo"].astype(str).str.startswith("C")]

# Remove invalid quantities
df = df[df["Quantity"] > 0]

# Remove invalid prices
df = df[df["UnitPrice"] > 0]

# Check duplicates
df = df.drop_duplicates()

# Save cleaned dataset
df.to_csv("cleaned_dataset.csv", index=False)