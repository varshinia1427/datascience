
import pandas as pd
import numpy as np
import os
import json
from datetime import datetime
from sklearn.preprocessing import MinMaxScaler

os.makedirs("outputs", exist_ok=True)

file_path = "datasets/2019-Oct.csv"

df = pd.read_csv(file_path, nrows=10000)

print("Original Dataset Shape:", df.shape)

print("\nDataset Information:")
print(df.info())

print("\nFirst Five Records:")
print(df.head())

print("\nMissing Values:")
print(df.isnull().sum())

missing_before = df.isnull().sum()

duplicates = df.duplicated().sum()

df = df.drop_duplicates()

print("\nDuplicates Removed:", duplicates)
df["price"] = pd.to_numeric(df["price"], errors="coerce")

df = df[df["price"].notna() & (df["price"] > 0)]

for column in ["event_type", "brand", "category_code"]:
    df[column] = df[column].astype("string").str.strip()

df["event_type"] = df["event_type"].str.lower()

df["event_time"] = pd.to_datetime(
    df["event_time"],
    errors="coerce",
    utc=True
)


df = df.dropna(subset=["event_time"])
Q1 = df["price"].quantile(0.25)
Q3 = df["price"].quantile(0.75)

IQR = Q3 - Q1

lower_limit = Q1 - 1.5 * IQR
upper_limit = Q3 + 1.5 * IQR

outliers = df[
    (df["price"] < lower_limit) |
    (df["price"] > upper_limit)
]

outliers.to_csv(
    "outputs/price_outlier_records.csv",
    index=False
)

print("\nPrice Outliers Identified:", len(outliers))

df["event_date"] = df["event_time"].dt.date.astype(str)
df["event_hour"] = df["event_time"].dt.hour


scaler = MinMaxScaler()

df["normalized_price"] = scaler.fit_transform(
    df[["price"]]
)

df.to_csv(
    "outputs/beauty_wellness_cleaned.csv",
    index=False
)
summary = pd.DataFrame({
    "Column": df.columns,
    "Missing_Values": df.isnull().sum().values,
    "Data_Type": df.dtypes.astype(str).values
})

summary.to_csv(
    "outputs/data_quality_summary.csv",
    index=False
)


cleaning_log = {
    "project": "Beauty and Wellness Data Preprocessing",
    "execution_date": datetime.now().isoformat(),
    "original_rows": 10000,
    "final_rows": len(df),
    "duplicates_removed": int(duplicates),
    "price_outliers_identified": len(outliers),
    "missing_values_after_cleaning": int(df.isnull().sum().sum())
}

with open("outputs/cleaning_log.json", "w") as file:
    json.dump(cleaning_log, file, indent=4)



print("\n================================")
print("DATA PREPROCESSING COMPLETED")
print("================================")

print("Final Dataset Shape:", df.shape)

print("\nRemaining Missing Values:")
print(df.isnull().sum())

print("\nAll output files saved successfully!")
