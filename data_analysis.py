import pandas as pd

df = pd.read_csv("datasets/2019-Oct.csv", nrows=10000)


df = df.drop_duplicates()

df["price"] = pd.to_numeric(df["price"], errors="coerce")


df = df.dropna(subset=["user_id", "price"])
df = df[df["price"] > 0]


df["event_time"] = pd.to_datetime(df["event_time"], utc=True)


df.to_csv("cleaned_beauty_data.csv", index=False)

print("Final cleaned dataset:", df.shape)
print("Invalid prices:", (df["price"] <= 0).sum())
print("Remaining missing values:")
print(df.isnull().sum())

print("\nFinal data cleaning completed!")