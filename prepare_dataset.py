
import pandas as pd

print("Downloading Cleveland Heart Disease Dataset...")

url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"

columns = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal", "num"
]

df = pd.read_csv(
    url,
    names=columns,
    na_values="?"
)

# Convert target into binary classification
df["target"] = (df["num"] > 0).astype(int)

# Remove original target column
df.drop(columns=["num"], inplace=True)

# Remove missing records
df.dropna(inplace=True)

# Save dataset
df.to_csv("cardiolens_heart_disease.csv", index=False)

print("\nDataset prepared successfully!")
print("Total records:", len(df))
print("Total columns:", len(df.columns))
print("\nTarget distribution:")
print(df["target"].value_counts())
print("\nDataset saved as cardiolens_heart_disease.csv")
