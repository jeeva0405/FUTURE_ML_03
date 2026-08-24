import pandas as pd
import numpy as np

np.random.seed(42)

n = 1000

df = pd.DataFrame({
    "customer_id": [f"C{i:04d}" for i in range(1, n + 1)],
    "gender": np.random.choice(["Male", "Female"], n),
    "age": np.random.randint(18, 70, n),
    "tenure": np.random.randint(1, 73, n),
    "monthly_charges": np.round(np.random.uniform(30, 120, n), 2),
})

df["total_charges"] = np.round(
    df["monthly_charges"] * df["tenure"], 2
)

df["contract_type"] = np.random.choice(
    ["Month-to-month", "One year", "Two year"],
    n,
    p=[0.55, 0.25, 0.20]
)

df["internet_service"] = np.random.choice(
    ["DSL", "Fiber optic", "No"],
    n,
    p=[0.35, 0.50, 0.15]
)

df["tech_support"] = np.random.choice(
    ["Yes", "No"],
    n,
    p=[0.35, 0.65]
)

df["online_security"] = np.random.choice(
    ["Yes", "No"],
    n,
    p=[0.40, 0.60]
)

df["payment_method"] = np.random.choice(
    [
        "Electronic check",
        "Credit card",
        "Bank transfer",
        "Mailed check"
    ],
    n
)

# Generate realistic churn
probability = (
    0.10
    + (df["contract_type"] == "Month-to-month") * 0.25
    + (df["internet_service"] == "Fiber optic") * 0.10
    + (df["tech_support"] == "No") * 0.08
    + (df["online_security"] == "No") * 0.08
    + (df["tenure"] < 12) * 0.15
    + (df["monthly_charges"] > 80) * 0.08
)

probability = np.clip(probability, 0, 0.90)

df["churn"] = np.where(
    np.random.random(n) < probability,
    "Yes",
    "No"
)

# Save
df.to_csv("data/customer_churn.csv", index=False)

print("Dataset created successfully!")
print("Shape:", df.shape)
print("\nChurn distribution:")
print(df["churn"].value_counts())
print("\nMissing values:")
print(df.isnull().sum())