
import pandas as pd
import numpy as np

rng = np.random.default_rng(42)
n = 1500

branches = [
    "Nagpur Central", "Pune City", "Mumbai West",
    "Nashik Main", "Aurangabad", "Delhi Central"
]
deposit_types = [
    "Savings", "Current", "Fixed Deposit", "Recurring Deposit"
]
revenue_sources = [
    "Interest Income", "Processing Fees", "Service Charges",
    "Commissions", "Investment Income"
]
segments = ["Retail", "SME", "Corporate", "Premium"]
channels = ["Branch", "Mobile Banking", "Internet Banking", "ATM"]

dates = rng.choice(pd.date_range("2025-01-01", "2026-09-30"), n)
deposits = rng.lognormal(11.5, 0.85, n)

source = rng.choice(
    revenue_sources, n, p=[0.45, 0.17, 0.16, 0.12, 0.10]
)
rates = {
    "Interest Income": 0.065,
    "Processing Fees": 0.008,
    "Service Charges": 0.004,
    "Commissions": 0.012,
    "Investment Income": 0.035
}

revenue = np.array([
    deposits[i] * rates[source[i]] * rng.uniform(0.65, 1.35)
    for i in range(n)
])
revenue = np.maximum(revenue, 50)
costs = revenue * rng.uniform(0.15, 0.65, n)

df = pd.DataFrame({
    "Transaction_ID": [f"RP-{i:05d}" for i in range(1, n + 1)],
    "Date": dates,
    "Branch": rng.choice(branches, n),
    "Deposit_Type": rng.choice(
        deposit_types, n, p=[0.40, 0.20, 0.27, 0.13]
    ),
    "Revenue_Source": source,
    "Customer_Segment": rng.choice(segments, n),
    "Channel": rng.choice(channels, n),
    "Deposit_Amount_INR": np.round(deposits, 2),
    "Revenue_INR": np.round(revenue, 2),
    "Estimated_Cost_INR": np.round(costs, 2)
})

df.to_excel("sample_revenuepulse_data.xlsx", index=False)
df.to_csv("sample_revenuepulse_data.csv", index=False)

print(f"Generated {len(df)} fictional records.")
print("Created sample_revenuepulse_data.xlsx")
print("Created sample_revenuepulse_data.csv")
print(df.head())
