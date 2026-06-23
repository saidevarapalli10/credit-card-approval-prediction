"""
Generates a realistic, synthetic credit card application dataset.

The original notebook loaded a private local file (C:\\Users\\HP\\Downloads\\archive.zip)
that referenced these exact column names. That file isn't available, so this script
creates a dataset with the same schema and realistic, internally-consistent relationships
(e.g. income varies by education/income type, approval depends on income/realty/education),
so every cell in the notebook -- and the web app -- runs end-to-end with sensible results.
"""

import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
N = 8000

genders = rng.choice(["M", "F"], size=N, p=[0.45, 0.55])
owned_car = rng.choice(["Y", "N"], size=N, p=[0.4, 0.6])
owned_realty = rng.choice(["Y", "N"], size=N, p=[0.62, 0.38])
total_children = rng.choice([0, 1, 2, 3, 4], size=N, p=[0.55, 0.22, 0.15, 0.06, 0.02])

income_types = rng.choice(
    ["Working", "Commercial associate", "Pensioner", "State servant", "Student"],
    size=N, p=[0.52, 0.23, 0.17, 0.07, 0.01]
)
education_types = rng.choice(
    ["Secondary / secondary special", "Higher education", "Incomplete higher",
     "Lower secondary", "Academic degree"],
    size=N, p=[0.66, 0.25, 0.05, 0.03, 0.01]
)
family_status = rng.choice(
    ["Married", "Single / not married", "Civil marriage", "Separated", "Widow"],
    size=N, p=[0.58, 0.2, 0.08, 0.09, 0.05]
)
housing_types = rng.choice(
    ["House / apartment", "With parents", "Municipal apartment",
     "Rented apartment", "Office apartment", "Co-op apartment"],
    size=N, p=[0.66, 0.14, 0.09, 0.06, 0.03, 0.02]
)

total_family_members = np.clip(
    total_children + rng.choice([1, 2], size=N, p=[0.35, 0.65]), 1, 7
)

years_of_working = np.round(np.clip(rng.normal(8, 6, size=N), 0, 45), 1)
years_of_working = np.where(income_types == "Pensioner", 0.0, years_of_working)
years_of_working = np.where(income_types == "Student", 0.0, years_of_working)

owned_mobile_phone = rng.choice([1, 0], size=N, p=[0.995, 0.005])

# --- Total_Income: base salary driven by education + income type, with noise ---
edu_base = {
    "Secondary / secondary special": 140000,
    "Higher education": 210000,
    "Incomplete higher": 165000,
    "Lower secondary": 110000,
    "Academic degree": 260000,
}
inctype_mult = {
    "Working": 1.0,
    "Commercial associate": 1.25,
    "Pensioner": 0.55,
    "State servant": 0.95,
    "Student": 0.35,
}

base = np.array([edu_base[e] for e in education_types], dtype=float)
mult = np.array([inctype_mult[t] for t in income_types], dtype=float)
noise = rng.lognormal(mean=0.0, sigma=0.28, size=N)
total_income = np.round(base * mult * noise, -2)
total_income = np.clip(total_income, 27000, 1800000)

df = pd.DataFrame({
    "Applicant_Gender": genders,
    "Owned_Car": owned_car,
    "Owned_Realty": owned_realty,
    "Total_Children": total_children,
    "Total_Income": total_income,
    "Income_Type": income_types,
    "Education_Type": education_types,
    "Family_Status": family_status,
    "Housing_Type": housing_types,
    "Total_Family_Members": total_family_members,
    "Years_of_Working": years_of_working,
    "Owned_Mobile_Phone": owned_mobile_phone,
})

# --- Status (target): 0 = approved, 1 = rejected, driven by a logistic score ---
edu_rank = df["Education_Type"].map({
    "Lower secondary": 0, "Secondary / secondary special": 1,
    "Incomplete higher": 2, "Higher education": 3, "Academic degree": 4,
}).astype(float)

income_z = (df["Total_Income"] - df["Total_Income"].mean()) / df["Total_Income"].std()

z = (
    0.55 * income_z
    + 0.45 * (df["Owned_Realty"] == "Y")
    + 0.25 * (df["Owned_Car"] == "Y")
    + 0.25 * (edu_rank - edu_rank.mean())
    - 0.06 * df["Total_Children"]
)
prob_approve = 1 / (1 + np.exp(-z))  # higher score -> higher approval prob
approved = rng.binomial(1, prob_approve)
df["Status"] = np.where(approved == 1, 0, 1)  # 0 = approved, 1 = rejected

# shuffle row order
df = df.sample(frac=1, random_state=7).reset_index(drop=True)

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
out_path = os.path.join(BASE_DIR, "data", "credit_card.csv")
os.makedirs(os.path.dirname(out_path), exist_ok=True)
df.to_csv(out_path, index=False)
print(f"Saved {len(df)} rows to {out_path}")
print(df["Status"].value_counts(normalize=True))
print(df.head())
