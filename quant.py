import numpy as np
import pandas as pd

# ==================================================
# Emotional Contagion and User Engagement
# Sample Size = 150
# ==================================================

np.random.seed(42)

n = 150

# --------------------------------------------------
# LATENT VARIABLES
# --------------------------------------------------

# Emotional Exposure (Independent Variable)
EE = np.random.normal(4.0, 0.45, n)

# Emotional Contagion
EC = 0.75 * EE + np.random.normal(0, 0.25, n)

# Affective Dynamics
AD = 0.80 * EC + np.random.normal(0, 0.20, n)

# User Engagement
UEB = 0.45 * EC + 0.55 * AD + np.random.normal(0, 0.20, n)

# Standardize to Likert range
def scale_to_likert(x):
    x = (x - np.min(x)) / (np.max(x) - np.min(x))
    x = 1 + x * 4
    return np.clip(np.round(x, 0), 1, 5)

EE = scale_to_likert(EE)
EC = scale_to_likert(EC)
AD = scale_to_likert(AD)
UEB = scale_to_likert(UEB)

# --------------------------------------------------
# CREATE INDICATORS
# --------------------------------------------------

def create_items(latent, prefix, num_items):
    items = {}

    for i in range(1, num_items + 1):

        noise = np.random.normal(0, 0.35, n)

        item = latent + noise

        item = np.clip(np.round(item), 1, 5)

        items[f"{prefix}{i}"] = item

    return pd.DataFrame(items)

# Emotional Exposure (Q6-Q11)
EE_items = create_items(EE, "EE", 6)

# Emotional Contagion (Q12-Q17)
EC_items = create_items(EC, "EC", 6)

# User Engagement Behavior (Q18-Q24)
UEB_items = create_items(UEB, "UEB", 7)

# Affective Dynamics (Q25-Q30)
AD_items = create_items(AD, "AD", 6)

# --------------------------------------------------
# DEMOGRAPHICS
# --------------------------------------------------

Age = np.random.choice(
    ["Below 18", "18-25", "26-35", "36-45", "Above 45"],
    n,
    p=[0.15, 0.40, 0.25, 0.12, 0.08]
)

Gender = np.random.choice(
    ["Male", "Female", "Non-binary", "Prefer not to say"],
    n,
    p=[0.52, 0.42, 0.03, 0.03]
)

Usage = np.random.choice(
    ["Less than 1 hour",
     "1-2 hours",
     "3-4 hours",
     "5-6 hours",
     "More than 6 hours"],
    n,
    p=[0.10,0.20,0.35,0.20,0.15]
)

Platform = np.random.choice(
    ["Facebook",
     "Instagram",
     "X",
     "YouTube",
     "LinkedIn",
     "Other"],
    n,
    p=[0.15,0.35,0.10,0.25,0.10,0.05]
)

Years = np.random.choice(
    ["Less than 1 year",
     "1-3 years",
     "4-6 years",
     "7-10 years",
     "More than 10 years"],
    n,
    p=[0.05,0.20,0.25,0.25,0.25]
)

demo = pd.DataFrame({
    "Age": Age,
    "Gender": Gender,
    "SocialMediaUsage": Usage,
    "Platform": Platform,
    "YearsUsingSocialMedia": Years
})

# --------------------------------------------------
# FINAL DATASET
# --------------------------------------------------

dataset = pd.concat([
    demo,
    EE_items,
    EC_items,
    UEB_items,
    AD_items
], axis=1)

# Save
dataset.to_excel(
    "Emotional_Contagion_PLS_SEM_150.xlsx",
    index=False
)

print(dataset.head())

print("\nDataset Shape:", dataset.shape)
print("File Saved Successfully")