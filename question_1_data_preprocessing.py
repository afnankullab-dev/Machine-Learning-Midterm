# Question 1: Data Preprocessing and Feature Engineering

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

data = {
    "Age": [22, 25, np.nan, 35, 40, 28, 50, 45, 30, np.nan],
    "Salary": [2500, 3000, 4000, np.nan, 6000, 3500, 8000, 7500, 4200, 5000],
    "Experience": [1, 2, 3, 8, 12, 4, 20, 15, 5, 7],
    "Purchased": [0, 0, 0, 1, 1, 0, 1, 1, 0, 1]
}

df = pd.DataFrame(data)

# 1. Identify missing values
print("Missing values:")
print(df.isnull().sum())

# 2. Replace missing numerical values using the median
df["Age"] = df["Age"].fillna(df["Age"].median())
df["Salary"] = df["Salary"].fillna(df["Salary"].median())

# 3. Detect outliers using the IQR method
for col in ["Age", "Salary", "Experience"]:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]

    print(f"\\nOutliers in {col}:")
    print(outliers if not outliers.empty else "No outliers found.")



# 4. Create the new feature using the original salary
df["Salary_Per_Experience"] = df["Salary"] / df["Experience"]



# 5. Normalize Age and Salary using MinMaxScaler
scaler = MinMaxScaler()
df[["Age", "Salary"]] = scaler.fit_transform(df[["Age", "Salary"]])

print("\\nDataset after preprocessing:")
print(df)


# 6. Separate input features and target variable
X = df.drop("Purchased", axis=1)
y = df["Purchased"]

print("\\nInput features (X):")
print(X)

print("\\nTarget variable (y):")
print(y)
