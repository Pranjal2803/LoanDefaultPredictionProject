import pandas as pd
from sklearn.tree import DecisionTreeClassifier
import pickle

# Load dataset
df = pd.read_csv("loan_default.csv")

# Remove missing values
df.dropna(inplace=True)

# Encode categorical variables
df["Gender"] = df["Gender"].replace({"Female": 0, "Male": 1})
df["EmploymentStatus"] = df["EmploymentStatus"].replace({"Unemployed": 1, "Self-employed": 2, "Full-time": 3, "Part-time": 4})
df["MaritalStatus"] = df["MaritalStatus"].replace({"Single": 1, "Married": 2, "Divorced": 3, "Widowed": 4})
df["Defaulted"] = df["Defaulted"].replace({"Yes": 1, "No": 0})

# Drop CustomerID
df.drop("CustomerID", axis=1, inplace=True)

# Define features (X) and target (y)
X = df.drop("Defaulted", axis=1)
y = df["Defaulted"]

# Train model
model = DecisionTreeClassifier()
model.fit(X, y)

# Save model
pickle.dump(model, open("trained_model.pkl", "wb"))

