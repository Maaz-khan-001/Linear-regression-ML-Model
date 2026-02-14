
# Linear Regression
# Dataset: California housing

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# step 1: Load built in Dataset

housing = fetch_california_housing(as_frame=True)
df = housing.frame

print("Dataset shape:", df.shape)
print("First 5 rows:\n", df.head())


# step 3:  Data Inspection

print("Missing values:\n", df.isnull().sum())
print("Summary statistics:\n", df.describe())
print("Column names:\n", df.columns)


# step 4: Exploratory Data Analysis

plt.figure(figsize=(8, 6))
sns.scatterplot(x="MedInc", y="MedHouseVal", data=df, alpha=0.4)
plt.title("Median Income vs House Value")
plt.xlabel("Median Income")
plt.ylabel("Median House Value")
plt.tight_layout()
plt.show()


# 5 Feature Selection

X = df[["MedInc"]]          # Single feature (baseline model)
y = df["MedHouseVal"]       # Target variable


# 6: Train-Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# 6. Model Training

model = LinearRegression()
model.fit(X_train, y_train)


# 7. Predictions
y_pred = model.predict(X_test)

# 8: Evaluation

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Model Performance:")
print(f"Mean Absolute Error (MAE): {mae:.3f}")
print(f"Mean Squared Error (MSE): {mse:.3f}")
print(f"R² Score: {r2:.3f}")

# 9. Actual vs Predicted Plot

plt.figure(figsize=(6, 6))
sns.scatterplot(x=y_test, y=y_pred, alpha=0.5)
plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    color="red",
    linewidth=2
)
plt.title("Actual vs Predicted House Values")
plt.xlabel("Actual Values")
plt.ylabel("Predicted Values")
plt.tight_layout()
plt.show()


# 10. Feature Importance

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": model.coef_
})

print("Feature Importance:")
print(feature_importance)
