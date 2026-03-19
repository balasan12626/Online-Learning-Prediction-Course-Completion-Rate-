import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load Dataset
df = pd.read_csv("online_learning_platform_usage_dataset.csv")

# Data Cleansing
df = pd.get_dummies(df, drop_first=True)
df.fillna(method='ffill', inplace=True)
df.drop_duplicates(inplace=True)

# Exploratory Data Analysis
plt.figure(figsize=(10,6))
sns.heatmap(df.corr(numeric_only=True), annot=True)
plt.title("Correlation Matrix")
plt.show()

df.hist(figsize=(12,10))
plt.show()

# Model Preparation
target = 'completion_rate_percent'
X = df.drop(target, axis=1)
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Training the Random Forest Regressor
rf = RandomForestRegressor(n_estimators=100)
rf.fit(X_train, y_train)

# Prediction and Evaluation
y_pred_rf = rf.predict(X_test)

def evaluate(y_test, y_pred):
    print("MAE:", mean_absolute_error(y_test, y_pred))
    print("MSE:", mean_squared_error(y_test, y_pred))
    print("R2 Score:", r2_score(y_test, y_pred))

print("\nRandom Forest Evaluation:")
evaluate(y_test, y_pred_rf)

# Feature Importance
importances = rf.feature_importances_
features = X.columns
feat_imp = pd.Series(importances, index=features)
feat_imp.sort_values().plot(kind='barh', figsize=(10,6))
plt.title("Feature Importance")
plt.show()

# Example Prediction
new_data = X.iloc[0:1]
prediction = rf.predict(new_data)
print("Predicted Completion Rate:", prediction)

# Visualization of Results
plt.scatter(y_test, y_pred_rf)
plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.title("Actual vs Predicted")
plt.show()
