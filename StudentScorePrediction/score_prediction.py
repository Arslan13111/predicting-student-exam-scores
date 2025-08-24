import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error, r2_score

df = pd.read_csv('StudentPerformanceFactors.csv')
df.columns = df.columns.str.strip()

print("\n Columns:", df.columns.tolist())

X_col = 'Hours_Studied'
y_col = 'Exam_Score'

if X_col not in df.columns or y_col not in df.columns:
    raise ValueError(f" Required columns '{X_col}' or '{y_col}' not found in dataset.")

df = df[[X_col, y_col]].dropna()

sns.set(style="whitegrid")
sns.scatterplot(x=X_col, y=y_col, data=df)
plt.title('Hours Studied vs Exam Score')
plt.xlabel('Hours Studied')
plt.ylabel('Exam Score')
plt.grid(True)
plt.tight_layout()
plt.show()

X = df[[X_col]]
y = df[y_col]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

lr_model = LinearRegression()
lr_model.fit(X_train, y_train)
y_pred = lr_model.predict(X_test)

comparison = pd.DataFrame({'Actual': y_test.values, 'Predicted': y_pred})
print("\n Actual vs Predicted (Linear Regression):\n", comparison)

print("\n Linear Regression Performance:")
print("Mean Squared Error:", round(mean_squared_error(y_test, y_pred), 2))
print("R2 Score:", round(r2_score(y_test, y_pred), 3))

plt.figure(figsize=(8, 5))
plt.scatter(X_test, y_test, color='blue', label='Actual')
plt.plot(X_test, y_pred, color='red', linewidth=2, label='Predicted')
plt.title('Linear Regression: Actual vs Predicted')
plt.xlabel('Hours Studied')
plt.ylabel('Exam Score')
plt.legend()
plt.tight_layout()
plt.show()

poly = PolynomialFeatures(degree=2)
X_poly = poly.fit_transform(X)

X_train_poly, X_test_poly, y_train_poly, y_test_poly = train_test_split(X_poly, y, test_size=0.2, random_state=42)

poly_model = LinearRegression()
poly_model.fit(X_train_poly, y_train_poly)
y_poly_pred = poly_model.predict(X_test_poly)

print("\n Polynomial Regression Performance:")
print("R2 Score:", round(r2_score(y_test_poly, y_poly_pred), 3))

X_range = np.linspace(X.min(), X.max(), 100).reshape(-1, 1)
X_range_poly = poly.transform(X_range)
y_range_pred = poly_model.predict(X_range_poly)

plt.figure(figsize=(8, 5))
plt.scatter(X, y, color='gray', label='Original Data')
plt.plot(X_range, y_range_pred, color='green', linewidth=2, label='Polynomial Fit')
plt.title('Polynomial Regression Curve')
plt.xlabel('Hours Studied')
plt.ylabel('Exam Score')
plt.legend()
plt.tight_layout()
plt.show()
