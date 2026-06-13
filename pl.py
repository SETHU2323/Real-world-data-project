import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# =========================
# LOAD DATASET
# =========================
# Replace with your dataset filename
df = pd.read_csv("sales.csv")

print("\n===== DATA PREVIEW =====")
print(df.head())

print("\n===== DATA INFO =====")
print(df.info())

# =========================
# DATA CLEANING
# =========================
print("\nMissing Values:")
print(df.isnull().sum())

df.drop_duplicates(inplace=True)

# Convert date column
df['Order Date'] = pd.to_datetime(df['Order Date'])

# =========================
# BASIC ANALYSIS
# =========================
print("\n===== BUSINESS INSIGHTS =====")

total_sales = df['Sales'].sum()
total_profit = df['Profit'].sum()

print("Total Sales :", round(total_sales, 2))
print("Total Profit:", round(total_profit, 2))

print("\nTop 5 Products by Sales")
print(df.groupby('Product')['Sales'].sum().sort_values(ascending=False).head())

print("\nSales by Category")
print(df.groupby('Category')['Sales'].sum())

print("\nProfit by Region")
print(df.groupby('Region')['Profit'].sum())

# =========================
# VISUALIZATION 1
# =========================
plt.figure(figsize=(8,5))

df.groupby('Category')['Sales'].sum().plot(kind='bar')

plt.title("Sales by Category")
plt.ylabel("Sales")
plt.tight_layout()
plt.show()

# =========================
# VISUALIZATION 2
# =========================
monthly_sales = df.groupby(df['Order Date'].dt.month)['Sales'].sum()

plt.figure(figsize=(8,5))
monthly_sales.plot(marker='o')

plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Sales")
plt.grid(True)
plt.tight_layout()
plt.show()

# =========================
# PREDICTION MODEL
# =========================
df['Month'] = df['Order Date'].dt.month
df['Day'] = df['Order Date'].dt.day
df['Year'] = df['Order Date'].dt.year

X = df[['Month', 'Day', 'Year']]
y = df['Sales']

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

predictions = model.predict(X_test)

# =========================
# MODEL EVALUATION
# =========================
mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("\n===== MODEL PERFORMANCE =====")
print("Mean Absolute Error:", round(mae, 2))
print("R2 Score:", round(r2, 2))

# =========================
# SAMPLE PREDICTION
# =========================
future_data = pd.DataFrame({
    'Month':[7],
    'Day':[1],
    'Year':[2026]
})

future_sales = model.predict(future_data)

print("\nPredicted Sales for 01-07-2026:")
print(round(future_sales[0], 2))

# =========================
# FINAL CONCLUSION
# =========================
print("\n===== CONCLUSION =====")
print("1. Dataset analyzed successfully.")
print("2. Sales and profit trends identified.")
print("3. Top-performing products and regions found.")
print("4. Visualizations generated.")
print("5. Linear Regression model used for sales prediction.")
print("6. Project completed successfully.")
