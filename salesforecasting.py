
# **Sales Forecasting**

## 1. Data Loading and Setup
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import xgboost as xgb
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

path = 'Walmart_Sales.csv'
df = pd.read_csv(path)

## 2. Data Exploration

### 2.1. Data Overview


df.head()

df.tail()

df.info()

df.describe()

df['Date'].head()

df = df.sort_values('Date')

df.isnull().sum()

"""### 2.2. Time Series Analysis of Weekly Sales"""

df['Date'] = pd.to_datetime(df['Date'],format='%d-%m-%Y')

print(df[['Date']].head())
print("\nData type of Date column:", df['Date'].dtype)

Sales_per_week = df.groupby('Date')['Weekly_Sales'].sum()
Sales_per_week.head()

plt.figure(figsize=(10,5))
plt.plot(Sales_per_week.index, Sales_per_week.values ,color = 'blue', linewidth = 2)
plt.title("Total Weekly Sales Over Time", fontsize=14)
plt.xlabel("Date")
plt.ylabel("Total Weekly Sales")
plt.grid(True)
plt.show()

"""### 2.3. Store Performance Analysis"""

store_sales = df.groupby('Store')['Weekly_Sales'].mean().sort_values(ascending=False)
store_sales.head()

plt.figure(figsize=(10,6))
store_sales.plot(kind='bar', color='blue')
plt.title("Average Weekly Sales per Store")
plt.xlabel("Store")
plt.ylabel("Average Weekly Sales")
plt.grid(True)
plt.show()

sales_per_store = df.groupby('Store')['Weekly_Sales'].sum()
sales_per_store.head()

plt.figure(figsize=(10,5))
plt.bar(sales_per_store.index, sales_per_store.values, color = 'blue',linewidth=2)
plt.title("Total Weekly Sales Per Store", fontsize=14)
plt.xlabel("Store")
plt.ylabel("Total Weekly Sales")
plt.grid(True)
plt.show()

"""### 2.4. Monthly Sales Trend"""

df['Month'] = df['Date'].dt.to_period('M')
monthly_sales = df.groupby('Month')['Weekly_Sales'].mean()
monthly_sales.head()

plt.figure(figsize=(10,6))
monthly_sales.plot(kind='line', marker='o', color='green')
plt.title("Average Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Average Weekly Sales")
plt.grid(True)
plt.show()

"""### 2.5. Holiday Impact Analysis"""

holiday_sales = df.groupby('Holiday_Flag')['Weekly_Sales'].mean()
holiday_sales.head()

plt.figure(figsize=(10,6))
holiday_sales.plot(kind='bar', color=['blue','red'])
plt.title("Holiday vs Non-Holiday Average Sales")
plt.xlabel("Holiday_Flag (0=No, 1=Yes)")
plt.ylabel("Average Weekly Sales")
plt.xticks(rotation=0)
plt.show()

"""## 3. Feature Engineering (Lag Features and Rolling Statistics)"""

df['Lag_1'] = df.groupby('Store')['Weekly_Sales'].shift(1)
df['Lag_2'] = df.groupby('Store')['Weekly_Sales'].shift(2)

df['Rolling_3'] = df.groupby('Store')['Weekly_Sales'].shift(1).rolling(window=3).mean()
df['Rolling_5'] = df.groupby('Store')['Weekly_Sales'].shift(1).rolling(window=5).mean()

df = df.dropna().sort_values(['Store','Date'])
print(len(df))

"""## 4. Model Training and Evaluation"""

features = ['Lag_1','Lag_2','Rolling_3', 'Rolling_5','Holiday_Flag','Temperature','Fuel_Price','CPI','Unemployment']
x = df[features]
y = df['Weekly_Sales']
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

"""### 4.1. Linear Regression Model"""

lin_reg_mod = LinearRegression()
lin_reg_mod.fit(x_train, y_train)
y_pred = lin_reg_mod.predict(x_test)

"""#### 4.1.1. Model Evaluation"""

print("\nLinear Regression Model")
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("R-squared:", r2_score(y_test, y_pred))

"""#### 4.1.2. Actual vs Predicted Values Plot"""

plt.figure(figsize=(10,6))
plt.scatter(y_test, y_pred, color='green', label='Actual vs Predicted')
plt.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], color='red', linestyle='--', label='Perfect Prediction')
plt.xlabel('Actual Weekly Sales')
plt.ylabel('Predicted Weekly Sales')
plt.title('Actual vs Predicted Weekly Sales (Linear Regression Model)')
plt.legend()
plt.show()

"""### 4.2. Decision Tree Regression Model"""

decision_tree_mod = DecisionTreeRegressor(random_state=42)
decision_tree_mod.fit(x_train, y_train)
y_pred_tree = decision_tree_mod.predict(x_test)

"""#### 4.2.1. Model Evaluation"""

print("\nDecision Tree Regression Model")
print("Mean Squared Error:", mean_squared_error(y_test, y_pred_tree))
print("Root Mean Squared Error:", np.sqrt(mean_squared_error(y_test, y_pred_tree)))
print("R-squared:", r2_score(y_test, y_pred_tree))

"""#### 4.2.2. Actual vs Predicted Values Plot"""

plt.figure(figsize=(10,6))
plt.scatter(y_test, y_pred_tree, color='green', label='Actual vs Predicted')
plt.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], color='red', linestyle='--', label='Perfect Prediction')
plt.xlabel('Actual Weekly Sales')
plt.ylabel('Predicted Weekly Sales')
plt.title('Actual vs Predicted Weekly Sales (Decision Tree Model)')
plt.legend()
plt.show()

"""### 4.3. Random Forest Regression Model

#### 4.3.1. Data Splitting by Time Period
"""

df_sorted = df.sort_values(["Store","Date"])

# Split by cutoff date
cutoff_date = "2012-07-01"
train = df_sorted[df_sorted['Date'] < cutoff_date]
test  = df_sorted[df_sorted['Date'] >= cutoff_date]

features = ['Lag_1', 'Lag_2', 'Rolling_3', 'Rolling_5',
            'Holiday_Flag', 'Temperature', 'Fuel_Price', 'CPI', 'Unemployment']

X_train, y_train = train[features], train['Weekly_Sales']
X_test, y_test   = test[features], test['Weekly_Sales']

rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
y_pred_rf = rf_model.predict(X_test)

"""#### 4.3.2. Model Evaluation"""

print("\nRandom Forest Regression Model")
print("Mean Squared Error:", mean_squared_error(y_test, y_pred_rf))
print("Root Mean Squared Error:", np.sqrt(mean_squared_error(y_test, y_pred_rf)))
print("R-squared:", r2_score(y_test, y_pred_rf))

"""#### 4.3.3. Actual vs Predicted Values Plot"""

plt.figure(figsize=(10,6))
plt.scatter(y_test, y_pred_rf, color='green', label='Actual vs Predicted')
plt.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], color='red', linestyle='--', label='Perfect Prediction')
plt.xlabel('Actual Weekly Sales')
plt.ylabel('Predicted Weekly Sales')
plt.title('Actual vs Predicted Weekly Sales (Random Forest Model)')
plt.legend()
plt.show()

"""### 4.4. XGBoost Regression Model"""

xgb_model = xgb.XGBRegressor(objective='reg:squarederror', random_state=42)
xgb_model.fit(X_train, y_train)
y_pred_xgb = xgb_model.predict(X_test)

"""#### 4.4.1. Model Evaluation"""

print("\nXGBoost Regression Model")
print("Mean Squared Error:", mean_squared_error(y_test, y_pred_xgb))
print("Root Mean Squared Error:", np.sqrt(mean_squared_error(y_test, y_pred_xgb)))
print("R-squared:", r2_score(y_test, y_pred_xgb))

"""#### 4.4.2. Actual vs Predicted Values Plot"""

plt.figure(figsize=(10,6))
plt.scatter(y_test, y_pred_xgb, color='green', label='Actual vs Predicted')
plt.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], color='red', linestyle='--', label='Perfect Prediction')
plt.xlabel('Actual Weekly Sales')
plt.ylabel('Predicted Weekly Sales')
plt.title('Actual vs Predicted Weekly Sales (XGBoost Model)')
plt.legend()
plt.show()

"""### 4.5. LightGBM Regression Model"""

lgb_model = lgb.LGBMRegressor(random_state=42)
lgb_model.fit(X_train, y_train)
y_pred_lgb = lgb_model.predict(X_test)

"""#### 4.5.1. Model Evaluation"""

print("\n LightGBM Regression Model")
print("Mean Squared Error:", mean_squared_error(y_test, y_pred_lgb))
print("Root Mean Squared Error:", np.sqrt(mean_squared_error(y_test, y_pred_lgb)))
print("R-squared:", r2_score(y_test, y_pred_lgb))

plt.figure(figsize=(10,6))
plt.scatter(y_test, y_pred_lgb, color='green', label='Actual vs Predicted')
plt.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], color='red', linestyle='--', label='Perfect Prediction')
plt.xlabel('Actual Weekly Sales')
plt.ylabel('Predicted Weekly Sales')
plt.title('Actual vs Predicted Weekly Sales (LightGBM Model)')
plt.legend()
plt.show()

"""## 5. Comparison of Models

### 5.1. Linear Regression and Decision Tree Comparison
"""

plt.figure(figsize=(20,6))
plt.plot(y_test.values, label="Actual Sales", color='red')
plt.plot(y_pred, label="Predicted (Linear Regression)", color='blue')
plt.plot(y_pred_tree, label="Predicted (Decision Tree)", color='green')
plt.title("Actual vs Predicted Sales")
plt.xlabel("Time (Test Weeks)")
plt.ylabel("Weekly Sales")
plt.legend()
plt.show()

"""### 5.2. Random Forest, XGBoost, and LightGBM Comparison"""

plt.figure(figsize=(20,6))

# Plot actual sales
plt.plot(y_test.values, label='Actual Sales', color='black')

# Plot Random Forest predictions
plt.plot(y_pred_rf, label='Random Forest', color='blue')

# Plot XGBoost predictions
plt.plot(y_pred_xgb, label='XGBoost', color='green')

# Plot LightGBM predictions
plt.plot(y_pred_lgb, label='LightGBM', color='red')
plt.title('Actual vs Predicted Weekly Sales')
plt.xlabel('Time (weeks)')
plt.ylabel('Weekly Sales')
plt.legend()
plt.show()