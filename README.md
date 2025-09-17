# 📊 SalesForecasting

## 📌 Overview
This project focuses on **predicting weekly sales** for stores using **machine learning regression models**.  
The goal is to build models that can forecast future sales by analyzing historical trends and external factors such as temperature, fuel price, holidays, CPI, and unemployment.  

By forecasting sales, businesses can:
- Optimize inventory management  
- Plan staffing and logistics  
- Improve decision-making for promotions and holidays  

---

## 📂 Dataset
- **Source:** [Walmart Sales Forecasting Dataset (Kaggle)](https://www.kaggle.com/datasets/yasserh/walmart-dataset)  
- **Rows:** 6435  
- **Columns:**  
  - `Store` → Store number  
  - `Date` → Weekly sales date  
  - `Weekly_Sales` → Sales amount (target variable)  
  - `Holiday_Flag` → 1 if the week is a holiday, else 0  
  - `Temperature` → Average temperature during the week  
  - `Fuel_Price` → Fuel price in the region  
  - `CPI` → Consumer Price Index  
  - `Unemployment` → Unemployment rate  

---

## ⚙️ Project Workflow
1. **Data Preprocessing**
   - Converted `Date` into datetime and extracted `Year`, `Month`, `Week`.  
   - Handled missing values.  
   - Added **lag features** (previous weeks’ sales) and **rolling averages** for trend capturing.  

2. **Exploratory Data Analysis (EDA)**
   - Sales trends over time.  
   - Holiday vs Non-Holiday sales comparison.  
   - Store-level sales differences.  
   - Correlation between features and sales.  

3. **Modeling**
   Implemented multiple models to compare performance:
   - **Linear Regression** → Baseline model, easy to interpret but limited in handling complex patterns.  
   - **Decision Tree Regressor** → Captures non-linear relationships but prone to overfitting.  
   - **Random Forest Regressor** → Ensemble approach, reduces variance and improves accuracy.  
   - **XGBoost Regressor** → Gradient boosting framework, strong handling of non-linearity and missing data.  
   - **LightGBM Regressor** → Gradient boosting optimized for speed and efficiency, performed best overall.

4. **Evaluation**
   - Metrics used:
     - **Mean Squared Error (MSE)** → Measures error magnitude (lower is better).  
     - **Root Mean Squared Error (RMSE)** → Interpretable error in original units.  
     - **R² Score** → Explains variance captured by the model (closer to 1 is better).  
   - Compared **Actual vs Predicted Sales** visually.  

---

## 📊 Results
| Model                  | MSE (↓)        | R² Score (↑) |
|-------------------------|----------------|--------------|
| Linear Regression       | High error, poor fit | ~0.853 |
| Decision Tree Regressor | Moderate error | ~0.847 |
| Random Forest Regressor | Better accuracy | ~0.967 |
| XGBoost Regressor       | Strong performance | ~0.956 |
| LightGBM Regressor      | Best performance | ~0.965+ |

✅ **LightGBM** gave the best results, but **XGBoost** also performed strongly.

---

## 🚀 Installation
Clone the repository and install dependencies:

```bash
git clone https://github.com/Adeeba-Shahzadi/SalesForecasting-RegressionModel.git
cd SalesForecasting-RegressionModel
pip install -r requirements.txt
```

### ▶️ Run the Project

- Run Jupyter Notebook
```bash
jupyter notebook SalesForecasting.ipynb
```
🔹 Run Python Script
```bash
python salesforecasting.py
```