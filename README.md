# 📈 Tesla Stock Price Prediction (Short-Term)

This project predicts **next-day Tesla stock closing prices** using historical stock data and a **Linear Regression** model.  
It leverages the **Yahoo Finance API** to fetch data and applies **basic supervised machine learning** for short-term forecasting.

---

## 📂 Project Overview

The model:
1. Downloads **Tesla (TSLA)** stock data from 2010 to 2023.
2. Creates a `Target_Close` column as the **next day's closing price**.
3. Splits data into training and testing sets.
4. Trains a **Linear Regression** model using:
   - Open price
   - High price
   - Low price
   - Close price
   - Trading volume
5. Evaluates performance using:
   - **R² Score**
   - **Mean Squared Error (MSE)**
6. Visualizes **Actual vs Predicted** prices.

---

## 📦 Libraries Used

```python
import yfinance as yf
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
````

---

## 🔍 Steps & Features

### 1. **Data Collection**

```python
dataset = yf.download("TSLA", start="2010-01-01", end="2023-01-01")
```

### 2. **Feature Engineering**

```python
dataset['Target_Close'] = dataset['Close'].shift(-1)
features = dataset[['Open', 'High', 'Low', 'Close', 'Volume']]
target = dataset['Target_Close']
```

### 3. **Model Training**

```python
model = LinearRegression()
model.fit(X_train, y_train)
```

### 4. **Prediction & Visualization**

* Plots **Actual vs Predicted Closing Prices** for test data.
  <img width="697" height="399" alt="image" src="https://github.com/user-attachments/assets/2ebaa8f6-8d1e-4cca-a93b-6819472d9868" />


---

## 📊 Model Evaluation


```
R-squared Score: 0.95
Mean Squared Error: 2.50
```

* **R² Score** close to 1 → Model explains most of the variance.
* **Lower MSE** → More accurate predictions.

---

## 🚀 How to Run

1. Install required libraries:

```bash
pip install yfinance pandas scikit-learn matplotlib seaborn
```

2. Run the Python script or Jupyter notebook:

```bash
jupyter notebook DHC_3135_Task_2.ipynb
```

or open in **Google Colab**.

---

## 📌 Notes

* This is a **short-term prediction model** — it predicts **next-day prices** only.
* For better accuracy, more advanced models like **LSTM**, **Random Forest**, or **XGBoost** could be used.

---

## 📜 License

This project is open-source and available under the **MIT License**.

```

