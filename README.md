# 📊 Sales Forecasting ML

An end-to-end machine learning project for forecasting sales from historical data. The project includes data preprocessing, time-based feature engineering, multiple regression models, model evaluation, and an interactive Streamlit dashboard.

## 🚀 Live Demo

**Try the application:**
https://sales-forecasting-ml-djtcmsqx8cvvdrceo2spgj.streamlit.app/

**Source Code:**
https://github.com/Rohithprasad-4/sales-forecasting-ml

---

## 📌 Project Overview

Sales forecasting helps businesses estimate future demand and make better decisions around inventory, planning, and resource allocation.

This project builds a machine learning pipeline that uses historical sales data and time-based features to predict sales. Multiple models are trained and evaluated so their performance can be compared using standard regression metrics.

The project is also deployed as an interactive Streamlit application, allowing users to upload their own CSV data and experiment with different forecasting models.

---

## ✨ Features

* 📂 Upload custom sales data through CSV
* 🧹 Automated data preprocessing
* 📅 Time-based feature engineering
* 🔄 Lag features for historical sales patterns
* 🤖 Multiple machine learning models
* 📊 Actual vs. predicted sales visualization
* 📈 MAE, RMSE and R² evaluation
* 🔍 Model comparison
* 🌲 Random Forest feature importance
* 🎛️ Interactive model selection
* 📆 Configurable forecast period
* 🌓 Light and dark dashboard themes
* ☁️ Deployed using Streamlit

---

## 🧠 Machine Learning Models

The application currently supports:

| Model             | Purpose                   |
| ----------------- | ------------------------- |
| Linear Regression | Baseline regression model |
| Random Forest     | Non-linear ensemble model |
| XGBoost           | Gradient boosting model   |

The application trains the available models on the training portion of the dataset and evaluates their predictions on the test set.

---

## 🔧 Feature Engineering

The forecasting pipeline creates time-based and lag-based features from the historical sales data.

### Time Features

* Day
* Month
* Weekday

### Lag Features

* `lag_1` — Previous sales value
* `lag_2` — Sales value from two periods earlier
* `lag_3` — Sales value from three periods earlier

These features allow the models to learn both temporal patterns and relationships with recent historical sales.

---

## 📊 Model Evaluation

The models are evaluated using:

### MAE — Mean Absolute Error

Measures the average absolute difference between actual and predicted sales.

### RMSE — Root Mean Squared Error

Penalizes larger prediction errors more heavily than MAE.

### R² — R-Squared

Measures how well the model explains the variation in the target variable.

The dashboard displays these metrics for the selected model and also provides a model comparison view.

---

## 🖥️ Application

The Streamlit dashboard provides:

1. **Data Overview**

   * Total sales
   * Average sales
   * Number of data points
   * Dataset date range

2. **Model Selection**

   * Linear Regression
   * Random Forest
   * XGBoost

3. **Forecast Configuration**

   * Select forecast period
   * Generate predictions

4. **Visualization**

   * Actual vs. predicted sales
   * Model comparison

5. **Model Insights**

   * Evaluation metrics
   * Random Forest feature importance

---

## 🗂️ Project Structure

```text
sales-forecasting-ml/
│
├── data/
│   └── data.csv
│
├── src/
│   ├── preprocessing.py
│   ├── features.py
│   ├── models.py
│   └── evaluation.py
│
├── app.py
├── test.py
├── requirements.txt
├── .gitignore
└── README.md
```

### `app.py`

Main Streamlit application responsible for the dashboard, model selection, visualization, and prediction workflow.

### `src/preprocessing.py`

Handles loading and preprocessing of the sales dataset.

### `src/features.py`

Creates time-based and lag-based features used by the machine learning models.

### `src/models.py`

Contains the model training pipeline for the supported machine learning algorithms.

### `src/evaluation.py`

Calculates model evaluation metrics and compares model performance.

---

## ⚙️ Tech Stack

**Programming Language**

* Python

**Data Processing**

* Pandas
* NumPy

**Machine Learning**

* Scikit-learn
* XGBoost

**Visualization**

* Matplotlib

**Web Application**

* Streamlit

**Deployment**

* Streamlit Community Cloud

---

## 🛠️ Installation

Clone the repository:

```bash
git clone https://github.com/Rohithprasad-4/sales-forecasting-ml.git
```

Navigate to the project directory:

```bash
cd sales-forecasting-ml
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
streamlit run app.py
```

The application will open in your browser.

---

## 📥 Input Data

The application supports CSV files containing historical sales data.

The default dataset is loaded from:

```text
data/data.csv
```

The application expects the relevant sales and date information required by the preprocessing and feature-engineering pipeline.

Users can also upload their own CSV file directly through the dashboard.

---

## 🔄 Workflow

```text
Historical Sales Data
        ↓
Data Preprocessing
        ↓
Feature Engineering
        ↓
Time + Lag Features
        ↓
Train / Test Split
        ↓
Model Training
        ↓
Prediction
        ↓
Model Evaluation
        ↓
Visualization & Comparison
```

---

## 📈 Results

The application provides model performance dynamically based on the selected dataset and model.

Example evaluation metrics displayed by the dashboard:

```text
MAE
RMSE
R²
Accuracy*
```

> *The dashboard calculates the displayed "Accuracy" as `100 - MAPE`. This should be interpreted as a project-specific error-derived indicator rather than classification accuracy.*

---

## 🎯 Use Cases

This type of sales forecasting system can be used to support:

* Demand planning
* Inventory management
* Sales trend analysis
* Business planning
* Resource allocation
* Identifying important forecasting features

---

## 🔮 Future Improvements

Potential improvements include:

* Time-series cross-validation
* Hyperparameter optimization
* Walk-forward validation
* Additional lag and rolling-window features
* Holiday and seasonal features
* Forecast confidence intervals
* Automated model selection
* Model persistence and faster inference
* More advanced time-series models
* Monitoring model performance after deployment

---

## 👨‍💻 Author

**Rohith Prasad Vagu**

B.Tech Computer Science Engineering — AI & ML

GitHub: https://github.com/Rohithprasad-4

---

## ⭐ If you found this project useful

Consider giving the repository a ⭐ on GitHub.
