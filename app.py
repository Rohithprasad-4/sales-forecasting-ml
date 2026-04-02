import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from src.preprocessing import load_data, preprocess_data
from src.features import create_features
from src.models import train_models
from src.evaluation import evaluate_models

st.set_page_config(layout="wide")

# ---------------- SIDEBAR ----------------
st.sidebar.title("⚙️ Settings")

theme = st.sidebar.radio("Theme", ["Light", "Dark"])

model_choice = st.sidebar.selectbox(
    "Select Model",
    ["Linear Regression", "Random Forest", "XGBoost"]
)

future_days = st.sidebar.slider("Forecast Period (days)", 1, 30, 7)

generate = st.sidebar.button("🚀 Generate Forecast")

# ---------------- THEME ----------------
if theme == "Dark":
    st.markdown("""
    <style>
    .stApp {
        background-color: #0e1117;
        color: white;
    }

    section[data-testid="stSidebar"] {
        background-color: #111;
    }

    .stMetric {
        background-color: #1c1f26;
        padding: 12px;
        border-radius: 10px;
        color: white !important;
    }

    .stMetric label {
        color: #aaa !important;
    }

    .stMarkdown, p, span, div, label {
        color: white !important;
    }

    .stAlert {
        background-color: #2a2f1f !important;
        color: #d4edda !important;
    }

    </style>
    """, unsafe_allow_html=True)

else:
    st.markdown("""
    <style>
    .stApp {
        background-color: #ffffff;
        color: black;
    }

    section[data-testid="stSidebar"] {
        background-color: #f0f2f6;
    }

    .stMetric {
        background-color: #ffffff;
        padding: 12px;
        border-radius: 10px;
        color: black !important;
        box-shadow: 0px 2px 8px rgba(0,0,0,0.1);
    }

    .stMetric label {
        color: #555 !important;
    }

    .stMarkdown, p, span, div, label {
        color: black !important;
    }

    .stAlert {
        background-color: #fff3cd !important;
        color: #856404 !important;
    }

    </style>
    """, unsafe_allow_html=True)

# ---------------- TITLE ----------------
st.title("📊 Sales Forecasting Dashboard")

# ---------------- DATA ----------------
file = st.file_uploader("Upload CSV", type=["csv"])

if file:
    df = pd.read_csv(file)
else:
    df = load_data("data/data.csv")

df = preprocess_data(df)
df = create_features(df)

# ---------------- KPIs ----------------
col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Sales", f"{df['Sales'].sum():,.0f}")
col2.metric("Average Sales", f"{df['Sales'].mean():,.0f}")
col3.metric("Data Points", len(df))
col4.metric("Date Range", f"{df['Date'].min().date()} → {df['Date'].max().date()}")

st.divider()

# ---------------- REQUIRE BUTTON ----------------
if not generate:
    st.warning("Click 'Generate Forecast' from sidebar")
    st.stop()

# ---------------- SPLIT ----------------
X = df[['day', 'month', 'weekday', 'lag_1', 'lag_2', 'lag_3']]
y = df['Sales']

split = int(len(df) * 0.8)

X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# ---------------- TRAIN ----------------
with st.spinner("Training models..."):
    models = train_models(X_train, y_train)

model = models[model_choice]
preds = model.predict(X_test)

if model_choice == "Random Forest":
    st.subheader("Best Random Forest Parameters")
    st.write(models["Random Forest"].get_params())
elif model_choice == "XGBoost":
    st.subheader("Best XGBoost Parameters")
    st.write(models["XGBoost"].get_params())

# ---------------- GRAPH ----------------
st.subheader("📈 Actual vs Predicted")

fig, ax = plt.subplots()

ax.plot(y_test.values, label="Actual", marker='o')
ax.plot(preds, label="Predicted", linestyle='--')

ax.set_xlabel("Time")
ax.set_ylabel("Sales")
ax.set_title("Actual vs Predicted Sales")

ax.legend()

st.pyplot(fig)

# ---------------- METRICS ----------------
results = evaluate_models(models, X_test, y_test)
metrics = results[model_choice]

mape = np.mean(np.abs((y_test - preds) / y_test)) * 100
accuracy = 100 - mape

c1, c2, c3, c4 = st.columns(4)

c1.metric("MAE", f"{metrics['MAE']:.2f}")
c2.metric("RMSE", f"{metrics['RMSE']:.2f}")
c3.metric("R²", f"{metrics['R2']:.2f}")
c4.metric("Accuracy", f"{accuracy:.2f}%")

# ---------------- MODEL COMPARISON ----------------
st.subheader("📊 Model Comparison")

results_df = pd.DataFrame(results).T

fig2, ax2 = plt.subplots()

results_df['MAE'].plot(kind='bar', ax=ax2)

ax2.set_title("MAE Comparison Across Models")
ax2.set_ylabel("Error")

st.pyplot(fig2)

# ---------------- FEATURE IMPORTANCE ----------------
if model_choice == "Random Forest":
    st.subheader("📊 Feature Importance")
    st.bar_chart(model.feature_importances_)