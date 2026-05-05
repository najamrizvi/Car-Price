import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# ---------------------------
# ⚙️ CONFIG
# ---------------------------
st.set_page_config(page_title="Car Price AI", layout="wide")

MODEL_PATH = "model.pkl"

# ---------------------------
# 🎨 THEME SYSTEM
# ---------------------------
theme = st.sidebar.toggle("🌗 Dark Mode", value=True)

if theme:
    bg_gradient = "linear-gradient(135deg, #0f2027, #203a43, #2c5364)"
    card_bg = "rgba(255,255,255,0.08)"
    text_color = "white"
else:
    bg_gradient = "linear-gradient(135deg, #e3f2fd, #ffffff)"
    card_bg = "rgba(0,0,0,0.05)"
    text_color = "black"

st.markdown(f"""
<style>
body {{
    background: {bg_gradient};
    color: {text_color};
}}

.block-container {{
    padding-top: 2rem;
}}

.glass {{
    background: {card_bg};
    backdrop-filter: blur(15px);
    border-radius: 16px;
    padding: 20px;
    margin-bottom: 20px;
}}

.stButton>button {{
    border-radius: 10px;
    height: 3em;
    font-weight: bold;
}}

</style>
""", unsafe_allow_html=True)

# ---------------------------
# 📂 LOAD DATA
# ---------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("CarPrice_Assignment.csv")
    df = df.drop(['car_ID', 'CarName'], axis=1)
    return df

df = load_data()

# ---------------------------
# 🔄 PREPROCESS
# ---------------------------
categorical_cols = df.select_dtypes(include='object').columns.tolist()
df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

X = df_encoded.drop('price', axis=1)
y = df_encoded['price']

# ---------------------------
# 🤖 MODEL HANDLING (ENTERPRISE)
# ---------------------------
if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
else:
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
    model = LinearRegression()
    model.fit(X_train, y_train)
    joblib.dump(model, MODEL_PATH)

# ---------------------------
# 📊 PREDICTIONS (FOR DASHBOARD)
# ---------------------------
y_pred = model.predict(X)

# ---------------------------
# 🧭 NAVIGATION
# ---------------------------
page = st.sidebar.radio("Navigation", ["🏠 Dashboard", "📊 Analytics", "🔮 Prediction"])

# ---------------------------
# 🏠 DASHBOARD
# ---------------------------
if page == "🏠 Dashboard":
    st.title("🚗 Car Price AI (Enterprise)")

    col1, col2, col3 = st.columns(3)
    col1.metric("Dataset Size", f"{df.shape[0]}")
    col2.metric("Features", f"{df.shape[1]}")
    col3.metric("Model Type", "Linear Regression")

    st.markdown("### Price Distribution")
    fig = px.histogram(df, x="price", nbins=50, title="Price Distribution")
    st.plotly_chart(fig, use_container_width=True)

# ---------------------------
# 📊 ANALYTICS
# ---------------------------
elif page == "📊 Analytics":
    st.title("📊 Model Insights")

    fig1 = px.scatter(x=y, y=y_pred, labels={"x": "Actual", "y": "Predicted"})
    st.plotly_chart(fig1, use_container_width=True)

    feature_importance = pd.DataFrame({
        'Feature': X.columns,
        'Coefficient': model.coef_
    }).sort_values(by='Coefficient', ascending=False)

    fig2 = px.bar(
        feature_importance.head(10),
        x='Coefficient',
        y='Feature',
        orientation='h'
    )
    st.plotly_chart(fig2, use_container_width=True)

# ---------------------------
# 🔮 PREDICTION (REAL FORM)
# ---------------------------
elif page == "🔮 Prediction":
    st.title("🔮 Predict Car Price")

    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            enginesize = st.slider("Engine Size", 50, 500, 150)
            horsepower = st.slider("Horsepower", 50, 300, 100)
            curbweight = st.slider("Weight", 1000, 4000, 2000)

        with col2:
            citympg = st.slider("City MPG", 10, 50, 25)
            highwaympg = st.slider("Highway MPG", 10, 50, 30)

        with col3:
            fueltype = st.selectbox("Fuel Type", ["gas", "diesel"])
            carbody = st.selectbox("Car Body", ["sedan", "hatchback", "wagon", "hardtop", "convertible"])
            drivewheel = st.selectbox("Drive Wheel", ["fwd", "rwd", "4wd"])

        submit = st.form_submit_button("Predict Price")

    if submit:
        input_dict = {
            'enginesize': enginesize,
            'horsepower': horsepower,
            'curbweight': curbweight,
            'citympg': citympg,
            'highwaympg': highwaympg,
        }

        for col in X.columns:
            if col not in input_dict:
                input_dict[col] = 0

        input_dict[f"fueltype_{fueltype}"] = 1
        input_dict[f"carbody_{carbody}"] = 1
        input_dict[f"drivewheel_{drivewheel}"] = 1

        input_df = pd.DataFrame([input_dict])
        input_df = input_df[X.columns]

        prediction = model.predict(input_df)[0]

        st.markdown(f"""
        <div class="glass">
            <h2>💰 Estimated Price: {prediction:,.0f}</h2>
        </div>
        """, unsafe_allow_html=True)
