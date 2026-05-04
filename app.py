import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# ---------------------------
# ⚙️ Page Config
# ---------------------------
st.set_page_config(page_title="Car Price AI", layout="wide")

# ---------------------------
# 🎨 Theme Toggle
# ---------------------------
theme = st.sidebar.toggle("🌙 Dark Mode", value=True)

if theme:
    bg_color = "#0E1117"
    card_color = "rgba(255,255,255,0.08)"
    text_color = "white"
else:
    bg_color = "#F5F7FA"
    card_color = "rgba(0,0,0,0.05)"
    text_color = "black"

# ---------------------------
# 🎨 Glassmorphism CSS
# ---------------------------
st.markdown(f"""
<style>
body {{
    background-color: {bg_color};
    color: {text_color};
}}

.glass {{
    background: {card_color};
    backdrop-filter: blur(12px);
    border-radius: 15px;
    padding: 20px;
    margin-bottom: 20px;
}}

.stButton>button {{
    border-radius: 10px;
    height: 3em;
    width: 100%;
    font-size: 16px;
}}

</style>
""", unsafe_allow_html=True)

# ---------------------------
# 📂 Load Data
# ---------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("CarPrice_Assignment.csv")
    df = df.drop(['car_ID', 'CarName'], axis=1)
    return df

df = load_data()

# ---------------------------
# 🔄 Preprocessing
# ---------------------------
categorical_cols = df.select_dtypes(include='object').columns.tolist()
df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

X = df_encoded.drop('price', axis=1)
y = df_encoded['price']

# ---------------------------
# 🤖 Train Model
# ---------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# ---------------------------
# 📊 Metrics
# ---------------------------
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

# ---------------------------
# 🧭 Navigation
# ---------------------------
page = st.sidebar.radio("Navigation", ["Dashboard", "Visualizations", "Prediction"])

# ---------------------------
# 🏠 Dashboard
# ---------------------------
if page == "Dashboard":
    st.title("🚗 Car Price AI Dashboard")

    col1, col2, col3 = st.columns(3)
    col1.metric("R² Score", f"{r2:.3f}")
    col2.metric("MAE", f"{mae:,.0f}")
    col3.metric("RMSE", f"{rmse:,.0f}")

    st.markdown("### 📊 Dataset Preview")
    st.dataframe(df.head())

# ---------------------------
# 📈 Visualizations (Plotly)
# ---------------------------
elif page == "Visualizations":
    st.title("📈 Model Insights")

    # Actual vs Predicted
    fig1 = px.scatter(
        x=y_test,
        y=y_pred,
        labels={"x": "Actual", "y": "Predicted"},
        title="Actual vs Predicted Prices"
    )
    st.plotly_chart(fig1, use_container_width=True)

    # Residual Plot
    residuals = y_test - y_pred
    fig2 = px.scatter(
        x=y_pred,
        y=residuals,
        labels={"x": "Predicted", "y": "Residuals"},
        title="Residual Plot"
    )
    st.plotly_chart(fig2, use_container_width=True)

    # Feature Importance
    feature_importance = pd.DataFrame({
        'Feature': X.columns,
        'Coefficient': model.coef_
    }).sort_values(by='Coefficient', ascending=False)

    fig3 = px.bar(
        feature_importance.head(10),
        x='Coefficient',
        y='Feature',
        orientation='h',
        title="Top Features"
    )
    st.plotly_chart(fig3, use_container_width=True)

# ---------------------------
# 🔮 Prediction Form
# ---------------------------
elif page == "Prediction":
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

        submitted = st.form_submit_button("Predict")

    if submitted:
        input_dict = {
            'enginesize': enginesize,
            'horsepower': horsepower,
            'curbweight': curbweight,
            'citympg': citympg,
            'highwaympg': highwaympg,
        }

        # Convert categorical manually
        for col in X.columns:
            if col not in input_dict:
                input_dict[col] = 0

        # Encode selected categories
        input_dict[f"fueltype_{fueltype}"] = 1
        input_dict[f"carbody_{carbody}"] = 1
        input_dict[f"drivewheel_{drivewheel}"] = 1

        input_df = pd.DataFrame([input_dict])
        input_df = input_df[X.columns]

        prediction = model.predict(input_df)[0]

        st.success(f"💰 Estimated Price: {prediction:,.0f}")