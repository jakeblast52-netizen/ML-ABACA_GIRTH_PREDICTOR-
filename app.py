import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import base64

# ===============================
# PAGE CONFIG
# ===============================
st.set_page_config(
    page_title="Abaca Girth Prediction System",
    layout="centered"
)

# ===============================
# BACKGROUND
# ===============================
def add_bg_from_local(image_file):
    with open(image_file, "rb") as f:
        encoded = base64.b64encode(f.read()).decode()
    st.markdown(
        f"""
        <style>
        .stApp {{
            background:
                linear-gradient(rgba(150,170,145,1), rgba(25,45,16,0.65)),
                url(data:image/jpg;base64,{encoded});
            background-size: cover;
            background-attachment: fixed;
        }}
        h1, h2, h3, h4, h5, h6, p, label, span {{
            color: #ffffff !important;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )
add_bg_from_local("background.jpg")

# ===============================
# LOAD MODEL
# ===============================
with open("abaca_rf_model.pkl", "rb") as f:
    model_package = pickle.load(f)

model = model_package["model"]
feature_cols = model_package["features"]

# ===============================
# LOAD EXCEL DATA
# ===============================
excel_path = r"C:\Users\wilmer hehe\OneDrive\RESEARCH\abaca_real_200.xlsx"
df_excel = pd.read_excel(excel_path)
target_col = "girth_cm"

# ===============================
# HEADER
# ===============================
col1, col2 = st.columns([1, 4])
with col1:
    st.image("logo.png", width=110)
with col2:
    st.title("🌴 Abaca Girth Prediction System")
    st.caption("Machine Learning–Based Agricultural Prediction Tool")

st.markdown("---")

# ===============================
# TABS
# ===============================
tab1, tab2, tab3 = st.tabs(["📥 Input Parameters", "📊 Visualization", "ℹ️ About"])

# ===============================
# TAB 1: INPUT
# ===============================
with tab1:
    st.markdown("<div style='background-color: rgba(0,0,0,0.55); padding: 20px; border-radius: 15px;'>",
                unsafe_allow_html=True)
    st.subheader("Enter Abaca and Environmental Parameters")

    height_cm = st.slider("Plant Height (cm)", 50.0, 500.0, 200.0)
    leaf_count = st.slider("Leaf Count", 1, 20, 5)
    moisture = st.slider("Soil Moisture (%)", 0.0, 100.0, 60.0)
    soil_pH = st.slider("Soil pH", 3.0, 9.0, 6.5)
    temperature = st.slider("Temperature (°C)", 10.0, 45.0, 28.0)
    humidity = st.slider("Humidity (%)", 0.0, 100.0, 70.0)
    sun_shade = st.slider("Sun Shade (%)", 0.0, 100.0, 60.0)

    if st.button("🌿 Predict Abaca Girth"):
        input_df = pd.DataFrame([[height_cm, leaf_count, moisture, soil_pH,
                                  temperature, humidity, sun_shade]],
                                columns=feature_cols)

        predicted_log = model.predict(input_df)[0]
        predicted_girth = max(np.expm1(predicted_log), 0.5)
        st.metric("Predicted Abaca Girth (cm)", f"{predicted_girth:.2f}")

    st.markdown("</div>", unsafe_allow_html=True)

# ===============================
# TAB 2: VISUALIZATION
# ===============================
with tab2:
    st.markdown("<div style='background-color: rgba(0,0,0,0.55); padding: 20px; border-radius: 15px;'>",
                unsafe_allow_html=True)
    st.subheader("📊 Model Accuracy Metrics")

    # Use training test numbers to match exactly
    r2_test = 0.8934
    mse_test = 3.6264

    # Display as metrics (like before)
    col1, col2 = st.columns(2)
    col1.metric("R² Score", f"{r2_test:.4f}")
    col2.metric("Mean Squared Error (MSE)", f"{mse_test:.4f}")

    st.markdown("---")
    st.subheader("🌱 Feature Importance (%) – Random Forest")

    importances = model.feature_importances_
    importances_pct = (importances / importances.sum()) * 100

    idx = np.argsort(importances_pct)[::-1]
    features_sorted = np.array(feature_cols)[idx]
    values_sorted = importances_pct[idx]

    fig, ax = plt.subplots(figsize=(7,4))
    bars = ax.barh(features_sorted, values_sorted, color="#1E90FF", edgecolor="white")
    ax.invert_yaxis()
    ax.set_xlabel("Importance (%)")
    ax.set_title("Feature Importance – Contribution of Input Parameters")
    for bar, val in zip(bars, values_sorted):
        width = bar.get_width()
        ax.text(width + 0.5, bar.get_y() + bar.get_height()/2,
                f"{val:.1f}%", va="center", color="white", fontsize=10)
    ax.grid(axis='x', linestyle='--', alpha=0.5)
    st.pyplot(fig)

    st.markdown("</div>", unsafe_allow_html=True)

# ===============================
# TAB 3: ABOUT
# ===============================
with tab3:
    st.markdown("<div style='background-color: rgba(0,0,0,0.55); padding: 20px; border-radius: 15px;'>",
                unsafe_allow_html=True)
    st.subheader("About the System")
    st.write(
        """
        This web application predicts **Abaca (Musa textilis) plant girth**
        using a **Random Forest Regression model** trained on real field data.

        Accuracy metrics are based on the test set from training (R² & MSE). 
        Feature importance shows how much each environmental and plant parameter influences the prediction, in percent.
        """
    )
    st.markdown("</div>", unsafe_allow_html=True)

st.markdown("---")
st.caption("© 2026 | Abaca Girth Prediction System 🌾")
st.caption("By: Wilmer C. Valencia")
