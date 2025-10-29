import streamlit as st
import numpy as np
import joblib

# -------------------------------
# 🎯 Page Configuration
# -------------------------------
st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide"
)

# Load model
model = joblib.load("heart_rf_model.pkl")

# -------------------------------
# 🌟 Header Section
# -------------------------------
st.markdown(
    """
    <style>
        .main-title {
            text-align: center;
            color: #D62828;
            font-size: 38px;
            font-weight: bold;
            margin-bottom: 0px;
        }
        .subtitle {
            text-align: center;
            font-size: 18px;
            color: #6c757d;
            margin-bottom: 40px;
        }
        .prediction-box {
            border-radius: 15px;
            padding: 25px;
            text-align: center;
            background-color: #f8f9fa;
            box-shadow: 0 4px 8px rgba(0,0,0,0.1);
        }
    </style>
    """,
    unsafe_allow_html=True
)

st.markdown('<div class="main-title">❤️ Heart Disease Prediction App</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Enter patient information below to predict the likelihood of heart disease.</div>', unsafe_allow_html=True)

# -------------------------------
# 🧍 Input Fields
# -------------------------------
col1, col2 = st.columns(2)

with col1:
    age = st.slider("Age", 20, 100, 50, help="Patient's age in years.")
    sex = st.selectbox("Sex", [1, 0],
                       format_func=lambda x: "Male" if x == 1 else "Female",
                       help="1 = Male, 0 = Female.")
    cp = st.selectbox("Chest Pain Type", [1, 2, 3, 4],
                      format_func=lambda x: {
                          1: "Typical Angina",
                          2: "Atypical Angina",
                          3: "Non-anginal Pain",
                          4: "Asymptomatic"
                      }[x],
                      help="1: Typical angina, 2: Atypical angina, 3: Non-anginal pain, 4: Asymptomatic.")
    trestbps = st.slider("Resting Blood Pressure (mm Hg)", 90, 200, 120,
                         help="Resting blood pressure in mm Hg (normal range: 90–120).")
    chol = st.slider("Serum Cholesterol (mg/dl)", 100, 600, 200,
                     help="Serum cholesterol level in mg/dl. Normal is below 200.")
    fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", [1, 0],
                       format_func=lambda x: "True" if x == 1 else "False",
                       help="1: True (above 120 mg/dl), 0: False (below 120 mg/dl).")

with col2:
    restecg = st.selectbox("Resting ECG Results", [0, 1, 2],
                           format_func=lambda x: {
                               0: "Normal",
                               1: "ST-T Wave Abnormality",
                               2: "Left Ventricular Hypertrophy"
                           }[x],
                           help="Results of resting electrocardiogram test.")
    thalach = st.slider("Maximum Heart Rate Achieved", 70, 220, 150,
                        help="Maximum heart rate achieved during exercise.")
    exang = st.selectbox("Exercise Induced Angina", [1, 0],
                         format_func=lambda x: "Yes" if x == 1 else "No",
                         help="1: Yes (angina induced by exercise), 0: No.")
    oldpeak = st.number_input("Oldpeak (ST Depression)", 0.0, 10.0, 1.0, step=0.1,
                              help="ST depression induced by exercise relative to rest.")
    slope = st.selectbox("Slope of Peak Exercise ST Segment", [0, 1, 2],
                         format_func=lambda x: {
                             0: "Upsloping",
                             1: "Flat",
                             2: "Downsloping"
                         }[x],
                         help="Shape of the ST segment slope during exercise.")
    ca = st.selectbox("Number of Major Vessels (0–3)", [0, 1, 2, 3],
                      help="Number of major blood vessels (0–3) colored by fluoroscopy.")
    thal = st.selectbox("Thalassemia (Thal)", [3, 6, 7],
                        format_func=lambda x: {
                            3: "Normal",
                            6: "Fixed Defect",
                            7: "Reversible Defect"
                        }[x],
                        help="3: Normal, 6: Fixed defect, 7: Reversible defect.")

# -------------------------------
# 🔮 Prediction Logic
# -------------------------------
input_data = np.array([[age, sex, cp, trestbps, chol, fbs, restecg,
                        thalach, exang, oldpeak, slope, ca, thal]])

if st.button("🔍 Predict"):
    prediction = model.predict(input_data)
    if prediction[0] == 1:
        st.markdown(
            '<div class="prediction-box" style="background-color:#ffcccc;"><h3>⚠️ High Risk</h3><p>The patient is <b>likely to have heart disease.</b></p></div>',
            unsafe_allow_html=True)
    else:
        st.markdown(
            '<div class="prediction-box" style="background-color:#d4edda;"><h3>✅ Low Risk</h3><p>The patient is <b>unlikely to have heart disease.</b></p></div>',
            unsafe_allow_html=True)

# -------------------------------
# 📘 Medical Information Section
# -------------------------------
st.markdown("---")
st.subheader("📖 Understanding the Terms")

st.markdown("""
**Angina:** Chest pain caused by reduced blood flow to the heart.  
**Atypical Angina:** Pain similar to angina but triggered differently (e.g., stress).  
**Non-anginal Pain:** Chest pain not related to heart problems.  
**Asymptomatic:** No symptoms despite possible heart disease.  
**Oldpeak:** A measure of ST depression during exercise, indicating heart stress.  
**Slope:** The direction of the ST segment — helps detect ischemia.  
**Thalassemia (Thal):** Blood disorder; affects oxygen-carrying capacity.  
**Rest ECG:** Resting electrocardiogram, measures heart’s electrical activity.  
**Exercise Induced Angina:** Chest pain triggered during physical activity.  
**Cholesterol:** High levels increase risk of heart disease.  
**Resting BP:** Blood pressure while at rest; high values indicate strain.  
**Max Heart Rate (Thalach):** Maximum beats per minute during exercise.
""")

st.markdown(
    "<p style='text-align:center; color:gray;'>Developed with ❤️ using Streamlit</p>",
    unsafe_allow_html=True
)
