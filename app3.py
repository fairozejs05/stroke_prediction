# app.py

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score
from fpdf import FPDF
from datetime import datetime

# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="Stroke Analytics",
    layout="wide"
)

# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>

.main {
    background-color: #dfe8f4;
}

.block-container {
    padding-top: 1rem;
}

.stButton>button {
    background-color: #2563eb;
    color: white;
    border-radius: 10px;
    height: 50px;
    border: none;
    font-size: 16px;
    font-weight: bold;
}

.stButton>button:hover {
    background-color: #1d4ed8;
    color: white;
}

.card {
    background-color: white;
    padding: 25px;
    border-radius: 18px;
    box-shadow: 0px 2px 10px rgba(0,0,0,0.1);
}

.result-low {
    background-color: #d1fae5;
    padding: 18px;
    border-radius: 14px;
    color: #166534;
    font-size: 24px;
    font-weight: bold;
    text-align: center;
}

.result-high {
    background-color: #fee2e2;
    padding: 18px;
    border-radius: 14px;
    color: #991b1b;
    font-size: 24px;
    font-weight: bold;
    text-align: center;
}

.footer {
    text-align: center;
    color: gray;
    padding-top: 40px;
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# LOGIN SYSTEM
# =========================================================

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

def login():

    st.markdown(
        "<h1 style='text-align:center;'>🩺Stroke Predictor</h1>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<h3 style='text-align:center;'>Clinical Stroke Prediction System</h3>",
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns([1,2,1])

    with col2:

        st.markdown("<div class='card'>", unsafe_allow_html=True)

        username = st.text_input("Username")
        password = st.text_input("Password", type="password")

        if st.button("Secure Login"):

            if username == "admin" and password == "admin":
                st.session_state.logged_in = True
                st.rerun()

            else:
                st.error("Invalid Credentials")

        st.markdown("</div>", unsafe_allow_html=True)

if not st.session_state.logged_in:
    login()
    st.stop()

# =========================================================
# LOAD DATASET
# =========================================================

df = pd.read_csv("healthcare-dataset-stroke-data.csv")

# Drop ID Column
df.drop("id", axis=1, inplace=True)

# Fill Missing Values
df.fillna(df.mode().iloc[0], inplace=True)

# =========================================================
# ENCODING
# =========================================================

encoder = LabelEncoder()

categorical_cols = [
    'gender',
    'ever_married',
    'work_type',
    'Residence_type',
    'smoking_status'
]

for col in categorical_cols:
    df[col] = encoder.fit_transform(df[col])

# =========================================================
# FEATURES AND TARGET
# =========================================================

X = df.drop("stroke", axis=1)
y = df["stroke"]

# =========================================================
# TRAIN TEST SPLIT
# =========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =========================================================
# MODEL TRAINING
# =========================================================

model = GaussianNB()

model.fit(X_train, y_train)

# =========================================================
# MODEL ACCURACY
# =========================================================

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

# =========================================================
# HEADER
# =========================================================

col1, col2 = st.columns([8,1])

with col1:
    st.title("Welcome, Admin")

with col2:
    if st.button("Logout"):
        st.session_state.logged_in = False
        st.rerun()

st.divider()

# =========================================================
# MAIN LAYOUT
# =========================================================

left, right = st.columns([3,2])

# =========================================================
# LEFT PANEL
# =========================================================

with left:

    st.markdown("<div class='card'>", unsafe_allow_html=True)

    st.subheader("Patient Clinical Assessment")

    patient_name = st.text_input(
        "Patient Name",
        placeholder="Enter Patient Name"
    )

    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    age = st.number_input(
        "Age",
        min_value=1,
        max_value=100,
        value=45
    )

    hypertension = st.selectbox(
        "Hypertension",
        [0,1]
    )

    heart_disease = st.selectbox(
        "Heart Disease",
        [0,1]
    )

    ever_married = st.selectbox(
        "Ever Married",
        ["Yes", "No"]
    )

    work_type = st.selectbox(
        "Work Type",
        [
            "Private",
            "Self-employed",
            "Govt_job",
            "children",
            "Never_worked"
        ]
    )

    residence_type = st.selectbox(
        "Residence Type",
        ["Urban", "Rural"]
    )

    avg_glucose_level = st.number_input(
        "Average Glucose Level",
        value=120.0
    )

    bmi = st.number_input(
        "BMI",
        value=27.90
    )

    smoking_status = st.selectbox(
        "Smoking Status",
        [
            "formerly smoked",
            "never smoked",
            "smokes",
            "Unknown"
        ]
    )

    predict = st.button("Run AI Diagnostic Analysis")

    st.markdown("</div>", unsafe_allow_html=True)

# =========================================================
# RIGHT PANEL
# =========================================================

with right:

    st.markdown("<div class='card'>", unsafe_allow_html=True)

    st.subheader("Diagnostic Result")

    st.info("Predicting.....")

    if predict:

        # =================================================
        # INPUT ENCODING
        # =================================================

        gender_val = 1 if gender == "Male" else 0

        ever_married_val = 1 if ever_married == "Yes" else 0

        residence_val = 1 if residence_type == "Urban" else 0

        work_map = {
            "Private":0,
            "Self-employed":1,
            "Govt_job":2,
            "children":3,
            "Never_worked":4
        }

        smoking_map = {
            "formerly smoked":0,
            "never smoked":1,
            "smokes":2,
            "Unknown":3
        }

        input_data = np.array([[
            gender_val,
            age,
            hypertension,
            heart_disease,
            ever_married_val,
            work_map[work_type],
            residence_val,
            avg_glucose_level,
            bmi,
            smoking_map[smoking_status]
        ]])

        # =================================================
        # PREDICTION
        # =================================================

        prediction = model.predict(input_data)[0]

        probability = model.predict_proba(input_data)[0][1] * 100

        # =================================================
        # RESULT DISPLAY
        # =================================================

        if prediction == 1:

            st.markdown(
                "<div class='result-high'>HIGH STROKE RISK</div>",
                unsafe_allow_html=True
            )

            recommendations = [
                "Consult neurologist immediately",
                "Monitor blood pressure regularly",
                "Reduce glucose level",
                "Follow healthy diet plan"
            ]

            risk_text = "HIGH STROKE RISK"

        else:

            st.markdown(
                "<div class='result-low'>LOW STROKE RISK</div>",
                unsafe_allow_html=True
            )

            recommendations = [
                "Maintain healthy lifestyle",
                "Regular exercise",
                "Routine health monitoring"
            ]

            risk_text = "LOW STROKE RISK"

        # =================================================
        # GAUGE CHART
        # =================================================

        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=probability,
            title={'text': "Risk Level"},
            gauge={
                'axis': {'range': [0,100]},
                'steps': [
                    {'range': [0,30], 'color': "lightgreen"},
                    {'range': [30,70], 'color': "gold"},
                    {'range': [70,100], 'color': "salmon"}
                ]
            }
        ))

        fig.update_layout(height=400)

        st.plotly_chart(fig, use_container_width=True)

        # =================================================
        # METRICS
        # =================================================

       # st.metric(
        #    "Prediction Probability",
         #   f"{probability:.2f}%"
        #)

        #st.metric(
         #   "Model Accuracy",
          #  f"{accuracy*100:.2f}%"
        #)

        # =================================================
        # RECOMMENDATIONS
        # =================================================

        st.success("Recommendations")

        for r in recommendations:
            st.write("•", r)

        # =================================================
        # PDF REPORT
        # =================================================

        pdf = FPDF()

        pdf.add_page()

        pdf.set_font("Arial", 'B', 18)

        pdf.cell(
            200,
            10,
            "Medical Report",
            ln=True,
            align='C'
        )

        pdf.ln(10)

        pdf.set_font("Arial", size=12)

        pdf.cell(200, 10, f"Patient Name: {patient_name}", ln=True)
        pdf.cell(200, 10, f"Gender: {gender}", ln=True)
        pdf.cell(200, 10, f"Age: {age}", ln=True)
        pdf.cell(200, 10, f"Hypertension: {hypertension}", ln=True)
        pdf.cell(200, 10, f"Heart Disease: {heart_disease}", ln=True)
        pdf.cell(200, 10, f"Ever Married: {ever_married}", ln=True)
        pdf.cell(200, 10, f"Work Type: {work_type}", ln=True)
        pdf.cell(200, 10, f"Residence Type: {residence_type}", ln=True)
        pdf.cell(200, 10, f"Average Glucose Level: {avg_glucose_level}", ln=True)
        pdf.cell(200, 10, f"BMI: {bmi}", ln=True)
        pdf.cell(200, 10, f"Smoking Status: {smoking_status}", ln=True)

        pdf.ln(10)

        pdf.cell(200, 10, f"Prediction Result: {risk_text}", ln=True)

        #pdf.cell(
         #   200,
          #  10,
           # f"Risk Probability: {probability:.2f}%",
            #ln=True
        #)

       # pdf.cell(
         #   200,
          #  10,
           # f"Model Accuracy: {accuracy*100:.2f}%",
            #ln=True
        #)

        pdf.ln(10)

        pdf.cell(200, 10, "Recommendations:", ln=True)

        for r in recommendations:
            pdf.cell(200, 10, f"- {r}", ln=True)

        pdf.ln(10)

        pdf.cell(
            200,
            10,
            f"Generated On: {datetime.now().strftime('%d-%m-%Y %H:%M:%S')}",
            ln=True
        )

        # =================================================
        # SAVE PDF USING PATIENT NAME
        # =================================================

        safe_name = patient_name.replace(" ", "_")

        pdf_file_name = f"{safe_name}_stroke_report.pdf"

        pdf.output(pdf_file_name)

        # =================================================
        # DOWNLOAD BUTTON
        # =================================================

        with open(pdf_file_name, "rb") as file:

            st.download_button(
                label="📄 Download Medical Report",
                data=file,
                file_name=pdf_file_name,
                mime="application/pdf"
            )

    st.markdown("</div>", unsafe_allow_html=True)

# =========================================================
# FOOTER
# =========================================================

st.markdown("""
<div class='footer'>
© 2026 NeuroShield AI Clinical Systems
</div>
""", unsafe_allow_html=True)