import streamlit as st
import joblib
import numpy as np
import pandas as pd
from groq import Groq
import plotly.graph_objects as go
from sklearn.metrics import mean_absolute_error
import os

# Page config
st.set_page_config(
    page_title="OffshoreGuard",
    page_icon="🛢️",
    layout="wide"
)

# Load models
@st.cache_resource
def load_models():
    lgb_reg = joblib.load('model/lgb_reg.pkl')
    lgb_clf = joblib.load('model/lgb_clf.pkl')
    scaler  = joblib.load('model/scaler.pkl')
    return lgb_reg, lgb_clf, scaler

lgb_reg, lgb_clf, scaler = load_models()

# Groq client
client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

FEATURE_COLS = ['cycle','op_setting_1','op_setting_2','op_setting_3',
                's2','s3','s4','s7','s8','s9','s11','s12',
                's13','s14','s15','s17','s20','s21']

SYSTEM_PROMPT = """
You are OffshoreGuard, an AI assistant for offshore pump and compressor health monitoring.
You receive sensor data and ML model predictions about equipment health.
Your job is to explain findings clearly to a non-technical operations engineer.
Be concise, specific, and always end with a recommended action.
Never use jargon without explaining it.
"""

def predict(input_dict):
    df = pd.DataFrame([input_dict])[FEATURE_COLS]
    df_scaled = scaler.transform(df)
    rul = lgb_reg.predict(df_scaled)[0]
    risk_prob = lgb_clf.predict_proba(df_scaled)[0][1]
    risk_label = "AT RISK" if risk_prob >= 0.60 else "NORMAL"
    return {
        "rul":        round(float(rul), 1),
        "risk_prob":  round(float(risk_prob) * 100, 1),
        "risk_label": risk_label
    }

def build_context(inputs, prediction):
    return f"""
Equipment Reading:
- Engine cycle: {inputs['cycle']}
- Pressure (s2): {inputs['s2']}
- Temperature (s3): {inputs['s3']}
- Speed (s4): {inputs['s4']}
- Vibration (s7): {inputs['s7']}

Model Predictions:
- Remaining Useful Life (RUL): {prediction['rul']} cycles
- Failure Risk Probability: {prediction['risk_prob']}%
- Status: {prediction['risk_label']}
"""

def call_llm(prompt):
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": prompt}
        ]
    )
    return response.choices[0].message.content

# Header
st.title("🛢️ OffshoreGuard")
st.caption("Predictive Maintenance Dashboard — Offshore Pump & Compressor Monitoring")
st.divider()

# Sidebar
st.sidebar.header("Sensor Input")
st.sidebar.caption("Enter current equipment readings")

inputs = {}
inputs['cycle']        = st.sidebar.number_input("Engine Cycle", 1, 400, 150)
inputs['op_setting_1'] = st.sidebar.number_input("Op Setting 1", -1.0, 1.0, 0.0, step=0.001, format="%.4f")
inputs['op_setting_2'] = st.sidebar.number_input("Op Setting 2", -1.0, 1.0, 0.0, step=0.001, format="%.4f")
inputs['op_setting_3'] = st.sidebar.number_input("Op Setting 3", 90.0, 110.0, 100.0)
inputs['s2']  = st.sidebar.number_input("Pressure (s2)",      600.0, 700.0, 642.0)
inputs['s3']  = st.sidebar.number_input("Temperature (s3)",  1500.0, 1650.0, 1590.0)
inputs['s4']  = st.sidebar.number_input("Speed (s4)",        1350.0, 1500.0, 1400.0)
inputs['s7']  = st.sidebar.number_input("Vibration (s7)",     520.0, 560.0, 537.0)
inputs['s8']  = st.sidebar.number_input("s8",                2388.0, 2400.0, 2388.0)
inputs['s9']  = st.sidebar.number_input("s9",                9000.0, 9100.0, 9050.0)
inputs['s11'] = st.sidebar.number_input("s11",                 42.0, 48.0, 44.0)
inputs['s12'] = st.sidebar.number_input("s12",                510.0, 540.0, 521.0)
inputs['s13'] = st.sidebar.number_input("s13",               2380.0, 2400.0, 2388.0)
inputs['s14'] = st.sidebar.number_input("s14",               8100.0, 8200.0, 8138.0)
inputs['s15'] = st.sidebar.number_input("s15",                  8.0, 9.0, 8.4, format="%.4f")
inputs['s17'] = st.sidebar.number_input("s17",                380, 410, 392)
inputs['s20'] = st.sidebar.number_input("s20",                 38.0, 40.0, 39.0)
inputs['s21'] = st.sidebar.number_input("s21",                 23.0, 24.0, 23.4, format="%.4f")

run = st.sidebar.button("Run Prediction", type="primary", use_container_width=True)

if run:
    prediction = predict(inputs)

    # Status color
    status_color = "red" if prediction['risk_label'] == "AT RISK" else "green"

    # Top metrics
    col1, col2, col3 = st.columns(3)
    col1.metric("Remaining Useful Life", f"{prediction['rul']} cycles")
    col2.metric("Failure Risk", f"{prediction['risk_prob']}%")
    col3.metric("Equipment Status", prediction['risk_label'])

    # Risk gauge
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prediction['risk_prob'],
        title={'text': "Failure Risk (%)"},
        gauge={
            'axis': {'range': [0, 100]},
            'bar': {'color': status_color},
            'steps': [
                {'range': [0, 40],  'color': '#d4edda'},
                {'range': [40, 70], 'color': '#fff3cd'},
                {'range': [70, 100],'color': '#f8d7da'}
            ],
            'threshold': {
                'line': {'color': "black", 'width': 4},
                'thickness': 0.75,
                'value': 60
            }
        }
    ))
    fig.update_layout(height=300)
    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # Alert banner
    if prediction['risk_label'] == "AT RISK":
        context = build_context(inputs, prediction)
        alert = call_llm(f"Write a brief urgent alert (2-3 sentences) for the operations team:\n{context}")
        st.error(f"ALERT: {alert}")

    # LLM tabs
    tab1, tab2, tab3 = st.tabs(["Explain Prediction", "Generate Report", "Ask a Question"])

    with tab1:
        with st.spinner("Generating explanation..."):
            context = build_context(inputs, prediction)
            explanation = call_llm(f"Explain this equipment status in simple terms for an operations engineer:\n{context}")
        st.write(explanation)

    with tab2:
        with st.spinner("Generating maintenance report..."):
            context = build_context(inputs, prediction)
            report = call_llm(f"Generate a formal maintenance report for this equipment reading:\n{context}")
        st.write(report)
        st.download_button(
            "Download Report as .txt",
            report,
            file_name="offshoureguard_report.txt",
            mime="text/plain"
        )

    with tab3:
        question = st.text_input("Ask anything about this equipment reading:")
        if question:
            context = build_context(inputs, prediction)
            with st.spinner("Thinking..."):
                answer = call_llm(f"Context:\n{context}\n\nQuestion: {question}")
            st.write(answer)

else:
    st.info("Enter sensor readings in the sidebar and click Run Prediction to begin.")