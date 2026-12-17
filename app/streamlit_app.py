"""Demo UI. Run from the project root:  streamlit run app/streamlit_app.py"""
import os

import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="Fraud check", layout="centered")

PRESETS = {
    "Everyday transfer": dict(type="TRANSFER", step=14, amount=25_000.0, oldbalanceOrg=180_000.0,
                              newbalanceOrig=155_000.0, oldbalanceDest=60_000.0, newbalanceDest=85_000.0),
    "Account drained to an empty account": dict(type="TRANSFER", step=3, amount=450_000.0, oldbalanceOrg=450_000.0,
                                                newbalanceOrig=0.0, oldbalanceDest=0.0, newbalanceDest=0.0),
    "Cash-out of a full balance": dict(type="CASH_OUT", step=4, amount=310_000.0, oldbalanceOrg=310_000.0,
                                       newbalanceOrig=0.0, oldbalanceDest=0.0, newbalanceDest=0.0),
    "Card payment (out of scope)": dict(type="PAYMENT", step=20, amount=1_200.0, oldbalanceOrg=9_000.0,
                                        newbalanceOrig=7_800.0, oldbalanceDest=0.0, newbalanceDest=0.0),
}
FIELDS = ["step", "type", "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]
TYPES = ["TRANSFER", "CASH_OUT", "CASH_IN", "PAYMENT", "DEBIT"]


def load_preset():
    for key, value in PRESETS[st.session_state.preset].items():
        st.session_state[key] = value


if "step" not in st.session_state:
    st.session_state.preset = next(iter(PRESETS))
    load_preset()

api_url = st.sidebar.text_input("API address", os.getenv("API_URL", "http://localhost:8000"))
try:
    health = requests.get(f"{api_url}/health", timeout=3).json()
    st.sidebar.success("API connected")
    st.sidebar.caption(f"Model trained {health.get('trained_at', 'unknown')}")
    st.sidebar.caption(f"Data: {health.get('data_source', 'unknown')}")
except requests.RequestException:
    st.sidebar.error("API not reachable. Start it with: uvicorn api.main:app")

st.title("Fraud check")
st.write("Enter a mobile-money transaction and the model returns a fraud probability with the reasons behind it.")

st.selectbox("Load an example", list(PRESETS), key="preset", on_change=load_preset)

left, right = st.columns(2)
with left:
    st.selectbox("Transaction type", TYPES, key="type")
    st.number_input("Amount", min_value=0.0, step=1000.0, key="amount")
    st.number_input("Hour since start (step)", min_value=1, max_value=743, step=1, key="step")
with right:
    st.number_input("Sender balance before", min_value=0.0, step=1000.0, key="oldbalanceOrg")
    st.number_input("Sender balance after", min_value=0.0, step=1000.0, key="newbalanceOrig")
    st.number_input("Receiver balance before", min_value=0.0, step=1000.0, key="oldbalanceDest")
    st.number_input("Receiver balance after", min_value=0.0, step=1000.0, key="newbalanceDest")

if st.button("Check transaction", type="primary"):
    payload = {k: st.session_state[k] for k in FIELDS}
    try:
        response = requests.post(f"{api_url}/predict", json=payload, timeout=10)
        response.raise_for_status()
        result = response.json()
    except requests.RequestException as err:
        st.error(f"Could not get a prediction: {err}")
        st.stop()

    if not result["in_scope"]:
        st.info(result["note"])
    else:
        prob, thr = result["fraud_probability"], result["threshold"]
        if result["decision"] == "flag":
            st.error("Flag for review")
        else:
            st.success("Approve")
        a, b = st.columns(2)
        a.metric("Fraud probability", f"{prob:.1%}")
        b.metric("Flag at or above", f"{thr:.1%}")
        st.progress(min(prob, 1.0))
        st.subheader("Why")
        reasons = pd.DataFrame(result["top_reasons"])
        reasons["effect"] = reasons["direction"].map({"raises_risk": "Raises risk", "lowers_risk": "Lowers risk"})
        st.dataframe(reasons[["explanation", "value", "effect", "impact"]].rename(
            columns={"explanation": "Signal", "value": "Value", "effect": "Effect", "impact": "SHAP impact"}),
            hide_index=True)
