"""
Enhanced Streamlit UI for Titanic Survival Prediction
----------------------------------------------------
This app consumes Titanic_API.py endpoints and provides an interactive,
modern user interface for single-passenger survival predictions.

Run:
1) Start API:
   uvicorn Titanic_API:app --reload
2) Start UI:
   streamlit run Titanic_UI.py
"""

from __future__ import annotations

import random
from datetime import datetime
from typing import Any, Dict, Tuple

import pandas as pd
import requests
import streamlit as st


# -----------------------------
# Configuration
# -----------------------------
DEFAULT_API_BASE_URL = "http://127.0.0.1:8000"

DEFAULT_INPUTS: Dict[str, Any] = {
    "Pclass": 3,
    "Age": 29.0,
    "SibSp": 0,
    "Parch": 0,
    "Fare": 32.2,
    "Sex": "male",
    "Embarked": "S",
    "Title": "Mr",
}

PROFILE_PRESETS: Dict[str, Dict[str, Any]] = {
    "Young 3rd-Class Male": {
        "Pclass": 3,
        "Age": 21.0,
        "SibSp": 0,
        "Parch": 0,
        "Fare": 8.05,
        "Sex": "male",
        "Embarked": "S",
        "Title": "Mr",
    },
    "1st-Class Female": {
        "Pclass": 1,
        "Age": 35.0,
        "SibSp": 1,
        "Parch": 0,
        "Fare": 83.475,
        "Sex": "female",
        "Embarked": "C",
        "Title": "Mrs",
    },
    "Child with Family": {
        "Pclass": 2,
        "Age": 9.0,
        "SibSp": 1,
        "Parch": 2,
        "Fare": 26.0,
        "Sex": "female",
        "Embarked": "S",
        "Title": "Miss",
    },
    "Crew/Adult Male Budget": {
        "Pclass": 3,
        "Age": 40.0,
        "SibSp": 0,
        "Parch": 0,
        "Fare": 7.75,
        "Sex": "male",
        "Embarked": "Q",
        "Title": "Mr",
    },
}

TITANIC_FUN_FACTS = [
    "The Titanic sank in the early hours of April 15, 1912 after striking an iceberg the night before.",
    "Only about 705 people survived out of more than 2,200 passengers and crew aboard Titanic.",
    "The ship had 16 major watertight compartments, but the iceberg damaged too many at once.",
    "Titanic's distress calls included both the newer SOS and the older CQD signal.",
    "The Titanic's musicians kept playing during the evacuation to help calm passengers.",
    "The ship's grand staircase became one of the most iconic symbols of Titanic's design.",
]


# -----------------------------
# Styling
# -----------------------------
def apply_custom_style() -> None:
    st.markdown(
        """
        <style>
            .stApp {
                background: linear-gradient(180deg, #050505 0%, #10131a 100%);
                color: #f1f5f9;
            }
            [data-testid="stSidebar"] {
                background: linear-gradient(180deg, #0a0a0a 0%, #111827 100%);
            }
            h1, h2, h3, h4, h5, h6, p, label, span, div {
                color: #e5e7eb;
            }
            .hero-card {
                background: linear-gradient(120deg, #111827 0%, #1f2937 100%);
                color: #f8fafc;
                border-radius: 16px;
                padding: 18px 20px;
                margin-bottom: 10px;
                border: 1px solid #334155;
                box-shadow: 0 10px 28px rgba(0, 0, 0, 0.45);
            }
            .subtle-note {
                color: #cbd5e1;
                font-size: 0.95rem;
            }
            .result-pill {
                display: inline-block;
                padding: 10px 16px;
                border-radius: 999px;
                color: white;
                font-weight: 700;
                letter-spacing: 0.2px;
                margin: 4px 0 10px 0;
            }
            .pill-survived { background: #1f9d70; }
            .pill-not-survived { background: #d64545; }
            .metric-card {
                background: #111827;
                border-radius: 14px;
                padding: 12px 14px;
                border: 1px solid #334155;
            }
            .stButton > button {
                border-radius: 12px;
                border: 1px solid #475569;
            }
            .stNumberInput label p,
            .stSelectbox label p,
            .stTextInput label p {
                font-size: 1.03rem !important;
                font-weight: 600 !important;
                letter-spacing: 0.15px;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


# -----------------------------
# API Helpers
# -----------------------------
def normalize_base_url(url: str) -> str:
    return url.strip().rstrip("/")


def parse_error_response(response: requests.Response) -> str:
    try:
        payload = response.json()
        if isinstance(payload, dict):
            if "detail" in payload:
                return str(payload["detail"])
            return str(payload)
        return str(payload)
    except Exception:
        return response.text or "Unknown API error"


def check_api_health(base_url: str) -> Tuple[bool, Dict[str, Any]]:
    try:
        response = requests.get(f"{base_url}/health", timeout=3)
        if response.status_code == 200:
            payload = response.json()
            if not payload.get("model_loaded", False):
                return False, {"error": "API is running, but the model is not loaded. Train the updated notebook first."}
            return True, payload
        return False, {"error": f"HTTP {response.status_code}: {parse_error_response(response)}"}
    except requests.exceptions.ConnectionError:
        return False, {"error": "Cannot connect to API server."}
    except requests.exceptions.Timeout:
        return False, {"error": "Health check timeout."}
    except Exception as exc:
        return False, {"error": str(exc)}


@st.cache_data(ttl=45)
def get_model_info(base_url: str) -> Dict[str, Any]:
    response = requests.get(f"{base_url}/model-info", timeout=5)
    if response.status_code != 200:
        raise RuntimeError(f"HTTP {response.status_code}: {parse_error_response(response)}")
    return response.json()


def call_prediction_api(base_url: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    try:
        response = requests.post(f"{base_url}/predict", json=payload, timeout=10)
        if response.status_code == 200:
            return response.json()
        return {
            "error": f"API Error ({response.status_code})",
            "details": parse_error_response(response),
        }
    except requests.exceptions.ConnectionError:
        return {"error": "Cannot connect to API. Please ensure Titanic_API is running."}
    except requests.exceptions.Timeout:
        return {"error": "Prediction request timed out."}
    except Exception as exc:
        return {"error": str(exc)}


# -----------------------------
# Session helpers
# -----------------------------
def init_session_state() -> None:
    if "history" not in st.session_state:
        st.session_state.history = []

    for key, value in DEFAULT_INPUTS.items():
        st.session_state.setdefault(key, value)

    st.session_state.setdefault("api_url", DEFAULT_API_BASE_URL)

    # Pick one random fact per session (typically changes on browser refresh/new session)
    if "fun_fact" not in st.session_state:
        st.session_state.fun_fact = random.choice(TITANIC_FUN_FACTS)


def apply_profile(profile_name: str) -> None:
    if profile_name not in PROFILE_PRESETS:
        return
    for key, value in PROFILE_PRESETS[profile_name].items():
        st.session_state[key] = value


def reset_to_defaults() -> None:
    for key, value in DEFAULT_INPUTS.items():
        st.session_state[key] = value


def build_payload() -> Dict[str, Any]:
    return {
        "Pclass": int(st.session_state.Pclass),
        "Age": float(st.session_state.Age),
        "SibSp": int(st.session_state.SibSp),
        "Parch": int(st.session_state.Parch),
        "Fare": float(st.session_state.Fare),
        "Sex": str(st.session_state.Sex),
        "Embarked": str(st.session_state.Embarked),
        "Title": str(st.session_state.Title),
    }


# -----------------------------
# Main App
# -----------------------------
def main() -> None:
    st.set_page_config(
        page_title="Titanic Survival Predictor",
        page_icon="🚢",
        layout="wide",
    )

    init_session_state()
    apply_custom_style()

    # Header (similar style flow as reference app, but enhanced)
    st.markdown(
        """
        <div class="hero-card">
            <h2 style="margin:0;">🚢 Titanic Survival Predictor</h2>
            <p style="margin:6px 0 0 0;">🌊 If you were on the Titanic in 1912... would you survive?</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("<p class='subtle-note'>🎟️ Build your passenger profile, test your fate, and explore your survival odds.</p>", unsafe_allow_html=True)

    with st.expander("🤔 Did You Know?"):
        st.write(st.session_state.fun_fact)

    # Sidebar controls
    st.sidebar.header("⚙️ API Controls")
    st.sidebar.text_input("🔗 API Base URL", key="api_url")
    api_base_url = normalize_base_url(st.session_state.api_url)

    if st.sidebar.button("🔌 Check API Connection", use_container_width=True):
        ok, info = check_api_health(api_base_url)
        if ok:
            st.sidebar.success("API is online")
            st.sidebar.caption(f"Model loaded: {info.get('model_loaded')}")
        else:
            st.sidebar.error(info.get("error", "Unknown error"))

    with st.sidebar.expander("ℹ️ Model Info"):
        if st.button("Load model metadata", key="load_model_info", use_container_width=True):
            try:
                info = get_model_info(api_base_url)
                st.success(f"Model: {info.get('model_type', 'N/A')}")
                st.caption(f"Classes: {info.get('class_labels', {})}")
                st.caption(f"Features: {len(info.get('features', []))}")
            except Exception as exc:
                st.error(str(exc))

    # Quick presets
    st.subheader("🎭 Quick Passenger Presets")
    preset_col1, preset_col2 = st.columns([3, 1])
    with preset_col1:
        selected_profile = st.selectbox(
            "Choose a preset profile",
            ["Custom"] + list(PROFILE_PRESETS.keys()),
            index=0,
        )
    with preset_col2:
        # Spacer to align button with the selectbox input row beside it
        st.markdown("<div style='height: 30px;'></div>", unsafe_allow_html=True)
        if st.button("Apply Preset", key="apply_preset_btn", use_container_width=True) and selected_profile != "Custom":
            apply_profile(selected_profile)
            st.success(f"Applied: {selected_profile}")

    st.divider()

    # Input form (similar to reference app sections)
    st.subheader("🧾 Build Your Titanic Passenger")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.number_input("🚢 Passenger class", min_value=1, max_value=3, step=1, key="Pclass", help="1 = First, 2 = Second, 3 = Third")
        st.number_input("🎂 Age", min_value=0.0, max_value=100.0, step=1.0, key="Age")
        st.selectbox("🧑 Sex", ["male", "female"], key="Sex")

    with col2:
        st.number_input("👨‍👩‍👧‍👦 Number of siblings/spouses aboard", min_value=0, max_value=10, step=1, key="SibSp")
        st.number_input("👶 Number of parents/children aboard", min_value=0, max_value=10, step=1, key="Parch")
        st.selectbox("🧭 Embarked", ["C", "Q", "S"], key="Embarked")

    with col3:
        st.number_input("💷 Fare", min_value=0.0, max_value=600.0, step=1.0, key="Fare")
        st.selectbox("🎩 Title", ["Master", "Miss", "Mr", "Mrs", "Rare"], key="Title")

        # Spacer to align this button with the 3rd-row controls in col1/col2
        st.markdown("<div style='height: 30px;'></div>", unsafe_allow_html=True)

        st.button(
            "♻️ Restore Defaults",
            key="restore_defaults_btn",
            use_container_width=True,
            on_click=reset_to_defaults,
        )

    payload = build_payload()
    st.info(
        f"Passenger Summary → Class: {payload['Pclass']} | Age: {payload['Age']} | "
        f"Sex: {payload['Sex']} | Title: {payload['Title']} | Fare: £{payload['Fare']:.2f}"
    )

    # Prediction action
    if st.button("🔮 Predict Survival", type="primary", use_container_width=True):
        with st.spinner("Contacting Titanic API and generating prediction..."):
            result = call_prediction_api(api_base_url, payload)

        if "error" in result:
            st.error(result["error"])
            if "details" in result:
                st.caption(f"Details: {result['details']}")
        else:
            st.success("Prediction completed successfully")
            prediction = int(result.get("prediction", 0))
            label = result.get("prediction_label", "Unknown")

            if prediction == 1:
                st.balloons()
                st.markdown("### 🎉 You survived this voyage!")
            else:
                st.markdown("### 🧊 Tough voyage... model predicts you would not survive.")

            pill_class = "pill-survived" if prediction == 1 else "pill-not-survived"
            st.markdown(
                f"<span class='result-pill {pill_class}'>Prediction: {label}</span>",
                unsafe_allow_html=True,
            )

            metric_col1, metric_col2 = st.columns(2)
            with metric_col1:
                confidence = float(result.get("confidence", 0.0))
                st.metric("Model Confidence", f"{confidence * 100:.1f}%")
                st.progress(min(max(confidence, 0.0), 1.0))
            with metric_col2:
                st.metric("Predicted Class", prediction)

            st.subheader("📊 Survival Odds")
            probabilities = result.get("probabilities", {})
            if isinstance(probabilities, dict) and probabilities:
                for outcome in ["Survived", "Did Not Survive"]:
                    if outcome in probabilities:
                        prob = float(probabilities[outcome])
                        st.progress(min(max(prob, 0.0), 1.0))
                        st.caption(f"{outcome}: {prob * 100:.2f}%")

                # show any additional labels if present
                for outcome, prob in probabilities.items():
                    if outcome not in {"Survived", "Did Not Survive"}:
                        value = float(prob)
                        st.progress(min(max(value, 0.0), 1.0))
                        st.caption(f"{outcome}: {value * 100:.2f}%")
            else:
                st.caption("No probability output returned by model.")

            history_row = {
                "time": datetime.now().strftime("%H:%M:%S"),
                "Passenger Class": payload["Pclass"],
                "Age": payload["Age"],
                "Sex": payload["Sex"],
                "Fare": payload["Fare"],
                "Title": payload["Title"],
                "Prediction": label,
                "Confidence": round(float(result.get("confidence", 0.0)) * 100, 2),
            }
            st.session_state.history.append(history_row)

    # History section
    if st.session_state.history:
        st.divider()
        st.subheader("📜 Voyage Prediction Log")
        history_df = pd.DataFrame(st.session_state.history)
        st.dataframe(history_df.iloc[::-1], use_container_width=True, hide_index=True)

    # Footer health status (similar to reference app)
    st.divider()
    foot_col1, foot_col2 = st.columns([3, 1])
    with foot_col1:
        st.caption("💡 Start backend first: `uvicorn Titanic_API:app --reload` then run `streamlit run Titanic_UI.py` — then test your Titanic fate! 🚢")
    with foot_col2:
        ok, _ = check_api_health(api_base_url)
        if ok:
            st.success("API Online")
        else:
            st.error("API Offline")


if __name__ == "__main__":
    main()
