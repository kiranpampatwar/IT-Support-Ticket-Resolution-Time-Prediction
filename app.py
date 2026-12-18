
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# -------------------------------
# PAGE CONFIGURATION
# -------------------------------

st.set_page_config(
    page_title="IT Ticket Resolution Predictor",
    page_icon="🎫",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = BASE_DIR / "model_artifacts"

MODEL_PATH = ARTIFACT_DIR / "ticket_resolution_model.pkl"
FEATURE_PATH = ARTIFACT_DIR / "model_features.pkl"
METRICS_PATH = ARTIFACT_DIR / "model_metrics.csv"

st.title("🎫 IT Support Ticket Resolution Time Prediction")
st.write(
    "Predict the expected resolution time of an IT support ticket "
    "using machine learning."
)

# -------------------------------
# LOAD MODEL
# -------------------------------

@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    features = joblib.load(FEATURE_PATH)
    return model, features

try:
    model, saved_features = load_model()

except Exception as e:
    st.error("Unable to load model.")
    st.exception(e)
    st.stop()

# Exact features used by the trained preprocessing pipeline
features = [
    "priority",
    "category",
    "subcategory",
    "urgency",
    "impact",
    "contact_type"
]

# Check that all required columns exist
if not all(feature in saved_features for feature in features):
    st.error("The saved model feature list does not match the expected features.")
    st.stop()

preprocessor = model.named_steps["preprocessor"]

# Read categories learned during model training
encoder = (
    preprocessor
    .named_transformers_["cat"]
    .named_steps["encoder"]
)

categorical_columns = list(
    preprocessor.named_transformers_["cat"].feature_names_in_
)

category_options = dict(
    zip(categorical_columns, encoder.categories_)
)

# -------------------------------
# INPUT FORM
# -------------------------------

st.subheader("Enter IT Ticket Details")

st.info(
    "Select the ticket details below. "
    "These are the six features used by the trained model."
)

with st.form("ticket_form"):

    col1, col2 = st.columns(2)

    user_inputs = {}

    for index, feature in enumerate(features):

        options = category_options[feature]
        options = [str(value) for value in options]

        with (col1 if index % 2 == 0 else col2):

            user_inputs[feature] = st.selectbox(
                feature.replace("_", " ").title(),
                options=options
            )

    predict_button = st.form_submit_button(
        "Predict Resolution Time",
        use_container_width=True
    )

# -------------------------------
# MAKE PREDICTION
# -------------------------------

if predict_button:

    try:
        input_df = pd.DataFrame(
            [user_inputs],
            columns=features
        )

        # Include knowledge as a placeholder because the original
        # fitted pipeline expects the original seven-column schema.
        # The trained preprocessor drops this column.
        input_df["knowledge"] = np.nan

        # Preserve the original training feature order
        input_df = input_df[saved_features]

        prediction = float(model.predict(input_df)[0])

        if not np.isfinite(prediction):
            st.error("The model returned an invalid prediction.")

        else:
            prediction = max(0, prediction)

            st.success("Prediction generated successfully!")

            result1, result2 = st.columns(2)

            result1.metric(
                "Predicted Resolution Time",
                f"{prediction:.2f} hours"
            )

            result2.metric(
                "Equivalent Days",
                f"{prediction / 24:.2f} days"
            )

            st.caption(
                "This is an estimated resolution time, "
                "not a guaranteed service completion time."
            )

    except Exception as e:
        st.error("Prediction failed.")
        st.exception(e)

# -------------------------------
# MODEL PERFORMANCE
# -------------------------------

st.divider()
st.subheader("Model Performance")

if METRICS_PATH.exists():

    try:
        metrics = pd.read_csv(METRICS_PATH)
        st.dataframe(metrics, use_container_width=True)

    except Exception as e:
        st.warning(f"Unable to load metrics: {e}")

else:
    st.info("Model metrics file is not available.")

# -------------------------------
# FOOTER
# -------------------------------

st.divider()

st.caption(
    "Machine Learning Portfolio Project | Python | Scikit-learn | Streamlit"
)
