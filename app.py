from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# --------------------------------------------------
# 1. Page configuration
# --------------------------------------------------
st.set_page_config(
    page_title="ASD Screening System",
    page_icon="🧩",
    layout="centered"
)

st.title("ASD Screening System")
st.write(
    "Complete the screening inputs below. "
    "The system will use the saved Stacking Classifier to generate a model prediction."
)

# --------------------------------------------------
# 2. Load the saved Stacking Model
# Keep the PKL file in the same folder as app.py.
# --------------------------------------------------
MODEL_PATH = Path(__file__).parent / "Autism_Stacking_Model (3).pkl"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

try:
    model = load_model()
except FileNotFoundError:
    st.error(
        "Model file not found. Put 'Autism_Stacking_Model (3).pkl' "
        "in the same folder as app.py."
    )
    st.stop()
except Exception as error:
    st.error(f"Could not load the model: {error}")
    st.stop()

# The exact feature order recorded in the uploaded PKL.
FEATURES = [
    "A1_Score", "A2_Score", "A3_Score", "A4_Score", "A5_Score",
    "A6_Score", "A7_Score", "A8_Score", "A9_Score", "A10_Score",
    "age", "gender", "jundice", "austim in family"
]

# --------------------------------------------------
# 3. Input form
# --------------------------------------------------
st.header("1. Screening Questions")
st.caption(
    "Choose Yes or No for each A-score item. "
    "Use the original questionnaire wording when presenting these items to users."
)

with st.form("asd_input_form"):
    st.subheader("A-score responses")

    answers = {}
    columns = st.columns(2)

    for index in range(1, 11):
        with columns[(index - 1) % 2]:
            answers[f"A{index}_Score"] = st.selectbox(
                f"A{index}_Score",
                options=["No", "Yes"],
                index=0,
                key=f"a{index}"
            )

    st.divider()
    st.header("2. Child Information")

    age = st.number_input(
        "Age (years)",
        min_value=4,
        max_value=11,
        value=6,
        step=1,
        help="The uploaded training dataset contains ages from 4 to 11 years."
    )

    gender_choice = st.radio(
        "Gender",
        options=["Female", "Male"],
        horizontal=True
    )

    jaundice_choice = st.radio(
        "History of jaundice",
        options=["No", "Yes"],
        horizontal=True
    )

    family_choice = st.radio(
        "Autism in family",
        options=["No", "Yes"],
        horizontal=True
    )

    submitted = st.form_submit_button(
        "Predict",
        use_container_width=True,
        type="primary"
    )

# --------------------------------------------------
# 4. Convert UI inputs to the model's training encoding
# Encoding inferred from the CSV values and checked
# against the saved model's predictions on those rows:
# Female=0, Male=1; No=0, Yes=1.
# --------------------------------------------------
if submitted:
    input_values = {
        **{
            feature: 1 if answers[feature] == "Yes" else 0
            for feature in FEATURES[:10]
        },
        "age": int(age),
        "gender": 1 if gender_choice == "Male" else 0,
        "jundice": 1 if jaundice_choice == "Yes" else 0,
        "austim in family": 1 if family_choice == "Yes" else 0
    }

    # Preserve the exact feature order expected by the PKL.
    input_df = pd.DataFrame(
        [[input_values[feature] for feature in FEATURES]],
        columns=FEATURES
    )

    # --------------------------------------------------
    # 5. Prediction
    # --------------------------------------------------
    try:
        prediction = int(model.predict(input_df)[0])

        st.divider()
        st.header("3. Prediction Result")

        # Uploaded dataset target encoding: NO=0, YES=1.
        if prediction == 1:
            st.warning("Model output: YES")
            st.write("The model identified an ASD-positive class.")
        else:
            st.success("Model output: NO")
            st.write("The model identified an ASD-negative class.")

        # Show probability only if the model supports it.
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(input_df)[0]
            class_probabilities = {
                int(label): float(probability)
                for label, probability in zip(model.classes_, probabilities)
            }

            no_probability = class_probabilities.get(0)
            yes_probability = class_probabilities.get(1)

            if no_probability is not None and yes_probability is not None:
                st.subheader("Model Class Probabilities")
                st.write(f"NO: {no_probability:.2%}")
                st.progress(no_probability)
                st.write(f"YES: {yes_probability:.2%}")
                st.progress(yes_probability)

        with st.expander("View submitted model inputs"):
            st.dataframe(input_df, use_container_width=True)

    except Exception as error:
        st.error(f"Prediction failed: {error}")

# --------------------------------------------------
# 6. Important information
# --------------------------------------------------
st.divider()
st.caption(
    "Important: This is an ML-based screening/research prototype, not a "
    "clinical diagnosis. A qualified healthcare professional must assess "
    "the child before any diagnostic conclusion."
)