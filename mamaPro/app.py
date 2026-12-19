
import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="MamaPro | Maternal Health Risk",
    page_icon="🤰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# CONSTANTS
# ============================================================

MODEL_PATH = "maternal_risk_logreg.joblib"
DATA_PATH = "maternal_risk_data.pkl"

RAW = [
    "Age",
    "BodyTemp",
    "SystolicBP",
    "DiastolicBP",
    "BS",
    "HeartRate"
]

RISK_LABELS = {
    0: "Low Risk",
    1: "Mid Risk",
    2: "High Risk"
}

RISK_COLORS = {
    "Low Risk": "#16A34A",
    "Mid Risk": "#E59A16",
    "High Risk": "#DC2626"
}

# ============================================================
# FEATURE ENGINEERING
# MUST MATCH THE TRAINING NOTEBOOK
# ============================================================

def add_features(d):

    d = d.copy()

    d["PulsePressure"] = (
        d["SystolicBP"] - d["DiastolicBP"]
    )

    d["MAP"] = (
        d["SystolicBP"] + 2 * d["DiastolicBP"]
    ) / 3

    d["ShockIndex"] = (
        d["HeartRate"] / d["SystolicBP"]
    )

    d["TempDev"] = (
        d["BodyTemp"] - 98.6
    ).abs()

    d["HRDev"] = (
        d["HeartRate"] - 78
    ).abs()

    d["SBPDev"] = (
        d["SystolicBP"] - 125
    ).abs()

    d["DBPDev"] = (
        d["DiastolicBP"] - 83
    ).abs()

    d["Hypertension"] = (
        (d["SystolicBP"] >= 140) |
        (d["DiastolicBP"] >= 90)
    ).astype(int)

    d["Fever"] = (
        d["BodyTemp"] >= 100.4
    ).astype(int)

    d["LowTemp"] = (
        d["BodyTemp"] < 97.5
    ).astype(int)

    d["HighHR"] = (
        d["HeartRate"] > 100
    ).astype(int)

    d["LowHR"] = (
        d["HeartRate"] < 60
    ).astype(int)

    d["HighBS"] = (
        d["BS"] >= 6.9
    ).astype(int)

    return d


# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():

    bundle = joblib.load(MODEL_PATH)

    model = bundle["model"]
    raw_features = bundle["raw_features"]
    features = bundle["features"]
    labels = bundle["labels"]

    if list(raw_features) != RAW:
        raise ValueError(
            "Model input feature order does not match the app."
        )

    if list(add_features(
        pd.DataFrame([{
            "Age": 28,
            "BodyTemp": 98.6,
            "SystolicBP": 120,
            "DiastolicBP": 80,
            "BS": 5.5,
            "HeartRate": 78
        }])
    ).columns) != list(features):
        raise ValueError(
            "Feature engineering does not match the saved model."
        )

    return model, raw_features, features, labels


@st.cache_data
def load_dataset():

    try:
        return pd.read_pickle(DATA_PATH)
    except FileNotFoundError:
        return None


try:
    model, RAW, FEATURES, LABELS = load_model()
    model_error = None

except Exception as e:
    model = None
    model_error = str(e)


# ============================================================
# PREDICTION FUNCTION
# ============================================================

def validate_inputs(values):

    age = values["Age"]
    temp = values["BodyTemp"]
    sbp = values["SystolicBP"]
    dbp = values["DiastolicBP"]
    bs = values["BS"]
    hr = values["HeartRate"]

    if not all(np.isfinite(v) for v in values.values()):
        raise ValueError("All measurements must be finite numbers.")

    if not 10 <= age <= 60:
        raise ValueError("Age must be between 10 and 60 years.")

    if not 95 <= temp <= 106:
        raise ValueError("Body temperature must be between 95°F and 106°F.")

    if not 70 <= sbp <= 200:
        raise ValueError("Systolic BP must be between 70 and 200 mmHg.")

    if not 40 <= dbp <= 130:
        raise ValueError("Diastolic BP must be between 40 and 130 mmHg.")

    if sbp <= dbp:
        raise ValueError("Systolic BP must be greater than diastolic BP.")

    if bs <= 0:
        raise ValueError("Blood glucose must be greater than zero.")

    if not 40 <= hr <= 180:
        raise ValueError("Heart rate must be between 40 and 180 bpm.")



def predict_maternal_risk(values):

    validate_inputs(values)

    input_df = pd.DataFrame(
        [values],
        columns=RAW
    )

    processed = add_features(input_df)

    predicted_class = int(model.predict(processed)[0])

    probabilities = model.predict_proba(processed)[0]

    # Convert numeric class labels into display labels
    predicted_label = str(LABELS[predicted_class]).title()

    probability_dict = {}

    for i, class_id in enumerate(model.classes_):
        risk_name = str(LABELS[int(class_id)]).title()
        probability_dict[risk_name] = float(probabilities[i])

    return {
        "predicted_class": predicted_class,
        "prediction": predicted_label,
        "probabilities": probability_dict
    }



# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown("""
<style>

.main {
    background-color: #F8FAFC;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

.metric-card {
    background: white;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #E2E8F0;
}

.small-text {
    color: #64748B;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.title("🤰 MamaPro")

    st.caption("Maternal Health Risk Prediction System")

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Risk Prediction",
            "Scenario Testing",
            "Model Evaluation",
            "Dataset Analysis"
        ]
    )

    st.divider()

    if model is not None:
        st.success("Model loaded successfully")
    else:
        st.error("Model unavailable")

    st.caption("Experimental machine learning application")


# ============================================================
# MODEL ERROR
# ============================================================

if model is None:

    st.title("Model Loading Error")

    st.error(
        "The trained model could not be loaded."
    )

    st.code(str(model_error))

    st.warning(
        "Check the scikit-learn and other dependency "
        "versions used when exporting the model."
    )

    st.stop()


# ============================================================
# DASHBOARD
# ============================================================

if page == "Dashboard":

    st.title("Maternal Health Risk Dashboard")

    st.write(
        "A machine learning application that predicts "
        "maternal health risk categories from clinical measurements."
    )

    st.divider()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Prediction Classes",
        "3",
        "Low / Mid / High"
    )

    col2.metric(
        "Clinical Inputs",
        "6",
        "Required measurements"
    )

    col3.metric(
        "Model",
        "Logistic Regression",
        "Spline + Polynomial Features"
    )

    st.divider()

    st.subheader("Clinical Input Variables")

    descriptions = {
        "Age": "Maternal age in years.",
        "BodyTemp": "Body temperature in Fahrenheit.",
        "SystolicBP": "Systolic blood pressure in mmHg.",
        "DiastolicBP": "Diastolic blood pressure in mmHg.",
        "BS": "Blood glucose using the training dataset's unit.",
        "HeartRate": "Heart rate in beats per minute."
    }

    for feature, description in descriptions.items():
        st.markdown(
            f"**{feature}:** {description}"
        )

    st.divider()

    st.subheader("How the Model Works")

    st.markdown("""
    1. Accepts six maternal clinical measurements.
    2. Generates engineered clinical features.
    3. Applies spline transformations and polynomial interactions.
    4. Standardizes the transformed features.
    5. Uses multinomial Logistic Regression to predict a risk category.
    6. Returns probabilities for the three risk categories.
    """)

    st.info(
        "This application provides experimental machine learning "
        "predictions. It is not a medical diagnostic tool."
    )


# ============================================================
# RISK PREDICTION
# ============================================================


elif page == "Risk Prediction":

    st.title("Maternal Health Risk Assessment")
    st.write(
        "Enter the patient's clinical measurements below "
        "to generate a maternal health risk prediction."
    )

    st.divider()

    with st.form("maternal_prediction_form"):

        st.subheader("Patient Information")

        col1, col2 = st.columns(2)

        with col1:
            age = st.number_input(
                "Maternal Age (years)",
                min_value=10,
                max_value=60,
                value=28,
                step=1
            )

            systolic = st.number_input(
                "Systolic Blood Pressure (mmHg)",
                min_value=70,
                max_value=200,
                value=120,
                step=1
            )

            glucose = st.number_input(
                "Blood Glucose (dataset unit)",
                min_value=0.1,
                value=5.5,
                step=0.1,
                format="%.2f"
            )

        with col2:
            temperature = st.number_input(
                "Body Temperature (°F)",
                min_value=95.0,
                max_value=106.0,
                value=98.6,
                step=0.1
            )

            diastolic = st.number_input(
                "Diastolic Blood Pressure (mmHg)",
                min_value=40,
                max_value=130,
                value=80,
                step=1
            )

            heart_rate = st.number_input(
                "Heart Rate (bpm)",
                min_value=40,
                max_value=180,
                value=78,
                step=1
            )

        st.divider()

        submitted = st.form_submit_button(
            "Generate Risk Prediction",
            type="primary",
            use_container_width=True
        )

    if submitted:

        patient_data = {
            "Age": float(age),
            "BodyTemp": float(temperature),
            "SystolicBP": float(systolic),
            "DiastolicBP": float(diastolic),
            "BS": float(glucose),
            "HeartRate": float(heart_rate)
        }

        try:

            result = predict_maternal_risk(patient_data)

            prediction = result["prediction"]
            probabilities = result["probabilities"]

            st.divider()
            st.subheader("Prediction Results")

            color = RISK_COLORS[prediction]

            st.markdown(
                f"""
                <div style="
                    background-color:{color};
                    padding:25px;
                    border-radius:12px;
                    color:white;
                    text-align:center;">
                    <p style="font-size:16px;">
                        PREDICTED MATERNAL RISK
                    </p>
                    <h1>{prediction}</h1>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.write("")

            st.subheader("Risk Probability Breakdown")

            for risk in ["Low Risk", "Mid Risk", "High Risk"]:

                probability = probabilities[risk]

                st.write(
                    f"**{risk}: {probability * 100:.2f}%**"
                )

                st.progress(probability)

            st.divider()

            st.subheader("Patient Clinical Measurements")

            st.dataframe(
                pd.DataFrame([patient_data]),
                use_container_width=True,
                hide_index=True
            )

            st.info(
                "This prediction is generated by a machine learning "
                "model and must not replace professional clinical "
                "assessment."
            )

        except ValueError as error:
            st.error(str(error))

        except Exception as error:
            st.error(f"Prediction failed: {error}")


# ============================================================
# SCENARIO TESTING
# ============================================================

elif page == "Scenario Testing":

    st.title("Clinical Scenario Testing")

    st.write(
        "Compare model predictions across different combinations "
        "of clinical measurements."
    )

    if "scenarios" not in st.session_state:
        st.session_state.scenarios = []

    with st.form("scenario_form"):

        scenario_name = st.text_input(
            "Scenario name",
            value="Scenario 1"
        )

        col1, col2 = st.columns(2)

        with col1:

            age = st.number_input(
                "Age",
                min_value=0.0,
                value=28.0,
                key="sc_age"
            )

            sbp = st.number_input(
                "Systolic BP",
                min_value=0.0,
                value=120.0,
                key="sc_sbp"
            )

            bs = st.number_input(
                "Blood Glucose",
                min_value=0.0,
                value=5.5,
                key="sc_bs"
            )

        with col2:

            temp = st.number_input(
                "Body Temperature (°F)",
                min_value=0.0,
                value=98.6,
                key="sc_temp"
            )

            dbp = st.number_input(
                "Diastolic BP",
                min_value=0.0,
                value=80.0,
                key="sc_dbp"
            )

            hr = st.number_input(
                "Heart Rate",
                min_value=0.0,
                value=78.0,
                key="sc_hr"
            )

        add_scenario = st.form_submit_button(
            "Add Scenario",
            use_container_width=True
        )

    if add_scenario:

        values = {
            "Age": age,
            "BodyTemp": temp,
            "SystolicBP": sbp,
            "DiastolicBP": dbp,
            "BS": bs,
            "HeartRate": hr
        }

        try:

            result = predict_maternal_risk(values)

            st.session_state.scenarios.append({
                "Scenario": scenario_name,
                **values,
                "Prediction": result["prediction"],
                **{
                    f"{k} Probability": v
                    for k, v in result["probabilities"].items()
                }
            })

            st.success("Scenario added successfully.")

        except ValueError as e:

            st.error(str(e))

    if st.session_state.scenarios:

        st.divider()

        st.subheader("Scenario Comparison")

        scenario_df = pd.DataFrame(
            st.session_state.scenarios
        )

        st.dataframe(
            scenario_df,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download Scenario Results",
            data=scenario_df.to_csv(index=False),
            file_name="maternal_scenario_results.csv",
            mime="text/csv"
        )

        if st.button("Clear Scenarios"):
            st.session_state.scenarios = []
            st.rerun()


# ============================================================
# MODEL EVALUATION
# ============================================================

elif page == "Model Evaluation":

    st.title("Model Evaluation")

    st.write(
        "Evaluate the trained model using an independent, "
        "labeled test dataset."
    )

    st.warning(
        "Do not upload the original training dataset as the test set. "
        "Your final model was fitted on the entire dataset."
    )

    uploaded_test = st.file_uploader(
        "Upload independent test CSV",
        type=["csv"]
    )

    if uploaded_test is not None:

        try:

            test_df = pd.read_csv(uploaded_test)
            test_df.columns = test_df.columns.str.strip()

            required = RAW + ["Risk"]

            missing = [
                col for col in required
                if col not in test_df.columns
            ]

            if missing:
                st.error(
                    f"Missing required columns: {missing}. "
                    "The CSV must contain the six raw features "
                    "and a Risk column encoded as 0, 1, or 2."
                )

            else:

                test_df = test_df[required].dropna()

                valid_labels = test_df["Risk"].isin([0, 1, 2])

                test_df = test_df[valid_labels]

                X_eval = add_features(
                    test_df[RAW].astype(float)
                )

                y_true = test_df["Risk"].astype(int)

                y_pred = model.predict(X_eval)

                acc = accuracy_score(y_true, y_pred)

                precision = precision_score(
                    y_true, y_pred,
                    average="macro",
                    zero_division=0
                )

                recall = recall_score(
                    y_true, y_pred,
                    average="macro",
                    zero_division=0
                )

                f1 = f1_score(
                    y_true, y_pred,
                    average="macro",
                    zero_division=0
                )

                st.divider()

                c1, c2, c3, c4 = st.columns(4)

                c1.metric("Accuracy", f"{acc:.2%}")
                c2.metric("Macro Precision", f"{precision:.2%}")
                c3.metric("Macro Recall", f"{recall:.2%}")
                c4.metric("Macro F1", f"{f1:.2%}")

                st.subheader("Classification Report")

                report = classification_report(
                    y_true,
                    y_pred,
                    labels=[0, 1, 2],
                    target_names=[
                        "Low Risk",
                        "Mid Risk",
                        "High Risk"
                    ],
                    output_dict=True,
                    zero_division=0
                )

                st.dataframe(
                    pd.DataFrame(report).transpose(),
                    use_container_width=True
                )

                st.subheader("Confusion Matrix")

                cm = confusion_matrix(
                    y_true,
                    y_pred,
                    labels=[0, 1, 2]
                )

                fig, ax = plt.subplots(figsize=(7, 5))

                sns.heatmap(
                    cm,
                    annot=True,
                    fmt="d",
                    cmap="Blues",
                    xticklabels=[
                        "Low Risk",
                        "Mid Risk",
                        "High Risk"
                    ],
                    yticklabels=[
                        "Low Risk",
                        "Mid Risk",
                        "High Risk"
                    ],
                    ax=ax
                )

                ax.set_xlabel("Predicted Risk")
                ax.set_ylabel("Actual Risk")

                st.pyplot(fig)
                plt.close(fig)

        except Exception as e:

            st.error(f"Evaluation failed: {e}")


# ============================================================
# DATASET ANALYSIS
# ============================================================

elif page == "Dataset Analysis":

    st.title("Dataset Analysis")

    df = load_dataset()

    if df is None:

        st.warning(
            "maternal_risk_data.pkl was not found. "
            "Place it in the project root directory."
        )

    else:

        st.subheader("Dataset Overview")

        c1, c2, c3 = st.columns(3)

        c1.metric("Total Records", f"{len(df):,}")

        c2.metric("Total Columns", len(df.columns))

        c3.metric(
            "Missing Values",
            int(df.isnull().sum().sum())
        )

        st.divider()

        st.subheader("Risk Distribution")

        if "Risk" in df.columns:

            counts = (
                df["Risk"]
                .map(RISK_LABELS)
                .value_counts()
                .reindex(
                    ["Low Risk", "Mid Risk", "High Risk"],
                    fill_value=0
                )
            )

            fig, ax = plt.subplots(figsize=(8, 4))

            counts.plot(
                kind="bar",
                ax=ax
            )

            ax.set_ylabel("Number of Records")
            ax.set_xlabel("Maternal Risk Category")
            ax.set_title("Maternal Risk Class Distribution")

            st.pyplot(fig)
            plt.close(fig)

        st.divider()

        st.subheader("Clinical Measurements")

        available_features = [
            col for col in RAW
            if col in df.columns
        ]

        st.dataframe(
            df[available_features].describe().transpose(),
            use_container_width=True
        )

        with st.expander("View Dataset Records"):

            st.dataframe(
                df,
                use_container_width=True
            )

# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "MamaPro | Maternal Health Risk Prediction System | "
    "Academic Capstone Project"
)

st.caption(
    "This application is for research and educational purposes. "
    "Predictions must not replace professional clinical assessment."
)
