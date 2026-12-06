
import os
import joblib
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Industrial Equipment Monitoring",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>

/* Dashboard metric cards */
div[data-testid="stMetric"] {
    background-color: #12352b !important;
    padding: 20px !important;
    border-radius: 12px !important;
    border: 1px solid #246b52 !important;
}

/* Metric labels */
div[data-testid="stMetricLabel"],
div[data-testid="stMetricLabel"] p {
    color: #d1fae5 !important;
}

/* Metric values */
div[data-testid="stMetricValue"],
div[data-testid="stMetricValue"] div {
    color: #ffffff !important;
}

.main {
    background-color: #f5f7fb;
}
[data-testid="stMetric"] {
    background-color: white;
    padding: 18px;
    border-radius: 10px;
    border: 1px solid #e5e7eb;
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# 2. PROJECT CONFIGURATION
# =========================================================

MODEL_DIR = "models"

BUNDLE_PATH = os.path.join(
    MODEL_DIR,
    "anomaly_detection_bundle.pkl"
)

EVALUATION_PATH = os.path.join(
    MODEL_DIR,
    "model_evaluation_results.csv"
)

REQUIRED_SENSOR_COLUMNS = [
    "Temperature (°C)",
    "Pressure (bar)",
    "Vibration (mm/s)"
]

TARGET_COLUMN = "Fault Label"


# =========================================================
# 3. LOAD TRAINED MODELS
# =========================================================

@st.cache_resource
def load_model_bundle():

    bundle = joblib.load(BUNDLE_PATH)

    if not isinstance(bundle, dict):
        raise ValueError(
            "The model bundle must contain a dictionary."
        )

    required_keys = [
        "models",
        "scaler",
        "feature_columns"
    ]

    for key in required_keys:

        if key not in bundle:
            raise KeyError(
                f"Missing '{key}' in model bundle."
            )

    return bundle


if not os.path.exists(BUNDLE_PATH):

    st.error(
        "Model bundle not found. "
        "Please run your training notebook first."
    )

    st.stop()


try:

    bundle = load_model_bundle()

    models = bundle["models"]

    scaler = bundle["scaler"]

    feature_columns = list(
        bundle["feature_columns"]
    )

    sensor_columns = bundle.get(
        "sensor_columns",
        REQUIRED_SENSOR_COLUMNS
    )

    best_model_name = bundle.get(
        "best_model_name",
        "Not specified"
    )

except Exception as error:

    st.error(f"Unable to load models: {error}")

    st.stop()


if not models:

    st.error("No trained models were found in the bundle.")

    st.stop()


# =========================================================
# 4. LOAD SAVED MODEL EVALUATION RESULTS
# =========================================================

def load_evaluation_results():

    saved_results = bundle.get(
        "evaluation_results"
    )

    if saved_results is not None:

        try:

            return pd.DataFrame(saved_results)

        except Exception:
            pass

    if os.path.exists(EVALUATION_PATH):

        return pd.read_csv(EVALUATION_PATH)

    return pd.DataFrame()


evaluation_results = load_evaluation_results()


# =========================================================
# 5. SIDEBAR
# =========================================================

st.sidebar.title("🏭 Industrial Monitoring")

st.sidebar.caption(
    "Machine Learning Anomaly Detection System"
)

st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Model Performance",
        "Test Data Prediction",
        "Individual Prediction",
        "About Project"
    ]
)

st.sidebar.divider()

st.sidebar.success("Trained Models Loaded")

st.sidebar.write(
    "**Available Algorithms**"
)

for model_name in models:

    st.sidebar.write("•", model_name)


# =========================================================
# 6. FEATURE ENGINEERING
# =========================================================

def create_features(data):

    df = data.copy()

    missing_columns = [
        col for col in REQUIRED_SENSOR_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:

        raise ValueError(
            "Missing sensor columns: "
            + ", ".join(missing_columns)
        )

    for col in REQUIRED_SENSOR_COLUMNS:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    if df[REQUIRED_SENSOR_COLUMNS].isnull().any().any():

        raise ValueError(
            "Sensor data contains missing or invalid values. "
            "Please clean the CSV before prediction."
        )

    df["Temperature_Pressure_Ratio"] = (
        df["Temperature (°C)"] /
        (
            df["Pressure (bar)"].abs()
            + 0.001
        )
    )

    df["Vibration_Temperature"] = (
        df["Vibration (mm/s)"] *
        df["Temperature (°C)"]
    )

    df["Sensor_Mean"] = df[
        REQUIRED_SENSOR_COLUMNS
    ].mean(axis=1)

    df["Sensor_Std"] = df[
        REQUIRED_SENSOR_COLUMNS
    ].std(axis=1)

    df["Sensor_Intensity"] = (
        df["Temperature (°C)"] +
        df["Pressure (bar)"] +
        df["Vibration (mm/s)"]
    )

    return df


# =========================================================
# 7. PREPARE DATA FOR PREDICTION
# =========================================================

def prepare_data(data):

    features = create_features(data)

    missing_features = [
        col for col in feature_columns
        if col not in features.columns
    ]

    if missing_features:

        raise ValueError(
            "Feature mismatch. Missing features: "
            + ", ".join(missing_features)
        )

    X = features[feature_columns].copy()

    X = X.replace(
        [np.inf, -np.inf],
        np.nan
    )

    if X.isnull().any().any():

        raise ValueError(
            "Generated features contain missing values."
        )

    X_scaled = scaler.transform(X)

    return X_scaled


# =========================================================
# 8. PREDICTION FUNCTION
# =========================================================

def predict_all_models(data):

    X_scaled = prepare_data(data)

    results = {}

    for model_name, model in models.items():

        predictions = model.predict(X_scaled)

        # -1 means anomaly, +1 means normal
        anomaly_predictions = np.where(
            predictions == -1,
            1,
            0
        )

        # Higher score indicates more abnormal behaviour
        if hasattr(model, "decision_function"):

            scores = -model.decision_function(
                X_scaled
            )

        elif hasattr(model, "score_samples"):

            scores = -model.score_samples(
                X_scaled
            )

        else:

            scores = np.full(
                len(predictions),
                np.nan
            )

        results[model_name] = {
            "predictions": anomaly_predictions,
            "scores": scores
        }

    return results


# =========================================================
# 9. TARGET LABEL CONVERSION
# =========================================================

def convert_labels(labels):

    if pd.api.types.is_numeric_dtype(labels):

        numeric_labels = pd.to_numeric(
            labels,
            errors="coerce"
        )

        if numeric_labels.isnull().any():

            raise ValueError(
                "Fault labels contain invalid values."
            )

        # Assumes 0 = normal and non-zero = fault
        return (numeric_labels != 0).astype(int).to_numpy()

    normalized = (
        labels.astype(str)
        .str.strip()
        .str.lower()
    )

    normal_values = [
        "0",
        "normal",
        "healthy",
        "no fault",
        "no_fault"
    ]

    anomaly_values = [
        "1",
        "2",
        "3",
        "fault",
        "anomaly",
        "abnormal",
        "bearing fault",
        "overheating"
    ]

    converted = []

    for value in normalized:

        if value in normal_values:

            converted.append(0)

        elif value in anomaly_values:

            converted.append(1)

        else:

            raise ValueError(
                f"Unknown target label: {value}. "
                "Please check the label values."
            )

    return np.array(converted)


# =========================================================
# 10. CALCULATE TEST METRICS
# =========================================================

def calculate_metrics(y_true, y_pred, scores):

    metrics = {

        "Accuracy": accuracy_score(
            y_true,
            y_pred
        ),

        "Precision": precision_score(
            y_true,
            y_pred,
            zero_division=0
        ),

        "Recall": recall_score(
            y_true,
            y_pred,
            zero_division=0
        ),

        "F1 Score": f1_score(
            y_true,
            y_pred,
            zero_division=0
        )
    }

    if len(np.unique(y_true)) == 2:

        metrics["ROC AUC"] = roc_auc_score(
            y_true,
            scores
        )

    else:

        metrics["ROC AUC"] = np.nan

    return metrics


# =========================================================
# 11. DASHBOARD
# =========================================================

if page == "Dashboard":

    st.title("📊 Industrial Equipment Dashboard")

    st.write(
        "Monitor equipment behaviour and detect abnormal "
        "sensor readings using trained Machine Learning models."
    )

    st.divider()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Trained Models",
        len(models)
    )

    col2.metric(
        "Sensor Parameters",
        len(REQUIRED_SENSOR_COLUMNS)
    )

    col3.metric(
        "Engineered Features",
        len(feature_columns)
    )

    col4.metric(
        "Best Model",
        best_model_name
    )

    st.divider()

    st.subheader("Machine Learning Algorithms")

    algorithm_cols = st.columns(len(models))

    for index, model_name in enumerate(models):

        algorithm_cols[index].success(
            model_name
        )

    st.divider()

    st.subheader("Saved Model Evaluation")

    if not evaluation_results.empty:

        st.dataframe(
            evaluation_results,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info(
            "No saved evaluation results were found. "
            "Check your notebook output or model_evaluation_results.csv."
        )

    st.divider()

    st.subheader("System Information")

    st.write(
        "**Prediction Type:** Unsupervised Anomaly Detection"
    )

    st.write(
        "**Algorithms:** Isolation Forest, One-Class SVM, "
        "Local Outlier Factor"
    )

    st.write(
        "**Input Parameters:** Temperature, Pressure, Vibration"
    )


# =========================================================
# 12. MODEL PERFORMANCE
# =========================================================

elif page == "Model Performance":

    st.title("📈 Model Performance Analysis")

    st.write(
        "View the saved evaluation metrics from your trained models."
    )

    st.divider()

    # Show training metrics only if they were saved separately
    training_metrics = bundle.get(
        "training_metrics"
    )

    if training_metrics is not None:

        st.subheader("Training Metrics")

        training_df = pd.DataFrame(
            training_metrics
        )

        st.dataframe(
            training_df,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info(
            "Separate training metrics were not saved in your "
            "existing model bundle. The saved evaluation table "
            "below is displayed as model evaluation, not labelled "
            "as training accuracy."
        )

    st.divider()

    st.subheader("Saved Model Evaluation Metrics")

    if not evaluation_results.empty:

        st.dataframe(
            evaluation_results,
            use_container_width=True,
            hide_index=True
        )

        numeric_columns = evaluation_results.select_dtypes(
            include=np.number
        ).columns.tolist()

        metric_columns = [
            col for col in numeric_columns
            if col.lower() in [
                "accuracy",
                "precision",
                "recall",
                "f1 score",
                "f1_score",
                "roc auc",
                "roc_auc"
            ]
        ]

        if metric_columns:

            model_column = next(
                (
                    col for col in evaluation_results.columns
                    if col.lower() == "model"
                ),
                None
            )

            if model_column:

                st.subheader("Model Comparison Chart")

                chart_data = evaluation_results.set_index(
                    model_column
                )[metric_columns]

                st.bar_chart(chart_data)

    else:

        st.warning(
            "No model evaluation file is available."
        )

    st.divider()

    st.write(
        "**Best model recorded in bundle:**",
        best_model_name
    )


# =========================================================
# 13. TEST DATA UPLOAD AND PREDICTION
# =========================================================

elif page == "Test Data Prediction":

    st.title("📂 Test Dataset Upload")

    st.write(
        "Upload a separate test CSV file to evaluate your "
        "trained anomaly detection models."
    )

    st.info(
        "Your uploaded CSV must contain Temperature (°C), "
        "Pressure (bar), and Vibration (mm/s). "
        "Fault Label is optional but required for calculating "
        "accuracy and other actual test metrics."
    )

    uploaded_file = st.file_uploader(
        "Upload Test CSV File",
        type=["csv"],
        key="test_csv"
    )

    if uploaded_file is not None:

        try:

            test_df = pd.read_csv(uploaded_file)

            st.subheader("Uploaded Test Dataset")

            st.write(
                f"Total test records: {len(test_df)}"
            )

            st.dataframe(
                test_df.head(10),
                use_container_width=True
            )

            missing_columns = [
                col for col in REQUIRED_SENSOR_COLUMNS
                if col not in test_df.columns
            ]

            if missing_columns:

                st.error(
                    "Missing required columns: "
                    + ", ".join(missing_columns)
                )

            elif len(test_df) == 0:

                st.error("The uploaded CSV is empty.")

            else:

                if st.button(
                    "Run Test Dataset Prediction",
                    type="primary"
                ):

                    with st.spinner(
                        "Analyzing test dataset..."
                    ):

                        prediction_results = predict_all_models(
                            test_df
                        )

                    output_df = test_df.copy()

                    for model_name, result in prediction_results.items():

                        safe_name = (
                            model_name
                            .replace(" ", "_")
                            .replace("-", "_")
                        )

                        output_df[
                            safe_name + "_Status"
                        ] = np.where(
                            result["predictions"] == 1,
                            "Anomaly",
                            "Normal"
                        )

                        output_df[
                            safe_name + "_Score"
                        ] = result["scores"]

                    st.session_state[
                        "test_output"
                    ] = output_df

                    st.session_state[
                        "test_predictions"
                    ] = prediction_results

                    st.session_state[
                        "test_original"
                    ] = test_df

                    st.success(
                        "Test dataset prediction completed!"
                    )

        except Exception as error:

            st.error(
                f"Unable to process the uploaded CSV: {error}"
            )

    # Display prediction results after processing
    if "test_output" in st.session_state:

        output_df = st.session_state["test_output"]

        prediction_results = st.session_state[
            "test_predictions"
        ]

        original_df = st.session_state[
            "test_original"
        ]

        st.divider()

        st.subheader("Test Prediction Results")

        st.dataframe(
            output_df,
            use_container_width=True
        )

        # Use the best model if it exists, otherwise first model
        selected_model = (
            best_model_name
            if best_model_name in prediction_results
            else list(prediction_results.keys())[0]
        )

        st.subheader("Anomaly Summary")

        selected_result = prediction_results[
            selected_model
        ]

        anomaly_count = int(
            np.sum(selected_result["predictions"] == 1)
        )

        normal_count = int(
            np.sum(selected_result["predictions"] == 0)
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Records",
            len(output_df)
        )

        col2.metric(
            "Normal Records",
            normal_count
        )

        col3.metric(
            "Anomalies",
            anomaly_count
        )

        # Distribution chart
        chart_df = pd.DataFrame({
            "Condition": [
                "Normal",
                "Anomaly"
            ],
            "Count": [
                normal_count,
                anomaly_count
            ]
        })

        fig, ax = plt.subplots(figsize=(7, 4))

        sns.barplot(
            data=chart_df,
            x="Condition",
            y="Count",
            ax=ax
        )

        ax.set_title(
            f"Test Anomaly Distribution - {selected_model}"
        )

        st.pyplot(fig)

        plt.close(fig)

        st.divider()

        # Actual evaluation if target column is present
        if TARGET_COLUMN in original_df.columns:

            st.subheader("Actual Test Performance")

            try:

                y_true = convert_labels(
                    original_df[TARGET_COLUMN]
                )

                metric_rows = []

                for model_name, result in prediction_results.items():

                    y_pred = result["predictions"]

                    scores = result["scores"]

                    metrics = calculate_metrics(
                        y_true,
                        y_pred,
                        scores
                    )

                    metric_rows.append({
                        "Model": model_name,
                        **metrics
                    })

                metrics_df = pd.DataFrame(
                    metric_rows
                )

                st.dataframe(
                    metrics_df.style.format({
                        "Accuracy": "{:.4f}",
                        "Precision": "{:.4f}",
                        "Recall": "{:.4f}",
                        "F1 Score": "{:.4f}",
                        "ROC AUC": "{:.4f}"
                    }),
                    use_container_width=True
                )

                st.subheader(
                    f"Classification Report - {selected_model}"
                )

                selected_prediction = prediction_results[
                    selected_model
                ]["predictions"]

                st.text(
                    classification_report(
                        y_true,
                        selected_prediction,
                        labels=[0, 1],
                        target_names=[
                            "Normal",
                            "Anomaly"
                        ],
                        zero_division=0
                    )
                )

                st.subheader("Confusion Matrix")

                cm = confusion_matrix(
                    y_true,
                    selected_prediction,
                    labels=[0, 1]
                )

                fig, ax = plt.subplots(figsize=(6, 4))

                sns.heatmap(
                    cm,
                    annot=True,
                    fmt="d",
                    cmap="Blues",
                    xticklabels=[
                        "Normal",
                        "Anomaly"
                    ],
                    yticklabels=[
                        "Normal",
                        "Anomaly"
                    ],
                    ax=ax
                )

                ax.set_xlabel("Predicted")
                ax.set_ylabel("Actual")
                ax.set_title("Confusion Matrix")

                st.pyplot(fig)

                plt.close(fig)

            except Exception as error:

                st.warning(
                    f"Could not calculate test metrics: {error}"
                )

        else:

            st.info(
                "No Fault Label column was found. "
                "Predictions and anomaly counts are available, "
                "but actual accuracy cannot be calculated without "
                "ground-truth labels."
            )

        st.divider()

        csv_data = output_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="⬇️ Download Test Prediction Results",
            data=csv_data,
            file_name="industrial_anomaly_test_results.csv",
            mime="text/csv"
        )


# =========================================================
# 14. INDIVIDUAL EQUIPMENT PREDICTION
# =========================================================

elif page == "Individual Prediction":

    st.title("🔍 Individual Equipment Prediction")

    st.write(
        "Enter equipment sensor values to check its condition."
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        temperature = st.number_input(
            "Temperature (°C)",
            min_value=0.0,
            value=70.0,
            step=1.0
        )

    with col2:

        pressure = st.number_input(
            "Pressure (bar)",
            min_value=0.0,
            value=30.0,
            step=1.0
        )

    with col3:

        vibration = st.number_input(
            "Vibration (mm/s)",
            min_value=0.0,
            value=2.5,
            step=0.1
        )

    if st.button(
        "Predict Equipment Condition",
        type="primary"
    ):

        input_df = pd.DataFrame({

            "Temperature (°C)": [temperature],

            "Pressure (bar)": [pressure],

            "Vibration (mm/s)": [vibration]

        })

        try:

            results = predict_all_models(
                input_df
            )

            st.subheader("Prediction Results")

            for model_name, result in results.items():

                prediction = result["predictions"][0]

                score = result["scores"][0]

                st.markdown(
                    f"### {model_name}"
                )

                if prediction == 1:

                    st.error(
                        "🚨 Anomaly Detected"
                    )

                else:

                    st.success(
                        "✅ Normal Equipment"
                    )

                st.write(
                    f"Anomaly Score: {score:.4f}"
                )

                st.divider()

        except Exception as error:

            st.error(
                f"Prediction failed: {error}"
            )


# =========================================================
# 15. ABOUT PROJECT
# =========================================================

elif page == "About Project":

    st.title("ℹ️ About the Project")

    st.markdown("""
    ## Industrial Equipment Anomaly Monitoring

    ### Project Objective

    The objective is to identify unusual equipment behaviour
    by analyzing industrial sensor readings using Machine Learning.

    ### Sensor Parameters

    - Temperature (°C)
    - Pressure (bar)
    - Vibration (mm/s)

    ### Machine Learning Algorithms

    1. Isolation Forest
    2. One-Class SVM
    3. Local Outlier Factor

    ### Project Modules

    1. Dataset Collection
    2. Data Cleaning
    3. Exploratory Data Analysis
    4. Feature Engineering
    5. Model Training
    6. Anomaly Detection
    7. Model Evaluation
    8. Test Dataset Prediction
    9. Streamlit Dashboard

    ### Technologies Used

    - Python
    - Pandas
    - NumPy
    - Scikit-learn
    - Matplotlib
    - Seaborn
    - Streamlit
    - Joblib
    """)


# =========================================================
# 16. FOOTER
# =========================================================

st.divider()

st.caption(
    "Industrial Equipment Anomaly Monitoring System | "
    "Machine Learning Project"
)
