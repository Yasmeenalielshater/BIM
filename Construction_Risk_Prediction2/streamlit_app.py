
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
from pathlib import Path

st.set_page_config(
    page_title="Construction Risk Prediction",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(r"C:\Users\yasme\Desktop\Construction_Risk_Prediction2")
MODEL_PATH = BASE_DIR / "Models" / "random_forest_risk_model.pkl"
DATA_PATH = BASE_DIR / "Dataset" / "bim_ai_civil_engineering_dataset.csv"

selected_features = [
    "Project_Type",
    "Location",
    "Vibration_Level",
    "Crack_Width",
    "Load_Bearing_Capacity",
    "Temperature",
    "Humidity",
    "Weather_Condition",
    "Air_Quality_Index",
    "Energy_Consumption",
    "Material_Usage",
    "Labor_Hours",
    "Equipment_Utilization",
    "Accident_Count",
    "Safety_Risk_Score",
    "Image_Analysis_Score",
    "Anomaly_Detected",
    "Completion_Percentage"
]

numerical_features = [
    "Vibration_Level",
    "Crack_Width",
    "Load_Bearing_Capacity",
    "Temperature",
    "Humidity",
    "Air_Quality_Index",
    "Energy_Consumption",
    "Material_Usage",
    "Labor_Hours",
    "Equipment_Utilization",
    "Accident_Count",
    "Safety_Risk_Score",
    "Image_Analysis_Score",
    "Anomaly_Detected",
    "Completion_Percentage"
]

categorical_features = [
    "Project_Type",
    "Location",
    "Weather_Condition"
]

st.markdown("""
<style>
html, body, [data-testid="stAppViewContainer"] {
    background: #0e1117 !important;
}

.main .block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 100%;
}

.stApp {
    background: #0e1117;
}

section[data-testid="stSidebar"] {
    background: #0b1220;
    border-right: 1px solid #1f2937;
}

section[data-testid="stSidebar"] * {
    color: #d1d5db !important;
}

section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    color: #38bdf8 !important;
}

h1, h2, h3 {
    color: #ffffff !important;
}

p, label, span {
    color: #d1d5db;
}

[data-testid="stMetric"] {
    background: #111827;
    padding: 18px;
    border-radius: 14px;
    border: 1px solid #1f2937;
}

[data-testid="stMetricValue"] {
    color: #38bdf8 !important;
    font-weight: 700;
}

[data-testid="stMetricLabel"] {
    color: #d1d5db !important;
}

.stButton > button {
    background: #1f2937;
    color: #ffffff;
    border: 1px solid #374151;
    border-radius: 10px;
    font-weight: 600;
}

.stButton > button:hover {
    background: #2563eb;
    color: white;
}

div[data-baseweb="select"] > div {
    background-color: #111827 !important;
    border: 1px solid #374151 !important;
    border-radius: 10px !important;
}

input {
    background-color: #111827 !important;
    color: #ffffff !important;
}

[data-testid="stDataFrame"] {
    background: #111827;
    border-radius: 10px;
}

[data-testid="stPlotlyChart"] {
    background: #111827;
    padding: 12px;
    border-radius: 12px;
    border: 1px solid #1f2937;
}

.stForm {
    background: #111827;
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #263449;
}

</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


if not MODEL_PATH.exists():
    st.error(f"Model file not found: {MODEL_PATH}")
    st.stop()

if not DATA_PATH.exists():
    st.error(f"Dataset file not found: {DATA_PATH}")
    st.stop()

model = load_model()
df = load_data()

st.sidebar.title("Construction Risk")
st.sidebar.caption("Machine Learning Prediction System")
st.sidebar.markdown("---")

pages = [
    "Home",
    "Data Overview",
    "Risk Dashboard",
    "EDA",
    "Prediction",
    "Model Performance",
    "Batch Prediction"
]

page = st.sidebar.radio("Navigation", pages)
st.sidebar.markdown("---")
st.sidebar.caption("Construction Risk Prediction Project")


if page == "Home":

    st.markdown("""
    <div style="
        background:#111827;
        padding:25px;
        border-radius:14px;
        border:1px solid #263449;
    ">
        <h1 style="color:#38bdf8;">
            Construction Risk Prediction System
        </h1>
        <p>
            Machine Learning Based Construction Project Risk Assessment
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    st.subheader("Project Overview")

    st.write(
        "This system uses Machine Learning to predict construction "
        "project risk levels based on structural, environmental, "
        "operational, and safety indicators."
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Projects", f"{len(df):,}")
    col2.metric("Input Features", len(selected_features))
    col3.metric("Risk Categories", df["Risk_Level"].nunique())
    col4.metric("Best Model", "Random Forest")

    st.markdown("---")

    st.subheader("Risk Categories")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("### Low Risk")
        st.write("Projects with relatively low risk indicators.")

    with c2:
        st.markdown("### Medium Risk")
        st.write("Projects requiring continuous monitoring.")

    with c3:
        st.markdown("### High Risk")
        st.write("Projects with elevated risk indicators.")

    st.markdown("---")

    st.subheader("System Workflow")

    st.write(
        "Data Collection → Data Analysis → Model Training → "
        "Risk Prediction → Risk Assessment"
    )

    st.info(
        "This application is an academic benchmark project. "
        "Its predictions should not replace professional construction "
        "safety inspections or engineering decisions."
    )


elif page == "Data Overview":

    st.title("Data Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Rows", f"{df.shape[0]:,}")
    col2.metric("Columns", df.shape[1])
    col3.metric("Missing Values", int(df.isnull().sum().sum()))

    st.markdown("---")

    st.subheader("Dataset Preview")
    st.dataframe(df.head(20), use_container_width=True)

    st.subheader("Dataset Information")

    info_df = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str).values,
        "Missing Values": df.isnull().sum().values,
        "Unique Values": df.nunique().values
    })

    st.dataframe(info_df, use_container_width=True)

    st.subheader("Statistical Summary")
    st.dataframe(df.describe().T, use_container_width=True)


elif page == "Risk Dashboard":

    st.title("Construction Risk Dashboard")

    st.sidebar.subheader("Dashboard Filters")

    project_filter = st.sidebar.multiselect(
        "Project Type",
        sorted(df["Project_Type"].dropna().unique()),
        default=sorted(df["Project_Type"].dropna().unique())
    )

    location_filter = st.sidebar.multiselect(
        "Location",
        sorted(df["Location"].dropna().unique()),
        default=sorted(df["Location"].dropna().unique())
    )

    risk_filter = st.sidebar.multiselect(
        "Risk Level",
        ["Low", "Medium", "High"],
        default=["Low", "Medium", "High"]
    )

    filtered_df = df[
        (df["Project_Type"].isin(project_filter)) &
        (df["Location"].isin(location_filter)) &
        (df["Risk_Level"].isin(risk_filter))
    ]

    if filtered_df.empty:
        st.warning("No projects match the selected filters.")
        st.stop()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Projects", len(filtered_df))
    c2.metric(
        "High Risk Projects",
        int((filtered_df["Risk_Level"] == "High").sum())
    )
    c3.metric(
        "Average Safety Score",
        round(filtered_df["Safety_Risk_Score"].mean(), 2)
    )
    c4.metric(
        "Average Completion",
        f"{filtered_df['Completion_Percentage'].mean():.1f}%"
    )

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        risk_counts = filtered_df["Risk_Level"].value_counts().reindex(
            ["Low", "Medium", "High"], fill_value=0
        ).reset_index()

        risk_counts.columns = ["Risk Level", "Projects"]

        fig = px.pie(
            risk_counts,
            names="Risk Level",
            values="Projects",
            title="Risk Level Distribution",
            color="Risk Level",
            color_discrete_map={
                "Low": "#10b981",
                "Medium": "#f59e0b",
                "High": "#ef4444"
            }
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.histogram(
            filtered_df,
            x="Safety_Risk_Score",
            color="Risk_Level",
            title="Safety Risk Score Distribution",
            color_discrete_map={
                "Low": "#10b981",
                "Medium": "#f59e0b",
                "High": "#ef4444"
            }
        )

        st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        fig = px.box(
            filtered_df,
            x="Risk_Level",
            y="Cost_Overrun",
            color="Risk_Level",
            title="Cost Overrun by Risk Level"
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.bar(
            filtered_df.groupby("Project_Type")["Safety_Risk_Score"]
            .mean()
            .reset_index(),
            x="Project_Type",
            y="Safety_Risk_Score",
            title="Average Safety Score by Project Type"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Filtered Projects")
    st.dataframe(filtered_df, use_container_width=True)


elif page == "EDA":

    st.title("Exploratory Data Analysis")

    st.subheader("Target Distribution")

    fig = px.histogram(
        df,
        x="Risk_Level",
        color="Risk_Level",
        category_orders={
            "Risk_Level": ["Low", "Medium", "High"]
        },
        title="Risk Level Distribution",
        color_discrete_map={
            "Low": "#10b981",
            "Medium": "#f59e0b",
            "High": "#ef4444"
        }
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        fig = px.box(
            df,
            x="Risk_Level",
            y="Safety_Risk_Score",
            color="Risk_Level",
            title="Safety Risk Score by Risk Level"
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.box(
            df,
            x="Risk_Level",
            y="Schedule_Deviation",
            color="Risk_Level",
            title="Schedule Deviation by Risk Level"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    st.subheader("Correlation Matrix")

    numeric_df = df.select_dtypes(include=np.number)

    corr = numeric_df.corr()

    fig = px.imshow(
        corr,
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale="RdBu_r",
        title="Correlation Between Numerical Features"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Risk Level Statistics")

    risk_stats = df.groupby("Risk_Level")[
        ["Safety_Risk_Score", "Cost_Overrun", "Schedule_Deviation"]
    ].mean().reset_index()

    st.dataframe(risk_stats, use_container_width=True)


elif page == "Prediction":

    st.title("Construction Project Risk Prediction")

    st.write(
        "Enter the project information below to predict its risk level."
    )

    st.info(
        "Use the current project measurements and indicators. "
        "The model requires all 18 input features."
    )

    with st.form("prediction_form"):

        st.subheader("Project Information")

        col1, col2, col3 = st.columns(3)

        with col1:
            project_type = st.selectbox(
                "Project Type",
                sorted(df["Project_Type"].dropna().unique())
            )

        with col2:
            location = st.selectbox(
                "Location",
                sorted(df["Location"].dropna().unique())
            )

        with col3:
            weather = st.selectbox(
                "Weather Condition",
                sorted(df["Weather_Condition"].dropna().unique())
            )

        st.markdown("---")
        st.subheader("Structural Indicators")

        col1, col2, col3 = st.columns(3)

        with col1:
            vibration = st.number_input(
                "Vibration Level",
                min_value=float(df["Vibration_Level"].min()),
                max_value=float(df["Vibration_Level"].max()),
                value=float(df["Vibration_Level"].median()),
                step=0.01
            )

        with col2:
            crack = st.number_input(
                "Crack Width",
                min_value=float(df["Crack_Width"].min()),
                max_value=float(df["Crack_Width"].max()),
                value=float(df["Crack_Width"].median()),
                step=0.01
            )

        with col3:
            load_capacity = st.number_input(
                "Load Bearing Capacity",
                min_value=float(df["Load_Bearing_Capacity"].min()),
                max_value=float(df["Load_Bearing_Capacity"].max()),
                value=float(df["Load_Bearing_Capacity"].median()),
                step=1.0
            )

        st.markdown("---")
        st.subheader("Environmental Indicators")

        col1, col2, col3 = st.columns(3)

        with col1:
            temperature = st.number_input(
                "Temperature",
                min_value=float(df["Temperature"].min()),
                max_value=float(df["Temperature"].max()),
                value=float(df["Temperature"].median()),
                step=0.5
            )

        with col2:
            humidity = st.number_input(
                "Humidity",
                min_value=float(df["Humidity"].min()),
                max_value=float(df["Humidity"].max()),
                value=float(df["Humidity"].median()),
                step=0.5
            )

        with col3:
            air_quality = st.number_input(
                "Air Quality Index",
                min_value=float(df["Air_Quality_Index"].min()),
                max_value=float(df["Air_Quality_Index"].max()),
                value=float(df["Air_Quality_Index"].median()),
                step=1.0
            )

        st.markdown("---")
        st.subheader("Operational Indicators")

        col1, col2, col3 = st.columns(3)

        with col1:
            energy = st.number_input(
                "Energy Consumption",
                min_value=float(df["Energy_Consumption"].min()),
                max_value=float(df["Energy_Consumption"].max()),
                value=float(df["Energy_Consumption"].median()),
                step=100.0
            )

        with col2:
            material = st.number_input(
                "Material Usage",
                min_value=float(df["Material_Usage"].min()),
                max_value=float(df["Material_Usage"].max()),
                value=float(df["Material_Usage"].median()),
                step=10.0
            )

        with col3:
            labor = st.number_input(
                "Labor Hours",
                min_value=float(df["Labor_Hours"].min()),
                max_value=float(df["Labor_Hours"].max()),
                value=float(df["Labor_Hours"].median()),
                step=10.0
            )

        col1, col2, col3 = st.columns(3)

        with col1:
            equipment = st.number_input(
                "Equipment Utilization",
                min_value=float(df["Equipment_Utilization"].min()),
                max_value=float(df["Equipment_Utilization"].max()),
                value=float(df["Equipment_Utilization"].median()),
                step=0.5
            )

        with col2:
            accidents = st.number_input(
                "Accident Count",
                min_value=int(df["Accident_Count"].min()),
                max_value=int(df["Accident_Count"].max()),
                value=int(df["Accident_Count"].median()),
                step=1
            )

        with col3:
            completion = st.number_input(
                "Completion Percentage",
                min_value=float(df["Completion_Percentage"].min()),
                max_value=float(df["Completion_Percentage"].max()),
                value=float(df["Completion_Percentage"].median()),
                step=1.0
            )

        st.markdown("---")
        st.subheader("Safety and Inspection Indicators")

        col1, col2, col3 = st.columns(3)

        with col1:
            safety_score = st.number_input(
                "Safety Risk Score",
                min_value=float(df["Safety_Risk_Score"].min()),
                max_value=float(df["Safety_Risk_Score"].max()),
                value=float(df["Safety_Risk_Score"].median()),
                step=0.1
            )

        with col2:
            image_score = st.number_input(
                "Image Analysis Score",
                min_value=float(df["Image_Analysis_Score"].min()),
                max_value=float(df["Image_Analysis_Score"].max()),
                value=float(df["Image_Analysis_Score"].median()),
                step=0.5
            )

        with col3:
            anomaly = st.selectbox(
                "Anomaly Detected",
                options=[0, 1],
                format_func=lambda x: "Yes" if x == 1 else "No"
            )

        st.markdown("---")

        submitted = st.form_submit_button(
            "Predict Risk Level",
            use_container_width=True
        )

    if submitted:

        input_data = {
            "Project_Type": project_type,
            "Location": location,
            "Vibration_Level": vibration,
            "Crack_Width": crack,
            "Load_Bearing_Capacity": load_capacity,
            "Temperature": temperature,
            "Humidity": humidity,
            "Weather_Condition": weather,
            "Air_Quality_Index": air_quality,
            "Energy_Consumption": energy,
            "Material_Usage": material,
            "Labor_Hours": labor,
            "Equipment_Utilization": equipment,
            "Accident_Count": accidents,
            "Safety_Risk_Score": safety_score,
            "Image_Analysis_Score": image_score,
            "Anomaly_Detected": anomaly,
            "Completion_Percentage": completion
        }

        input_df = pd.DataFrame(
            [input_data],
            columns=selected_features
        )

        prediction = model.predict(input_df)[0]

        st.markdown("---")
        st.subheader("Prediction Result")

        if prediction == "High":
            st.error("Predicted Risk Level: HIGH")

        elif prediction == "Medium":
            st.warning("Predicted Risk Level: MEDIUM")

        else:
            st.success("Predicted Risk Level: LOW")

        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(input_df)[0]

            probability_df = pd.DataFrame({
                "Risk Level": model.classes_,
                "Probability": probabilities
            })

            probability_df["Probability (%)"] = (
                probability_df["Probability"] * 100
            )

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Predicted Risk Level",
                    prediction
                )

            with col2:
                st.metric(
                    "Prediction Confidence",
                    f"{probabilities.max() * 100:.2f}%"
                )

            fig = px.bar(
                probability_df,
                x="Risk Level",
                y="Probability (%)",
                color="Risk Level",
                title="Prediction Probability by Risk Level",
                text_auto=".2f",
                color_discrete_map={
                    "Low": "#10b981",
                    "Medium": "#f59e0b",
                    "High": "#ef4444"
                }
            )

            st.plotly_chart(fig, use_container_width=True)

        with st.expander("View Submitted Project Data"):
            st.dataframe(input_df, use_container_width=True)

        st.caption(
            "Prediction is based on the trained benchmark dataset "
            "and should not be used as a substitute for engineering "
            "inspection or professional safety assessment."
        )


elif page == "Model Performance":

    st.title("Model Performance")

    st.write(
        "Performance comparison of the classification models "
        "using the held-out test set."
    )

    performance_df = pd.DataFrame({
        "Model": [
            "Random Forest",
            "Logistic Regression",
            "Decision Tree",
            "SVM"
        ],
        "Accuracy": [
            0.955,
            0.950,
            0.935,
            0.900
        ],
        "Balanced Accuracy": [
            0.9623,
            0.9574,
            0.9400,
            0.9148
        ],
        "Macro F1": [
            0.9524,
            0.9419,
            0.9293,
            0.8839
        ]
    })

    st.subheader("Model Comparison")

    st.dataframe(
        performance_df.style.format({
            "Accuracy": "{:.2%}",
            "Balanced Accuracy": "{:.2%}",
            "Macro F1": "{:.2%}"
        }),
        use_container_width=True
    )

    fig = px.bar(
        performance_df,
        x="Model",
        y="Macro F1",
        color="Model",
        title="Model Comparison Based on Macro F1",
        text_auto=".2%"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    st.subheader("Random Forest Cross-Validation")

    col1, col2, col3 = st.columns(3)

    col1.metric("CV Accuracy", "94.30%")
    col2.metric("CV Balanced Accuracy", "93.76%")
    col3.metric("CV Macro F1", "93.39%")

    st.markdown("---")

    st.subheader("Feature Importance")

    importance_df = pd.DataFrame({
        "Feature": [
            "Safety_Risk_Score",
            "Anomaly_Detected",
            "Temperature",
            "Image_Analysis_Score",
            "Material_Usage",
            "Crack_Width",
            "Equipment_Utilization",
            "Labor_Hours",
            "Humidity",
            "Load_Bearing_Capacity",
            "Air_Quality_Index",
            "Vibration_Level",
            "Energy_Consumption",
            "Completion_Percentage",
            "Accident_Count"
        ],
        "Importance": [
            0.520891,
            0.042838,
            0.032965,
            0.032165,
            0.032111,
            0.031328,
            0.030972,
            0.030212,
            0.030167,
            0.030106,
            0.029960,
            0.028699,
            0.027410,
            0.027216,
            0.017473
        ]
    })

    importance_df = importance_df.sort_values(
        "Importance",
        ascending=True
    )

    fig = px.bar(
        importance_df,
        x="Importance",
        y="Feature",
        orientation="h",
        title="Random Forest Feature Importance"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.warning(
        "Safety_Risk_Score has a very strong relationship with Risk_Level. "
        "Its calculation method in the original dataset is not fully "
        "documented, so the high model performance should be interpreted "
        "with caution. Results without this feature were substantially lower."
    )
elif page == "Batch Prediction":

    st.title("Batch Risk Prediction")

    st.write(
        "Upload a CSV file containing new construction project data "
        "to predict the risk level for each project."
    )

    st.info(
        "The uploaded file must contain all 18 required input features. "
        "The Risk_Level column is not required."
    )

    template_data = df[selected_features].head(5).to_csv(
        index=False
    ).encode("utf-8-sig")

    st.download_button(
        label="Download Sample CSV Template",
        data=template_data,
        file_name="risk_prediction_template.csv",
        mime="text/csv"
    )

    uploaded_file = st.file_uploader(
        "Upload Your Dataset",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:
            uploaded_df = pd.read_csv(uploaded_file)

            if uploaded_df.empty:
                st.error("The uploaded file is empty.")

            else:
                st.subheader("Uploaded Data")

                st.metric(
                    "Number of Projects",
                    f"{len(uploaded_df):,}"
                )

                st.dataframe(
                    uploaded_df,
                    use_container_width=True
                )

                missing_columns = [
                    col for col in selected_features
                    if col not in uploaded_df.columns
                ]

                if missing_columns:

                    st.error(
                        "Missing required columns: "
                        + ", ".join(missing_columns)
                    )

                else:

                    prediction_data = uploaded_df[
                        selected_features
                    ].copy()

                    for col in numerical_features:

                        prediction_data[col] = pd.to_numeric(
                            prediction_data[col],
                            errors="coerce"
                        )

                    for col in categorical_features:

                        prediction_data[col] = (
                            prediction_data[col]
                            .astype("string")
                            .str.strip()
                            .replace("", pd.NA)
                        )

                    invalid_counts = prediction_data.isnull().sum()

                    invalid_counts = invalid_counts[
                        invalid_counts > 0
                    ]

                    if not invalid_counts.empty:

                        st.error(
                            "Missing or invalid values were found "
                            "in the required input columns."
                        )

                        st.dataframe(
                            invalid_counts.rename("Invalid Values")
                        )

                    else:

                        st.success(
                            "File validation completed successfully."
                        )

                        if st.button(
                            "Predict Risk Levels",
                            type="primary",
                            use_container_width=True
                        ):

                            predictions = model.predict(
                                prediction_data
                            )

                            results_df = uploaded_df.copy()

                            results_df["Predicted_Risk_Level"] = predictions

                            if hasattr(model, "predict_proba"):

                                probabilities = model.predict_proba(
                                    prediction_data
                                )

                                for i, class_name in enumerate(
                                    model.classes_
                                ):

                                    results_df[
                                        f"Probability_{class_name}"
                                    ] = probabilities[:, i]

                            st.markdown("---")

                            st.subheader("Prediction Results")

                            st.dataframe(
                                results_df,
                                use_container_width=True
                            )

                            risk_counts = (
                                pd.Series(predictions)
                                .value_counts()
                                .reindex(
                                    ["Low", "Medium", "High"],
                                    fill_value=0
                                )
                            )

                            col1, col2, col3 = st.columns(3)

                            col1.metric(
                                "Low Risk",
                                int(risk_counts["Low"])
                            )

                            col2.metric(
                                "Medium Risk",
                                int(risk_counts["Medium"])
                            )

                            col3.metric(
                                "High Risk",
                                int(risk_counts["High"])
                            )

                            st.subheader(
                                "Predicted Risk Distribution"
                            )

                            fig = px.pie(
                                names=risk_counts.index,
                                values=risk_counts.values,
                                hole=0.45,
                                title="Risk Levels Across Uploaded Projects",
                                color=risk_counts.index,
                                color_discrete_map={
                                    "Low": "#10b981",
                                    "Medium": "#f59e0b",
                                    "High": "#ef4444"
                                }
                            )

                            st.plotly_chart(
                                fig,
                                use_container_width=True
                            )

                            csv_data = results_df.to_csv(
                                index=False
                            ).encode("utf-8-sig")

                            st.download_button(
                                label="Download Prediction Results",
                                data=csv_data,
                                file_name="construction_risk_predictions.csv",
                                mime="text/csv"
                            )

        except Exception as e:

            st.error(f"An error occurred: {e}")