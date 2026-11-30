
import streamlit as st
import pandas as pd
import joblib

# Load trained model
@st.cache_resource
def load_model():
    return joblib.load("employee_attrition_pipeline.pkl")

model = load_model()

# Page configuration
st.set_page_config(
    page_title="Employee Attrition Prediction",
    page_icon="👥",
    layout="wide"
)

# Application heading
st.title("👥 Employee Attrition Prediction System")

st.write("""
Welcome to the Employee Attrition Prediction System.

This application uses Machine Learning to predict
whether an employee is likely to leave the organization.
""")

st.success("Machine Learning model loaded successfully!")

st.info("Our next step is to create an employee details form.")

# Load dataset to get input options
data = pd.read_csv("capstone_employee_attrition_dataset.csv")

numeric_cols = [
    'age', 'education', 'job_level',
    'distance_from_home_km', 'num_companies_worked',
    'years_at_company', 'years_in_current_role',
    'years_since_last_promotion', 'years_with_current_manager',
    'monthly_income_usd', 'stock_option_level',
    'num_projects_last_year', 'training_times_last_year',
    'environment_satisfaction', 'job_satisfaction',
    'work_life_balance', 'job_involvement',
    'relationship_satisfaction', 'performance_rating'
]

categorical_cols = [
    'gender', 'marital_status', 'education_field',
    'department', 'job_role', 'business_travel', 'overtime'
]

st.header("Enter Employee Details")

employee_data = {}

with st.form("employee_form"):

    st.subheader("Numerical Details")

    col1, col2 = st.columns(2)

    for i, col in enumerate(numeric_cols):
        default_value = float(data[col].median())
        min_value = float(data[col].min())
        max_value = float(data[col].max())

        with (col1 if i % 2 == 0 else col2):
            employee_data[col] = st.number_input(
                col.replace("_", " ").title(),
                min_value=min_value,
                max_value=max_value,
                value=default_value,
                step=1.0
            )

    st.subheader("Categorical Details")

    col1, col2 = st.columns(2)

    for i, col in enumerate(categorical_cols):
        options = sorted(data[col].dropna().unique().tolist())

        with (col1 if i % 2 == 0 else col2):
            employee_data[col] = st.selectbox(
                col.replace("_", " ").title(),
                options
            )

    submitted = st.form_submit_button("Predict Attrition")

    if submitted:
        input_df = pd.DataFrame([employee_data])

        prediction = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0][1]

        st.subheader("Prediction Result")

        if prediction == 1:
            st.warning("Employee is predicted to leave the organization.")
        else:
            st.success("Employee is predicted to stay in the organization.")

        st.metric("Predicted Attrition Probability", f"{probability:.2%}")
