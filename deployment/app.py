import os
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Visit with Us — Wellness Package Predictor",
    page_icon="🌿",
    layout="wide"
)

st.title("🌿 Visit with Us — Wellness Tourism Package Predictor")
st.markdown(
    "Enter customer details and sales pitch interaction data below to predict "
    "whether the customer is likely to purchase the **Wellness Tourism Package**."
)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "best_tourism_model.joblib")

@st.cache_resource
def load_model(path):
    return joblib.load(path)

if not os.path.exists(MODEL_PATH):
    st.error(f"Model file not found at `{MODEL_PATH}`. Please run the training pipeline first.")
    st.stop()

model = load_model(MODEL_PATH)

with st.form("prediction_form"):
    st.subheader("1. Customer Demographics")
    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.number_input("Age", min_value=18, max_value=80, value=36)
        gender = st.selectbox("Gender", ["Male", "Female"])
        marital_status = st.selectbox("Marital Status", ["Married", "Single", "Divorced"])
        city_tier = st.selectbox("City Tier", [1, 2, 3], index=0)

    with col2:
        occupation = st.selectbox("Occupation", ["Salaried", "Small Business", "Large Business", "Freelancer"])
        designation = st.selectbox("Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"])
        monthly_income = st.number_input("Monthly Income", min_value=1000, max_value=200000, value=22500, step=500)
        own_car = st.selectbox("Owns a Car?", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")

    with col3:
        passport = st.selectbox("Has Valid Passport?", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
        num_person_visiting = st.number_input("Number of Persons Visiting", min_value=1, max_value=10, value=3)
        num_children_visiting = st.number_input("Number of Children (<5 yrs)", min_value=0, max_value=5, value=1)
        num_trips = st.number_input("Average Annual Trips", min_value=1, max_value=25, value=3)

    st.subheader("2. Sales Pitch & Interaction Data")
    col4, col5, col6 = st.columns(3)

    with col4:
        typeof_contact = st.selectbox("Type of Contact", ["Self Enquiry", "Company Invited"])
        product_pitched = st.selectbox("Product Pitched", ["Basic", "Deluxe", "Standard", "Super Deluxe", "King"])

    with col5:
        preferred_property_star = st.selectbox("Preferred Hotel Star Rating", [3.0, 4.0, 5.0], index=0)
        pitch_satisfaction_score = st.slider("Pitch Satisfaction Score", min_value=1, max_value=5, value=3)

    with col6:
        num_followups = st.number_input("Number of Follow-ups", min_value=1, max_value=10, value=4)
        duration_of_pitch = st.number_input("Duration of Pitch (minutes)", min_value=5, max_value=130, value=15)

    submitted = st.form_submit_button("Predict Purchase Likelihood", use_container_width=True)

if submitted:
    input_df = pd.DataFrame([{
        "Age": float(age),
        "TypeofContact": typeof_contact,
        "CityTier": int(city_tier),
        "DurationOfPitch": float(duration_of_pitch),
        "Occupation": occupation,
        "Gender": gender,
        "NumberOfPersonVisiting": int(num_person_visiting),
        "NumberOfFollowups": float(num_followups),
        "ProductPitched": product_pitched,
        "PreferredPropertyStar": float(preferred_property_star),
        "MaritalStatus": marital_status,
        "NumberOfTrips": float(num_trips),
        "Passport": int(passport),
        "PitchSatisfactionScore": int(pitch_satisfaction_score),
        "OwnCar": int(own_car),
        "NumberOfChildrenVisiting": float(num_children_visiting),
        "Designation": designation,
        "MonthlyIncome": float(monthly_income)
    }])

    prediction = int(model.predict(input_df)[0])
    probability = float(model.predict_proba(input_df)[0][1])

    st.divider()
    st.subheader("Prediction Result")
    if prediction == 1:
        st.success(f"**Likely to Purchase** — Estimated Purchase Probability: **{probability:.1%}**")
        st.info("Recommendation: Prioritize this lead for targeted Wellness Tourism Package follow-up.")
    else:
        st.warning(f"**Unlikely to Purchase** — Estimated Purchase Probability: **{probability:.1%}**")
        st.info("Recommendation: Place in low-touch nurture campaign or tailor a different package offer.")

    with st.expander("View Input DataFrame Sent to Model"):
        st.dataframe(input_df)
