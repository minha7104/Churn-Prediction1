import streamlit as st
import pandas as pd
import joblib

# 1. LOAD ASSETS
model = joblib.load('final_churn_model.pkl')
scaler = joblib.load('scaler.pkl')
ohe_gen = joblib.load('ohe_general.pkl')
ohe_pay = joblib.load('ohe_payment.pkl')

st.title("📞 Customer Churn Predictor")

# 2. USER INPUTS
col1, col2 = st.columns(2)
with col1:
    gender = st.selectbox("Gender", ["Male", "Female"])
    senior = st.selectbox("Senior Citizen", [0, 1])
    partner = st.selectbox("Partner", ["Yes", "No"])
    dependents = st.selectbox("Dependents", ["Yes", "No"])
    tenure = st.slider("Tenure", 0, 72, 12)
    phone = st.selectbox("Phone Service", ["Yes", "No"])
    multiple = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
    internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])

with col2:
    backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
    protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
    support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
    tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
    movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
    payment = st.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
    m_charges = st.number_input("Monthly Charges", 0.0, 150.0, 70.0)
    t_charges = st.number_input("Total Charges", 0.0, 9000.0, 500.0)

# 3. PREPROCESSING
if st.button("Predict"):
    # Create Raw DataFrame
    data = {
        'gender': gender, 'SeniorCitizen': senior, 'Partner': partner, 'Dependents': dependents,
        'tenure': tenure, 'PhoneService': phone, 'MultipleLines': multiple, 'InternetService': internet,
        'OnlineSecurity': security, 'OnlineBackup': backup, 'DeviceProtection': protection,
        'TechSupport': support, 'StreamingTV': tv, 'StreamingMovies': movies, 'Contract': contract,
        'PaperlessBilling': paperless, 'PaymentMethod': payment, 'MonthlyCharges': m_charges, 'TotalCharges': t_charges
    }
    df_input = pd.DataFrame([data])

    # A. Binary Mapping (Same as Notebook Cell 21)
    df_input['gender'] = df_input['gender'].replace({'Male': 0, 'Female': 1})
    for c in ['Partner', 'Dependents', 'PhoneService', 'PaperlessBilling']:
        df_input[c] = df_input[c].replace({'Yes': 1, 'No': 0})

    # B. General Encoding (Matches ohe_general.pkl)
    ohe_cols = ['MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup', 
                'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies', 'Contract']
    gen_enc = ohe_gen.transform(df_input[ohe_cols])
    gen_df = pd.DataFrame(gen_enc, columns=ohe_gen.get_feature_names_out(ohe_cols), index=df_input.index)

    # C. Payment Encoding (Matches ohe_payment.pkl)
    pay_enc = ohe_pay.transform(df_input[['PaymentMethod']])
    pay_df = pd.DataFrame(pay_enc, columns=ohe_pay.get_feature_names_out(['PaymentMethod']), index=df_input.index)

    # D. Cleanup: Drop originals and concat encoded columns
    df_final = df_input.drop(columns=ohe_cols + ['PaymentMethod'])
    df_final = pd.concat([df_final, gen_df, pay_df], axis=1)

    # E. Scaling (Matches scaler.pkl)
    df_final[['tenure', 'MonthlyCharges', 'TotalCharges']] = scaler.transform(df_final[['tenure', 'MonthlyCharges', 'TotalCharges']])

    # F. SAFETY: Ensure Column Order matches exactly what the model saw during training
    df_final = df_final[model.feature_names_in_]

    # 4. PREDICT
    prob = model.predict_proba(df_final)[0][1]
    
    st.divider()
    if prob > 0.4:
        st.error(f"Prediction: CHURN (Probability: {prob:.1%})")
    else:
        st.success(f"Prediction: STAY (Probability: {prob:.1%})")