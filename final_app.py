import streamlit as st
import pandas as pd
import joblib
from datetime import datetime

# --- Page Configuration ---
st.set_page_config(
    page_title="Fraud Detection App",
    page_icon="警戒",
    layout="centered"
)

# --- Function to load model and scaler ---
@st.cache_resource
def load_artifacts():
    try:
        model = joblib.load('fraud_model.joblib')
        scaler = joblib.load('scaler.joblib')
        return model, scaler
    except FileNotFoundError:
        st.error("Model or Scaler file not found. Make sure 'fraud_model.joblib' and 'scaler.joblib' are in the same directory.")
        return None, None

# Load the model and scaler
model, scaler = load_artifacts()

# --- Main App Interface ---
st.title("Credit Card Fraud Detection 💳")
st.write(
    "This app uses a trained RandomForest model to predict if a credit card transaction is fraudulent or legitimate. "
    "Please enter the transaction details below."
)

if model is not None and scaler is not None:
    st.header("Enter Transaction Details")

    CATEGORIES = [
        'misc_net', 'grocery_pos', 'entertainment', 'gas_transport', 'misc_pos',
        'grocery_net', 'home', 'kids_pets', 'shopping_pos', 'food_dining',
        'personal_care', 'health_fitness', 'travel', 'shopping_net'
    ]
    
    MODEL_COLUMNS = [
        'amt', 'city_pop', 'trans_hour', 'age', 'cat_entertainment', 
        'cat_food_dining', 'cat_gas_transport', 'cat_grocery_net', 
        'cat_grocery_pos', 'cat_health_fitness', 'cat_home', 'cat_kids_pets', 
        'cat_misc_net', 'cat_misc_pos', 'cat_personal_care', 
        'cat_shopping_net', 'cat_shopping_pos', 'cat_travel'
    ]

    col1, col2 = st.columns(2)

    with col1:
        amt = st.number_input("Transaction Amount ($)", min_value=0.0, step=1.0, format="%.2f")
        city_pop = st.number_input("Cardholder's City Population", min_value=0, step=1000)
        selected_category = st.selectbox("Transaction Category", options=CATEGORIES)

    with col2:
        trans_date = st.date_input("Transaction Date", datetime.now())
        
        # --- YEH PART UPDATE KIYA GAYA HAI ---
        # Humne ab date select karne ki range badha di hai (1940 se 2010 tak)
        dob = st.date_input(
            "Cardholder's Date of Birth",
            value=datetime(1990, 1, 1),
            min_value=datetime(1940, 1, 1),
            max_value=datetime(2010, 1, 1) 
        )
        # --- UPDATE ENDS ---
        
        trans_hour = st.slider("Transaction Hour (0-23)", min_value=0, max_value=23, value=datetime.now().hour)


    if st.button("Detect Fraud", type="primary"):
        
        age = trans_date.year - dob.year

        user_input = {
            'amt': amt,
            'city_pop': city_pop,
            'trans_hour': trans_hour,
            'age': age
        }
        
        input_df = pd.DataFrame([user_input])
        input_df[['amt', 'city_pop']] = scaler.transform(input_df[['amt', 'city_pop']])

        for category in CATEGORIES:
            column_name = f'cat_{category}'
            input_df[column_name] = (selected_category == category)
        
        final_df = input_df[MODEL_COLUMNS]
        prediction = model.predict(final_df)
        prediction_proba = model.predict_proba(final_df)

        st.subheader("Prediction Result")
        if prediction[0] == 1:
            st.error(f"🚨 FRAUDULENT TRANSACTION DETECTED!", icon="🚨")
            st.write(f"Confidence Score: **{prediction_proba[0][1]*100:.2f}%**")
        else:
            st.success(f"✅ Legitimate Transaction", icon="✅")
            st.write(f"Confidence Score: **{prediction_proba[0][0]*100:.2f}%**")
        
        st.write("---")
        st.write("Input Data Provided:")
        st.dataframe(final_df)

else:
    st.warning("Model artifacts are not loaded. Cannot proceed with prediction.")