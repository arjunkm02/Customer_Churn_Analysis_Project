import streamlit as st
import pandas as pd
import joblib

#Command to run: python -m streamlit run app.py

# Load model AND training statistics (replace with your actual values)
# You need to create this file using the training data statistics first!
model,training_stats= joblib.load('churn_predict_Batch_5')  # Should contain (model, stats)

# Page configuration
st.set_page_config(page_title="Churn Prediction", layout="wide")

# Title and description
st.title("🚀 Customer Churn Prediction")
st.markdown("""
Predict customer churn probability and understand why specific predictions are made.
""")

# Create two columns for layout
col1, col2 = st.columns([1, 1])

with col1:
    # Input Section
    st.header("📋 Customer Information")
    gender = st.selectbox("Gender", ['Male', 'Female'])
    geography = st.selectbox("Geography", ['Germany', 'Spain', 'France'])
    age = st.slider("Age", 18, 90, 35)
    tenure = st.slider("Tenure (Years with Bank)", 0, 10, 3)
    balance = st.number_input("Account Balance", value=1000.0, min_value=0.0)
    products = st.selectbox("Number of Products", [0, 1, 2, 3])
    credit_card = st.selectbox("Has Credit Card?", ['Yes', 'No'])
    active = st.selectbox("Is Active Member?", ['Yes', 'No'])
    salary = st.number_input("Estimated Salary", value=20000, min_value=0)

with col2:
    # Convert inputs to model format
    gender_enc = 1 if gender == 'Male' else 0
    credit_card_enc = 1 if credit_card == 'Yes' else 0
    active_enc = 1 if active == 'Yes' else 0

    # Create feature vector
    input_data = pd.DataFrame([[
        gender_enc, age, balance, tenure, products,
        credit_card_enc, active_enc, salary,
        1 if geography == 'Germany' else 0,
        1 if geography == 'Spain' else 0,
        1 if geography == 'France' else 0
    ]], columns=[
        'Gender', 'Age', 'Balance', 'Tenure', 'NumOfProducts',
        'HasCrCard', 'IsActiveMember', 'EstimatedSalary',
        'Geography_Germany', 'Geography_Spain', 'Geography_France'
    ])

    # Prediction and Explanation
    if st.button("🔮 Predict Churn Risk"):
        # Make prediction
        try:
            prediction = model.predict(input_data)[0]
            probability = model.predict_proba(input_data)[0][1]
            
            # Display prediction
            st.subheader("📊 Prediction Result")
            if prediction == 1:
                st.error(f"⚠️ High Churn Risk ({probability:.0%} probability)")
            else:
                st.success(f"✅ Low Churn Risk ({probability:.0%} probability)")

            # Local Feature Importance Calculation
            st.subheader("📈 Why This Prediction?")
            
            feature_effects = []
            original_data = input_data.copy()
            
            for feature in input_data.columns:
                # Save original value
                original_value = original_data[feature].values.copy()
                
                # Set feature to baseline value (from training data)
                if feature == 'Age':
                    input_data[feature] = training_stats['age_median'] 
                elif feature == 'Balance':
                    input_data[feature] = training_stats['balance_median'] 
                elif feature == 'EstimatedSalary':
                    input_data[feature] = training_stats['salary_median'] 
                else:  # For binary features
                    input_data[feature] = 0  # Most common baseline
                
                # Get perturbed probability
                perturbed_prob = model.predict_proba(input_data)[0][1]
                
                # Calculate impact
                impact = (probability - perturbed_prob) * 100
                feature_effects.append((feature, impact))
                
                # Restore original value
                input_data[feature] = original_value

            # Create and display impact DataFrame
            impact_df = pd.DataFrame(feature_effects, columns=['Feature', 'Impact (%)'])
            impact_df = impact_df.sort_values('Impact (%)', key=abs, ascending=False)
            
            # Format feature names for readability
            feature_name_map = {
                'Geography_Germany': 'From Germany',
                'Geography_Spain': 'From Spain',
                'Geography_France': 'From France',
                'NumOfProducts': 'Number of Products',
                'HasCrCard': 'Has Credit Card',
                'IsActiveMember': 'Active Member',
                'Gender': 'Gender (Male)',
                'Tenure': 'Years with Bank',
                'Balance': 'Account Balance',
                'EstimatedSalary': 'Estimated Salary'
            }
            impact_df['Feature'] = impact_df['Feature'].replace(feature_name_map)
            
            st.write("Top factors influencing this specific prediction:")
            st.dataframe(impact_df.head(5).style.format({'Impact (%)': '{:.1f}%'}))
            
            # Interpretation guide
            st.markdown("""
            **Understanding the impacts:**
            - 🔺 Positive % = Increases churn risk  
            - 🔻 Negative % = Decreases churn risk  
            - 📊 Size = Strength of influence
            """)
            
        except Exception as e:
            st.error("Error in prediction or explanation")
            st.write(str(e))

# Input Summary Section
st.markdown("---")
with st.expander("📁 Review Input Summary"):
    st.write("**Selected Input Values:**")
    st.json({
        "Gender": gender,
        "Geography": geography,
        "Age": age,
        "Tenure": f"{tenure} years",
        "Account Balance": f"${balance:,.2f}",
        "Number of Products": products,
        "Has Credit Card": credit_card,
        "Active Member": active,
        "Estimated Salary": f"${salary:,.2f}"
    })

# Footer
st.markdown("---")
st.markdown("""
*Note: Predictions based on historical patterns. Actual results may vary.*
""")
