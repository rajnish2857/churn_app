import streamlit as st
import pandas as pd 
import numpy as np
import pickle
import tensorflow as tf
from sklearn.preprocessing import OneHotEncoder, LabelEncoder, StandardScaler
from tensorflow.keras.models import load_model

model=load_model('model.h5')
with open('scaler.pkl', 'rb') as f:
    scaler=pickle.load(f)
with open('label_encoder_gender.pkl', 'rb') as f:
    label_encoder_gender=pickle.load(f)
with open('ohe_geography.pkl', 'rb') as f:
    ohe_geography=pickle.load(f)


    # Streamlit App
st.title("Customer Churn Prediction")
credit_score = st.number_input("Credit Score", min_value=300, max_value=850, value=600)
geography = st.selectbox("Geography", ohe_geography.categories_[0])
gender=st.selectbox("Gender", label_encoder_gender.classes_)
balance = st.number_input("Balance")
age=st.number_input("Age", min_value=18)
tenure=st.slider("Tenure", 0,10)
number_of_product=st.slider("Number of Products", 1,4)
has_cr_card=st.selectbox("Has Credit Card", [0,1])
is_active_member=st.selectbox("IsActiveMember", [0,1])
estimatedsalary=st.number_input("Estimated Salary")
input_data=pd.DataFrame({
    "CreditScore":[credit_score],
    'Gender':[label_encoder_gender.transform([gender])[0]],
    'Age':[age],
    'Tenure':[tenure], 
    'Balance':[balance],
    'NumOfProducts':[number_of_product],
     'HasCrCard':[has_cr_card],
    'IsActiveMember':[is_active_member],
    'EstimatedSalary':[estimatedsalary]
})
geo_encoded=ohe_geography.transform([[geography]])
geo_encoded_df=pd.DataFrame(geo_encoded, columns=ohe_geography.get_feature_names_out(['Geography']))

input_data=pd.concat([input_data, geo_encoded_df], axis=1)

input_data_scaled=scaler.transform(input_data)

prediction=model.predict(input_data_scaled)
churn_probability=prediction[0][0]

if churn_probability>0.5:
    st.write(f"The customer is likely to churn with a probability of {churn_probability:.2f}")
else:
    st.write(f"The customer is unlikely to churn with a probability of {churn_probability:.2f}") 
    