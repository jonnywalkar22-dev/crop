import streamlit as st
import pickle
import pandas as pd

# Load the logistic regression model
with open('/content/logistic_regression_model.pkl', 'rb') as file:
    model = pickle.load(file)

# Load the label encoder
with open('/content/label_encoder.pkl', 'rb') as file:
    label_encoder = pickle.load(file)

st.title('Crop Recommendation App')
st.write('Enter the environmental parameters to get a crop recommendation.')

# Create input fields for each feature
N = st.number_input('Nitrogen (N)', min_value=0.0, max_value=200.0, value=90.0)
P = st.number_input('Phosphorus (P)', min_value=0.0, max_value=200.0, value=42.0)
K = st.number_input('Potassium (K)', min_value=0.0, max_value=200.0, value=43.0)
temperature = st.number_input('Temperature (°C)', min_value=0.0, max_value=50.0, value=20.88)
humidity = st.number_input('Humidity (%)', min_value=0.0, max_value=100.0, value=82.00)
ph = st.number_input('pH Value', min_value=0.0, max_value=14.0, value=6.50)
rainfall = st.number_input('Rainfall (mm)', min_value=0.0, max_value=300.0, value=202.93)

# Predict button
if st.button('Predict Crop'):
    # Collect input values into a DataFrame
    input_data = pd.DataFrame({
        'N': [N],
        'P': [P],
        'K': [K],
        'temperature': [temperature],
        'humidity': [humidity],
        'ph': [ph],
        'rainfall': [rainfall]
    })

    # Make prediction
    prediction_numeric = model.predict(input_data)

    # Decode the prediction
    predicted_crop_name = label_encoder.inverse_transform(prediction_numeric)

    st.success(f'The recommended crop is: {predicted_crop_name[0]}')
