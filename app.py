import numpy as np
import pickle
import streamlit as st

# Load the saved model
with open('trained_model.sav', 'rb') as f:
    loaded_model = pickle.load(f)

# Function to make predictions
def diabetes_prediction(input_data):
    # Convert input to NumPy array
    input_data_as_numpy_array = np.asarray(input_data, dtype=np.float32)
    input_data_reshaped = input_data_as_numpy_array.reshape(1, -1)

    # Make prediction
    prediction = loaded_model.predict(input_data_reshaped)

    if prediction[0] == 0:
        return 'Non-Diabetic'
    else:
        return 'Diabetic'

# Streamlit UI
def main():
    st.title('🩺 Diabetes Prediction Web App')

    # Input fields
    Pregnancies = st.text_input('Number of Pregnancies')
    Glucose = st.text_input('Glucose Level')
    BloodPressure = st.text_input('Blood Pressure')
    SkinThickness = st.text_input('Skin Thickness')
    Insulin = st.text_input('Insulin Level')
    BMI = st.text_input('BMI')
    DiabetesPedigreeFunction = st.text_input('Diabetes Pedigree Function')
    Age = st.text_input('Age')

    diagnosis = ''

    # Predict when the button is clicked
    if st.button('Predict'):
        try:
            input_values = [
                float(Pregnancies), float(Glucose), float(BloodPressure),
                float(SkinThickness), float(Insulin), float(BMI),
                float(DiabetesPedigreeFunction), float(Age)
            ]
            diagnosis = diabetes_prediction(input_values)
            st.success(f'Result: {diagnosis}')
        except ValueError:
            st.error("⚠️ Please enter valid numeric values in all fields.")

if __name__ == '__main__':
    main()
