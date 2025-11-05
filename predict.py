import pickle
import numpy as np
import pandas as pd

def load_model(filepath='best_model.pkl'):
    """Load the trained model"""
    with open(filepath, 'rb') as f:
        return pickle.load(f)

def load_scaler(filepath='scaler.pkl'):
    """Load the fitted scaler"""
    with open(filepath, 'rb') as f:
        return pickle.load(f)

def predict_calories(gender, age, height, heart_rate, body_temp):
    """
    Predict calories burnt based on input features
    
    Parameters:
    - gender: 'male' or 'female'
    - age: age in years
    - height: height in cm
    - heart_rate: heart rate in bpm
    - body_temp: body temperature in Celsius
    
    Returns:
    - predicted calories burnt
    """
    # Load model and scaler
    model = load_model()
    scaler = load_scaler()
    
    # Convert gender to numeric
    gender_numeric = 0 if gender.lower() == 'male' else 1
    
    # Create feature array (matching training feature order)
    # Features: Gender, Age, Height, Heart_Rate, Body_Temp
    features = np.array([[gender_numeric, age, height, heart_rate, body_temp]])
    
    # Scale features
    features_scaled = scaler.transform(features)
    
    # Predict
    prediction = model.predict(features_scaled)
    
    return prediction[0]

if __name__ == '__main__':
    # Example prediction
    result = predict_calories(
        gender='male',
        age=25,
        height=175,
        heart_rate=120,
        body_temp=37.5
    )
    print(f'Predicted Calories: {result:.2f}')