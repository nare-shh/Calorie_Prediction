import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import pickle

def load_and_preprocess_data(filepath='calories.csv'):
    """Load and preprocess the calories dataset"""
    df = pd.read_csv(filepath)
    
    # Replace gender with numeric values
    df.replace({'male': 0, 'female': 1}, inplace=True)
    
    # Remove highly correlated features
    to_remove = ['Weight', 'Duration']
    df.drop(to_remove, axis=1, inplace=True)
    
    return df

def prepare_features(df):
    """Prepare features and target variables"""
    features = df.drop(['User_ID', 'Calories'], axis=1)
    target = df['Calories'].values
    
    return features, target

def scale_features(X_train, X_val=None):
    """Normalize features using StandardScaler"""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    
    if X_val is not None:
        X_val_scaled = scaler.transform(X_val)
        return X_train_scaled, X_val_scaled, scaler
    
    return X_train_scaled, scaler

def save_scaler(scaler, filepath='scaler.pkl'):
    """Save the fitted scaler"""
    with open(filepath, 'wb') as f:
        pickle.dump(scaler, f)

def load_scaler(filepath='scaler.pkl'):
    """Load the fitted scaler"""
    with open(filepath, 'rb') as f:
        return pickle.load(f)