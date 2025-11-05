from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Lasso, Ridge
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error as mae
import pickle
import warnings
warnings.filterwarnings('ignore')

from data_preprocessing import (
    load_and_preprocess_data,
    prepare_features,
    scale_features,
    save_scaler
)

def train_models():
    """Train multiple models and compare their performance"""
    # Load and preprocess data
    df = load_and_preprocess_data('calories.csv')
    features, target = prepare_features(df)
    
    # Split data
    X_train, X_val, Y_train, Y_val = train_test_split(
        features, target,
        test_size=0.1,
        random_state=22
    )
    
    # Scale features
    X_train_scaled, X_val_scaled, scaler = scale_features(X_train, X_val)
    
    # Save scaler for later use
    save_scaler(scaler)
    
    # Define models
    models = {
        'LinearRegression': LinearRegression(),
        'XGBRegressor': XGBRegressor(),
        'Lasso': Lasso(),
        'RandomForestRegressor': RandomForestRegressor(),
        'Ridge': Ridge()
    }
    
    results = {}
    
    # Train and evaluate each model
    for name, model in models.items():
        print(f'\nTraining {name}...')
        model.fit(X_train_scaled, Y_train)
        
        train_preds = model.predict(X_train_scaled)
        train_error = mae(Y_train, train_preds)
        
        val_preds = model.predict(X_val_scaled)
        val_error = mae(Y_val, val_preds)
        
        results[name] = {
            'train_error': train_error,
            'val_error': val_error,
            'model': model
        }
        
        print(f'Training Error: {train_error:.2f}')
        print(f'Validation Error: {val_error:.2f}')
    
    # Find best model (lowest validation error)
    best_model_name = min(results, key=lambda x: results[x]['val_error'])
    best_model = results[best_model_name]['model']
    
    print(f'\nBest Model: {best_model_name}')
    print(f'Validation Error: {results[best_model_name]["val_error"]:.2f}')
    
    # Save best model
    with open('best_model.pkl', 'wb') as f:
        pickle.dump(best_model, f)
    
    return results, best_model_name

if __name__ == '__main__':
    train_models()