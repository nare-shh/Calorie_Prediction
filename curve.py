from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Lasso, Ridge
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error as mae
import pickle
import warnings
import matplotlib.pyplot as plt
import numpy as np
warnings.filterwarnings('ignore')

from data_preprocessing import (
    load_and_preprocess_data,
    prepare_features,
    scale_features,
    save_scaler
)

def plot_training_curves(results, save_path='training_curves.png'):
    """Plot training and validation errors for all models"""
    models = list(results.keys())
    train_errors = [results[m]['train_error'] for m in models]
    val_errors = [results[m]['val_error'] for m in models]
    
    x = np.arange(len(models))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(12, 6))
    bars1 = ax.bar(x - width/2, train_errors, width, label='Training Error', alpha=0.8)
    bars2 = ax.bar(x + width/2, val_errors, width, label='Validation Error', alpha=0.8)
    
    ax.set_xlabel('Models', fontsize=12, fontweight='bold')
    ax.set_ylabel('Mean Absolute Error', fontsize=12, fontweight='bold')
    ax.set_title('Model Performance Comparison: Training vs Validation Error', 
                 fontsize=14, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=45, ha='right')
    ax.legend(fontsize=10)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.2f}',
                   ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f'\nTraining curves saved to: {save_path}')
    plt.close()

def plot_error_comparison(results, save_path='error_comparison.png'):
    """Plot comparison of training vs validation error"""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    models = list(results.keys())
    train_errors = [results[m]['train_error'] for m in models]
    val_errors = [results[m]['val_error'] for m in models]
    
    ax.scatter(train_errors, val_errors, s=200, alpha=0.6, c=range(len(models)), cmap='viridis')
    
    # Add diagonal line (perfect fit)
    min_val = min(min(train_errors), min(val_errors))
    max_val = max(max(train_errors), max(val_errors))
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.5, label='Perfect Fit')
    
    # Annotate points
    for i, model in enumerate(models):
        ax.annotate(model, (train_errors[i], val_errors[i]), 
                   xytext=(5, 5), textcoords='offset points', fontsize=9)
    
    ax.set_xlabel('Training Error (MAE)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Validation Error (MAE)', fontsize=12, fontweight='bold')
    ax.set_title('Training vs Validation Error\n(Points near red line indicate good generalization)', 
                 fontsize=14, fontweight='bold', pad=20)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f'Error comparison plot saved to: {save_path}')
    plt.close()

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
    print("="*60)
    print("MODEL TRAINING AND EVALUATION")
    print("="*60)
    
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
        print(f'Overfitting Gap: {abs(val_error - train_error):.2f}')
    
    # Find best model (lowest validation error)
    best_model_name = min(results, key=lambda x: results[x]['val_error'])
    best_model = results[best_model_name]['model']
    
    print("\n" + "="*60)
    print(f'BEST MODEL: {best_model_name}')
    print(f'Validation Error: {results[best_model_name]["val_error"]:.2f}')
    print("="*60)
    
    # Save best model
    with open('best_model.pkl', 'wb') as f:
        pickle.dump(best_model, f)
    print(f'\nBest model saved to: best_model.pkl')
    
    # Generate and save visualizations
    plot_training_curves(results)
    plot_error_comparison(results)
    
    return results, best_model_name

if __name__ == '__main__':
    train_models()