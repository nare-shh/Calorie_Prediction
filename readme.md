# Calorie Burn Prediction System

A machine learning-based system to predict calories burnt during exercise based on various physiological parameters.

## Project Structure

```
├── data_preprocessing.py   # Data loading and preprocessing functions
├── model_training.py       # Train and compare multiple ML models
├── predict.py             # Prediction functions
├── app.py                 # GUI application (Tkinter)
├── visualize.py           # Data visualization functions
└── README.md              # This file
```

## Features

- Multiple ML models (Linear Regression, XGBoost, Lasso, Random Forest, Ridge)
- Automatic model selection based on validation performance
- User-friendly GUI for predictions
- Data visualization tools

## Requirements

```bash
pip install numpy pandas matplotlib seaborn scikit-learn xgboost
```

## Usage

### 1. Train the Models

First, ensure you have the `calories.csv` dataset, then train the models:

```bash
python model_training.py
```

This will:
- Load and preprocess the data
- Train 5 different models
- Compare their performance
- Save the best model as `best_model.pkl`
- Save the scaler as `scaler.pkl`

### 2. Run the GUI Application

```bash
python app.py
```

Enter the following parameters:
- **Gender**: Male or Female
- **Age**: Age in years
- **Height**: Height in centimeters
- **Heart Rate**: Heart rate in beats per minute
- **Body Temperature**: Body temperature in Celsius

Click "Predict Calories" to get the prediction.

### 3. Make Predictions Programmatically

```python
from predict import predict_calories

calories = predict_calories(
    gender='male',
    age=25,
    height=175,
    heart_rate=120,
    body_temp=37.5
)
print(f'Predicted Calories: {calories:.2f}')
```

### 4. Visualize the Data (Optional)

```bash
python visualize.py
```

This creates various plots showing:
- Height vs Weight distribution
- Feature relationships with calories
- Feature distributions
- Correlation heatmaps

## Model Features

The model uses the following input features:
- Gender (encoded as 0 for male, 1 for female)
- Age (years)
- Height (cm)
- Heart Rate (bpm)
- Body Temperature (°C)

**Note**: Weight and Duration were removed due to high correlation with other features.

## Model Performance

The system trains 5 different models and automatically selects the best one based on validation Mean Absolute Error (MAE). Typical models include:

- Linear Regression
- XGBoost Regressor
- Lasso Regression
- Random Forest Regressor
- Ridge Regression

## Files Generated

After training, the following files will be created:
- `best_model.pkl`: The trained model with best performance
- `scaler.pkl`: StandardScaler fitted on training data

## License

This project is for educational purposes.