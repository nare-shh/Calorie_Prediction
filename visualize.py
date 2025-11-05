import matplotlib.pyplot as plt
import seaborn as sb
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

def visualize_data(filepath='calories.csv'):
    """Create various visualizations of the dataset"""
    df = pd.read_csv(filepath)
    
    # Basic scatter plot
    plt.figure(figsize=(10, 6))
    sb.scatterplot(x='Height', y='Weight', data=df)
    plt.title('Height vs Weight Distribution')
    plt.show()
    
    # Feature relationships with Calories
    features = ['Age', 'Height', 'Weight', 'Duration']
    
    plt.figure(figsize=(15, 10))
    for i, col in enumerate(features):
        plt.subplot(2, 2, i + 1)
        x = df.sample(1000)
        sb.scatterplot(x=col, y='Calories', data=x)
        plt.title(f'{col} vs Calories')
    plt.tight_layout()
    plt.show()
    
    # Distribution plots
    features = df.select_dtypes(include='float').columns
    
    plt.figure(figsize=(15, 10))
    for i, col in enumerate(features):
        plt.subplot(2, 3, i + 1)
        sb.histplot(df[col], kde=True)
        plt.title(f'Distribution of {col}')
    plt.tight_layout()
    plt.show()
    
    # Correlation heatmap
    df_numeric = df.copy()
    df_numeric.replace({'male': 0, 'female': 1}, inplace=True)
    
    plt.figure(figsize=(10, 8))
    sb.heatmap(df_numeric.corr(), annot=True, cmap='coolwarm', center=0)
    plt.title('Feature Correlation Matrix')
    plt.show()
    
    # High correlation heatmap (>0.9)
    plt.figure(figsize=(8, 8))
    sb.heatmap(df_numeric.corr() > 0.9, annot=True, cbar=False, cmap='RdYlGn')
    plt.title('High Correlation Features (>0.9)')
    plt.show()

if __name__ == '__main__':
    visualize_data()