import pandas as pd
import numpy as np

def generate_enhanced_dataset(input_file='calories.csv', output_file='calories_enhanced.csv'):
    """
    Generate enhanced dataset with additional features based on the original calories.csv
    
    Features added:
    - Gender (male/female)
    - Age (10-80 years)
    - Height (150-195 cm)
    - Weight (40-120 kg, correlated with height)
    - Duration (0-30 minutes)
    - Heart_Rate (60-180 bpm, increases with duration)
    - Body_Temp (36.5-42°C, increases with exercise)
    """
    
    # Read the original dataset
    df = pd.read_csv(input_file)
    print(f"Original dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"Columns: {list(df.columns)}")
    
    # Set random seed for reproducibility
    np.random.seed(42)
    
    n_rows = len(df)
    
    # Generate Gender
    gender = np.random.choice(['male', 'female'], size=n_rows)
    
    # Generate Age (10-80 years)
    age = np.random.randint(10, 81, size=n_rows)
    
    # Generate Height (varies by gender)
    height = np.where(
        gender == 'male',
        np.random.randint(160, 196, size=n_rows),  # Male: 160-195 cm
        np.random.randint(150, 181, size=n_rows)   # Female: 150-180 cm
    )
    
    # Generate Weight (correlated with height)
    base_weight = (height - 100) * 0.9
    weight = np.round(base_weight + np.random.uniform(-15, 15, size=n_rows), 1)
    weight = np.clip(weight, 40, 120)  # Keep realistic range
    
    # Generate Duration (0-30 minutes)
    duration = np.round(np.random.uniform(0, 30, size=n_rows), 1)
    
    # Generate Heart Rate (60-180 bpm, increases with duration)
    base_heart_rate = 70 + duration * 2
    heart_rate = np.round(base_heart_rate + np.random.uniform(-20, 20, size=n_rows)).astype(int)
    heart_rate = np.clip(heart_rate, 60, 180)
    
    # Generate Body Temperature (36.5-42°C, increases with exercise)
    body_temp = np.round(36.5 + duration * 0.1 + np.random.uniform(0, 0.5, size=n_rows), 1)
    body_temp = np.clip(body_temp, 36.0, 42.0)
    
    # Create enhanced dataframe
    enhanced_df = pd.DataFrame({
        'User_ID': df['User_ID'],
        'Gender': gender,
        'Age': age,
        'Height': height,
        'Weight': weight,
        'Duration': duration,
        'Heart_Rate': heart_rate,
        'Body_Temp': body_temp,
        'Calories': df['Calories']
    })
    
    # Save to CSV
    enhanced_df.to_csv(output_file, index=False)
    
    print(f"\n✅ Enhanced dataset created successfully!")
    print(f"File: {output_file}")
    print(f"Rows: {enhanced_df.shape[0]}")
    print(f"Columns: {enhanced_df.shape[1]}")
    print(f"\nColumn names: {list(enhanced_df.columns)}")
    print(f"\nFirst few rows:")
    print(enhanced_df.head())
    print(f"\nDataset statistics:")
    print(enhanced_df.describe())
    
    return enhanced_df

if __name__ == '__main__':
    df = generate_enhanced_dataset()
    
    # Display some statistics
    print("\n" + "="*50)
    print("DATASET SUMMARY")
    print("="*50)
    print(f"Gender distribution:")
    print(df['Gender'].value_counts())
    print(f"\nAge range: {df['Age'].min()} - {df['Age'].max()}")
    print(f"Height range: {df['Height'].min()} - {df['Height'].max()} cm")
    print(f"Weight range: {df['Weight'].min()} - {df['Weight'].max()} kg")
    print(f"Duration range: {df['Duration'].min()} - {df['Duration'].max()} min")
    print(f"Heart Rate range: {df['Heart_Rate'].min()} - {df['Heart_Rate'].max()} bpm")
    print(f"Body Temp range: {df['Body_Temp'].min()} - {df['Body_Temp'].max()} °C")
    print(f"Calories range: {df['Calories'].min()} - {df['Calories'].max()}")