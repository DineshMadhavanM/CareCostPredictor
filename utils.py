import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import pickle
import os

def generate_medical_dataset(n_samples=1338):
    """
    Generate a synthetic medical cost dataset similar to the Kaggle dataset
    """
    np.random.seed(42)
    
    # Generate features
    ages = np.random.randint(18, 65, n_samples)
    sexes = np.random.choice(['male', 'female'], n_samples)
    bmis = np.random.normal(30, 6, n_samples)
    bmis = np.clip(bmis, 15, 50)  # Realistic BMI range
    children = np.random.choice([0, 1, 2, 3, 4, 5], n_samples, p=[0.4, 0.25, 0.2, 0.1, 0.04, 0.01])
    smokers = np.random.choice(['yes', 'no'], n_samples, p=[0.2, 0.8])
    regions = np.random.choice(['northeast', 'northwest', 'southeast', 'southwest'], n_samples)
    
    # Calculate charges with realistic relationships
    base_cost = 3000
    charges = []
    
    for i in range(n_samples):
        cost = base_cost
        
        # Age factor (increases with age)
        cost += ages[i] * 250
        
        # BMI factor
        if bmis[i] > 30:
            cost += (bmis[i] - 30) * 300
        else:
            cost += bmis[i] * 50
            
        # Smoker factor (major impact)
        if smokers[i] == 'yes':
            cost *= 2.5
            
        # Children factor
        cost += children[i] * 500
        
        # Regional variation
        regional_multipliers = {
            'northeast': 1.1,
            'northwest': 0.95,
            'southeast': 1.15,
            'southwest': 0.9
        }
        cost *= regional_multipliers[regions[i]]
        
        # Add some random variation
        cost *= np.random.uniform(0.85, 1.15)
        
        charges.append(round(cost, 2))
    
    # Create DataFrame
    df = pd.DataFrame({
        'age': ages,
        'sex': sexes,
        'bmi': bmis.round(2),
        'children': children,
        'smoker': smokers,
        'region': regions,
        'charges': charges
    })
    
    return df

def train_model(df):
    """
    Train Random Forest model on the medical cost dataset
    """
    # Prepare features
    X = df.drop('charges', axis=1).copy()
    y = df['charges'].copy()
    
    # Encode categorical variables
    le_sex = LabelEncoder()
    le_smoker = LabelEncoder()
    le_region = LabelEncoder()
    
    X['sex'] = le_sex.fit_transform(X['sex'])
    X['smoker'] = le_smoker.fit_transform(X['smoker'])
    X['region'] = le_region.fit_transform(X['region'])
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train Random Forest model
    model = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10)
    model.fit(X_train, y_train)
    
    # Calculate score
    train_score = model.score(X_train, y_train)
    test_score = model.score(X_test, y_test)
    
    # Save model and encoders
    model_data = {
        'model': model,
        'le_sex': le_sex,
        'le_smoker': le_smoker,
        'le_region': le_region,
        'train_score': train_score,
        'test_score': test_score,
        'feature_names': list(X.columns)
    }
    
    with open('insurance_model.pkl', 'wb') as f:
        pickle.dump(model_data, f)
    
    return model_data

def load_model():
    """
    Load the trained model and encoders
    """
    if not os.path.exists('insurance_model.pkl'):
        # If model doesn't exist, create dataset and train
        df = generate_medical_dataset()
        df.to_csv('insurance_data.csv', index=False)
        return train_model(df)
    
    with open('insurance_model.pkl', 'rb') as f:
        return pickle.load(f)

def predict_cost(model_data, age, sex, bmi, children, smoker, region):
    """
    Predict insurance cost for given parameters
    """
    # Encode inputs
    sex_encoded = model_data['le_sex'].transform([sex])[0]
    smoker_encoded = model_data['le_smoker'].transform([smoker])[0]
    region_encoded = model_data['le_region'].transform([region])[0]
    
    # Create feature array
    features = np.array([[age, sex_encoded, bmi, children, smoker_encoded, region_encoded]])
    
    # Predict
    prediction = model_data['model'].predict(features)[0]
    
    return round(prediction, 2)

def get_risk_level(cost):
    """
    Categorize risk level based on predicted cost
    """
    if cost < 5000:
        return "Low", "🟢"
    elif cost < 15000:
        return "Medium", "🟡"
    else:
        return "High", "🔴"

def get_govt_vs_private_comparison(predicted_cost):
    """
    Compare with government and private insurance ranges
    """
    # Government schemes typically cover basic costs
    govt_coverage = min(predicted_cost * 0.6, 5000)
    
    # Private insurance offers more comprehensive coverage
    private_base = predicted_cost * 0.85
    private_premium = predicted_cost * 1.1
    
    return {
        'govt_coverage': round(govt_coverage, 2),
        'govt_out_of_pocket': round(predicted_cost - govt_coverage, 2),
        'private_base': round(private_base, 2),
        'private_premium': round(private_premium, 2)
    }
