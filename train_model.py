"""
Script to generate dataset and train the machine learning model
Run this once to initialize the model and data
"""
from utils import generate_medical_dataset, train_model
import pandas as pd

if __name__ == "__main__":
    print("Generating medical cost dataset...")
    df = generate_medical_dataset(n_samples=1338)
    
    print(f"Dataset created with {len(df)} samples")
    print(f"\nDataset Info:")
    print(df.describe())
    
    # Save dataset
    df.to_csv('insurance_data.csv', index=False)
    print("\nDataset saved to insurance_data.csv")
    
    print("\nTraining Random Forest model...")
    model_data = train_model(df)
    
    print(f"\nModel Training Complete!")
    print(f"Training R² Score: {model_data['train_score']:.4f}")
    print(f"Testing R² Score: {model_data['test_score']:.4f}")
    print(f"Model saved to insurance_model.pkl")
