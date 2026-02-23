
import pandas as pd
import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from core.uncertainty import ConformalPredictor

def test_conformal_prediction_coverage():
    """
    Verify that the ConformalPredictor actually achieves the target coverage (e.g., 95%)
    on a synthetic dataset.
    """
    # 1. Generate Synthetic Data
    X, y = make_classification(n_samples=1000, n_features=20, n_classes=2, random_state=42)
    
    # 2. Split Data (Train / Calibration / Test)
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, random_state=42)
    X_cal, X_test, y_cal, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)
    
    # 3. Train Base Model
    model = RandomForestClassifier(n_estimators=10, random_state=42)
    model.fit(X_train, y_train)
    
    # 4. Calibrate Conformal Predictor
    alpha = 0.05 # 95% Confidence
    cp = ConformalPredictor(model, alpha=alpha)
    cp.fit(X_cal, y_cal)
    
    # 5. Evaluate
    metrics = cp.evaluate_coverage(X_test, y_test)
    
    print(f"\nTest Metrics: {metrics}")
    
    # Assertion: Empirical coverage should be close to 1 - alpha (within 5% tolerance)
    expected_coverage = 1 - alpha
    actual_coverage = metrics['empirical_coverage']
    
    assert actual_coverage >= expected_coverage - 0.05, \
        f"Coverage too low! Expected ~{expected_coverage}, got {actual_coverage}"
        
    print("✅ Conformal Prediction Test Passed: Coverage Guarantee Met.")

if __name__ == "__main__":
    test_conformal_prediction_coverage()
