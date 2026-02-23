import sys
import os

# Add the project root to the Python path
sys.path.insert(0, os.path.dirname(__file__))

from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import make_classification
from mlops.model_registry import register_model

# Create a dummy model for testing
X, y = make_classification(n_samples=100, n_features=4, n_classes=2, random_state=42)
model = RandomForestClassifier(random_state=42)
model.fit(X, y)

# Test the register_model function
try:
    register_model(model, "Test_Model")
    print("SUCCESS: Model registered without errors.")
except Exception as e:
    print(f"ERROR: {e}")
