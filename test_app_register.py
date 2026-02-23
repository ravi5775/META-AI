import sys
import os

# Add the project root to the Python path
sys.path.insert(0, os.path.dirname(__file__))

from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import make_classification
from mlops.model_registry import register_model

# Simulate the app's flow: create a model and register it
X, y = make_classification(n_samples=100, n_features=4, n_classes=2, random_state=42)
model = RandomForestClassifier(random_state=42)
model.fit(X, y)

# This mimics the call in interface/app.py line 125
try:
    register_model(model)
    print("SUCCESS: register_model called successfully in app context.")
except Exception as e:
    print(f"ERROR in app context: {e}")
