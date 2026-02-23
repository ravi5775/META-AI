"""
Enhanced Explainability Suite
Integrates: SHAP, LIME for comprehensive model interpretability
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from typing import Dict, List, Optional, Any, Union
import warnings
warnings.filterwarnings('ignore')

# SHAP imports
try:
    import shap
    SHAP_AVAILABLE = True
except (ImportError, OSError) as e:
    SHAP_AVAILABLE = False
    print(f"Warning: SHAP not available or failed to initialize: {e}")


# LIME imports
try:
    from lime import lime_tabular
    from lime.lime_text import LimeTextExplainer
    LIME_AVAILABLE = True
except (ImportError, OSError) as e:
    LIME_AVAILABLE = False
    print(f"Warning: LIME not available or failed to initialize: {e}")


class ExplainabilityEngine:
    """
    Comprehensive model explainability using SHAP and LIME
    """
    
    def __init__(self):
        """Initialize explainability engine"""
        self.shap_explainer = None
        self.lime_explainer = None
        self.feature_names = None
        
    # ==========================================
    # SHAP EXPLANATIONS
    # ==========================================
    
    def explain_with_shap(
        self,
        model: Any,
        X: Union[np.ndarray, pd.DataFrame],
        feature_names: Optional[List[str]] = None,
        explainer_type: str = 'auto',
        max_display: int = 20
    ) -> Dict[str, Any]:
        """
        Generate SHAP explanations for model predictions
        
        Args:
            model: Trained model
            X: Feature matrix
            feature_names: Feature names
            explainer_type: 'tree', 'kernel', 'deep', or 'auto'
            max_display: Maximum features to display
            
        Returns:
            Dictionary containing SHAP values and visualizations
        """
        if not SHAP_AVAILABLE:
            return {"error": "SHAP not installed"}
        
        # Convert to DataFrame if needed
        if isinstance(X, np.ndarray):
            if feature_names is None:
                feature_names = [f"feature_{i}" for i in range(X.shape[1])]
            X_df = pd.DataFrame(X, columns=feature_names)
        else:
            X_df = X
            feature_names = X.columns.tolist()
        
        self.feature_names = feature_names
        
        # Select appropriate explainer
        if explainer_type == 'auto':
            # Try to detect model type
            model_type = type(model).__name__
            if any(tree_model in model_type for tree_model in ['RandomForest', 'XGB', 'LightGBM', 'CatBoost', 'GradientBoosting', 'DecisionTree']):
                explainer_type = 'tree'
            else:
                explainer_type = 'kernel'
        
        # Create explainer
        try:
            if explainer_type == 'tree':
                self.shap_explainer = shap.TreeExplainer(model)
            elif explainer_type == 'kernel':
                # Use a background dataset (sample for efficiency)
                background = shap.sample(X_df, min(100, len(X_df)))
                self.shap_explainer = shap.KernelExplainer(model.predict_proba, background)
            elif explainer_type == 'deep':
                self.shap_explainer = shap.DeepExplainer(model, X_df[:100])
            else:
                raise ValueError(f"Unknown explainer type: {explainer_type}")
            
            # Calculate SHAP values
            shap_values = self.shap_explainer.shap_values(X_df)
            
            # Handle multi-class case
            if isinstance(shap_values, list):
                # For binary classification, use positive class
                shap_values_to_plot = shap_values[1] if len(shap_values) == 2 else shap_values[0]
            else:
                shap_values_to_plot = shap_values
            
            # Calculate feature importance
            feature_importance = np.abs(shap_values_to_plot).mean(axis=0)
            importance_dict = dict(zip(feature_names, feature_importance))
            importance_dict = dict(sorted(importance_dict.items(), key=lambda x: x[1], reverse=True))
            
            return {
                'shap_values': shap_values,
                'feature_importance': importance_dict,
                'explainer': self.shap_explainer,
                'feature_names': feature_names,
                'X': X_df
            }
            
        except Exception as e:
            return {"error": f"SHAP explanation failed: {str(e)}"}
    
    def create_shap_summary_plot(
        self,
        shap_values: np.ndarray,
        X: pd.DataFrame,
        plot_type: str = 'dot',
        max_display: int = 20
    ) -> plt.Figure:
        """
        Create SHAP summary plot
        
        Args:
            shap_values: SHAP values array
            X: Feature matrix
            plot_type: 'dot', 'bar', or 'violin'
            max_display: Maximum features to display
            
        Returns:
            Matplotlib Figure
        """
        if not SHAP_AVAILABLE:
            return None
        
        # Handle multi-class
        if isinstance(shap_values, list):
            shap_values = shap_values[1] if len(shap_values) == 2 else shap_values[0]
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        if plot_type == 'dot':
            shap.summary_plot(shap_values, X, max_display=max_display, show=False)
        elif plot_type == 'bar':
            shap.summary_plot(shap_values, X, plot_type='bar', max_display=max_display, show=False)
        elif plot_type == 'violin':
            shap.summary_plot(shap_values, X, plot_type='violin', max_display=max_display, show=False)
        
        plt.tight_layout()
        return plt.gcf()
    
    def create_shap_waterfall_plot(
        self,
        shap_values: np.ndarray,
        X: pd.DataFrame,
        instance_idx: int = 0
    ) -> plt.Figure:
        """
        Create SHAP waterfall plot for a single instance
        
        Args:
            shap_values: SHAP values
            X: Feature matrix
            instance_idx: Index of instance to explain
            
        Returns:
            Matplotlib Figure
        """
        if not SHAP_AVAILABLE:
            return None
        
        # Handle multi-class
        if isinstance(shap_values, list):
            shap_values = shap_values[1] if len(shap_values) == 2 else shap_values[0]
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Create explanation object
        explanation = shap.Explanation(
            values=shap_values[instance_idx],
            base_values=self.shap_explainer.expected_value if hasattr(self.shap_explainer, 'expected_value') else 0,
            data=X.iloc[instance_idx].values,
            feature_names=X.columns.tolist()
        )
        
        shap.waterfall_plot(explanation, show=False)
        plt.tight_layout()
        return plt.gcf()
    
    def create_shap_force_plot_html(
        self,
        shap_values: np.ndarray,
        X: pd.DataFrame,
        instance_idx: int = 0
    ) -> str:
        """
        Create interactive SHAP force plot (HTML)
        
        Args:
            shap_values: SHAP values
            X: Feature matrix
            instance_idx: Index of instance to explain
            
        Returns:
            HTML string
        """
        if not SHAP_AVAILABLE:
            return "<p>SHAP not available</p>"
        
        # Handle multi-class
        if isinstance(shap_values, list):
            shap_values = shap_values[1] if len(shap_values) == 2 else shap_values[0]
        
        expected_value = self.shap_explainer.expected_value
        if isinstance(expected_value, np.ndarray):
            expected_value = expected_value[1] if len(expected_value) == 2 else expected_value[0]
        
        force_plot = shap.force_plot(
            expected_value,
            shap_values[instance_idx],
            X.iloc[instance_idx],
            matplotlib=False
        )
        
        return shap.getjs() + force_plot.html()
    
    # ==========================================
    # LIME EXPLANATIONS
    # ==========================================
    
    def explain_with_lime(
        self,
        model: Any,
        X: Union[np.ndarray, pd.DataFrame],
        instance_idx: int,
        feature_names: Optional[List[str]] = None,
        num_features: int = 10,
        num_samples: int = 5000
    ) -> Dict[str, Any]:
        """
        Generate LIME explanation for a single instance
        
        Args:
            model: Trained model
            X: Feature matrix
            instance_idx: Index of instance to explain
            feature_names: Feature names
            num_features: Number of features to show
            num_samples: Number of samples for LIME
            
        Returns:
            Dictionary containing LIME explanation
        """
        if not LIME_AVAILABLE:
            return {"error": "LIME not installed"}
        
        # Convert to numpy array
        if isinstance(X, pd.DataFrame):
            feature_names = X.columns.tolist()
            X_array = X.values
        else:
            X_array = X
            if feature_names is None:
                feature_names = [f"feature_{i}" for i in range(X.shape[1])]
        
        # Create LIME explainer
        self.lime_explainer = lime_tabular.LimeTabularExplainer(
            X_array,
            feature_names=feature_names,
            mode='classification',
            discretize_continuous=True
        )
        
        # Get prediction function
        if hasattr(model, 'predict_proba'):
            predict_fn = model.predict_proba
        else:
            predict_fn = model.predict
        
        # Generate explanation
        try:
            explanation = self.lime_explainer.explain_instance(
                X_array[instance_idx],
                predict_fn,
                num_features=num_features,
                num_samples=num_samples
            )
            
            # Extract feature importance
            lime_importance = dict(explanation.as_list())
            
            return {
                'explanation': explanation,
                'feature_importance': lime_importance,
                'instance_idx': instance_idx,
                'prediction': predict_fn(X_array[instance_idx:instance_idx+1])[0]
            }
            
        except Exception as e:
            return {"error": f"LIME explanation failed: {str(e)}"}
    
    def create_lime_plot(
        self,
        lime_explanation: Any,
        figsize: tuple = (12, 6)
    ) -> plt.Figure:
        """
        Create LIME explanation plot
        
        Args:
            lime_explanation: LIME explanation object
            figsize: Figure size
            
        Returns:
            Matplotlib Figure
        """
        if not LIME_AVAILABLE:
            return None
        
        fig = lime_explanation.as_pyplot_figure(figsize=figsize)
        plt.tight_layout()
        return fig
    
    # ==========================================
    # COUNTERFACTUAL EXPLANATIONS
    # ==========================================
    
    def generate_counterfactuals(
        self,
        model: Any,
        instance: np.ndarray,
        desired_class: int,
        feature_names: Optional[List[str]] = None,
        max_iterations: int = 100
    ) -> Dict[str, Any]:
        """
        Generate counterfactual explanations
        
        Args:
            model: Trained model
            instance: Single instance to explain
            desired_class: Desired prediction class
            feature_names: Feature names
            max_iterations: Maximum optimization iterations
            
        Returns:
            Dictionary with counterfactual instance and changes
        """
        # Simple gradient-based counterfactual generation
        instance_cf = instance.copy()
        
        if hasattr(model, 'predict_proba'):
            predict_fn = model.predict_proba
        else:
            predict_fn = lambda x: model.predict(x)
        
        # Iteratively modify features
        for _ in range(max_iterations):
            pred = predict_fn(instance_cf.reshape(1, -1))
            
            if isinstance(pred[0], np.ndarray):
                pred_class = np.argmax(pred[0])
            else:
                pred_class = int(pred[0])
            
            if pred_class == desired_class:
                break
            
            # Random perturbation (simple approach)
            perturbation = np.random.randn(len(instance_cf)) * 0.1
            instance_cf += perturbation
        
        # Calculate changes
        changes = instance_cf - instance
        
        if feature_names is None:
            feature_names = [f"feature_{i}" for i in range(len(instance))]
        
        significant_changes = {
            feature_names[i]: {
                'original': instance[i],
                'counterfactual': instance_cf[i],
                'change': changes[i]
            }
            for i in range(len(instance))
            if abs(changes[i]) > 0.01
        }
        
        return {
            'counterfactual_instance': instance_cf,
            'changes': significant_changes,
            'achieved_class': pred_class,
            'desired_class': desired_class,
            'success': pred_class == desired_class
        }
    
    # ==========================================
    # GLOBAL INTERPRETABILITY
    # ==========================================
    
    def aggregate_feature_importance(
        self,
        shap_importance: Dict[str, float],
        lime_importance: Optional[Dict[str, float]] = None,
        top_k: int = 20
    ) -> go.Figure:
        """
        Aggregate and visualize feature importance from multiple methods
        
        Args:
            shap_importance: SHAP feature importance
            lime_importance: Optional LIME feature importance
            top_k: Number of top features to show
            
        Returns:
            Plotly Figure
        """
        # Get top features from SHAP
        sorted_features = sorted(shap_importance.items(), key=lambda x: x[1], reverse=True)[:top_k]
        features = [f[0] for f in sorted_features]
        shap_values = [f[1] for f in sorted_features]
        
        # Create figure
        fig = go.Figure()
        
        # Add SHAP importance
        fig.add_trace(go.Bar(
            y=features,
            x=shap_values,
            name='SHAP',
            orientation='h',
            marker_color='lightblue'
        ))
        
        # Add LIME importance if available
        if lime_importance:
            lime_values = [lime_importance.get(f, 0) for f in features]
            fig.add_trace(go.Bar(
                y=features,
                x=lime_values,
                name='LIME',
                orientation='h',
                marker_color='lightgreen'
            ))
        
        fig.update_layout(
            title='Feature Importance Comparison',
            xaxis_title='Importance Score',
            yaxis_title='Features',
            template='plotly_dark',
            height=600,
            barmode='group'
        )
        
        return fig


# ==========================================
# UTILITY FUNCTIONS
# ==========================================

def explain_prediction(
    model: Any,
    X: pd.DataFrame,
    instance_idx: int,
    method: str = 'both'
) -> Dict[str, Any]:
    """
    Convenience function to explain a single prediction
    
    Args:
        model: Trained model
        X: Feature matrix
        instance_idx: Instance to explain
        method: 'shap', 'lime', or 'both'
        
    Returns:
        Dictionary with explanations
    """
    engine = ExplainabilityEngine()
    results = {}
    
    if method in ['shap', 'both']:
        shap_result = engine.explain_with_shap(model, X)
        if 'error' not in shap_result:
            results['shap'] = shap_result
    
    if method in ['lime', 'both']:
        lime_result = engine.explain_with_lime(model, X, instance_idx)
        if 'error' not in lime_result:
            results['lime'] = lime_result
    
    return results

def compute_feature_importance(model: Any, X: pd.DataFrame) -> Dict[str, float]:
    """
    Global utility to compute feature importance for a model.
    Used by main.py pipeline.
    """
    engine = ExplainabilityEngine()
    
    # Try SHAP first
    shap_results = engine.explain_with_shap(model, X)
    if "feature_importance" in shap_results:
        return shap_results["feature_importance"]
        
    # Fallback to model's own feature_importances_ if available
    try:
        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
            feature_names = X.columns.tolist()
            return dict(zip(feature_names, importances))
        elif hasattr(model, "coef_"):
            importances = np.abs(model.coef_[0])
            feature_names = X.columns.tolist()
            return dict(zip(feature_names, importances))
    except Exception:
        pass
        
    return {}

