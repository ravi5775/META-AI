"""
Gradio Interactive Demo Interface
Integrates: Gradio for interactive ML demos
"""

import gradio as gr
import pandas as pd
import numpy as np
import sys
import os
from typing import Tuple, Dict, Any
import plotly.graph_objects as go

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.data_loader import load_data
from core.data_profiling import profile_dataset
from core.model_training import train_model
from core.explainability import ExplainabilityEngine
from core.visualization_engine import VisualizationEngine


# ==========================================
# GLOBAL STATE
# ==========================================

class DemoState:
    """Store demo state"""
    def __init__(self):
        self.df = None
        self.target_col = None
        self.models = {}
        self.metrics = {}
        self.best_model_name = None


state = DemoState()


# ==========================================
# CORE FUNCTIONS
# ==========================================

def load_dataset(file) -> Tuple[str, str]:
    """Load uploaded CSV file"""
    try:
        state.df = pd.read_csv(file.name)
        
        profile_text = f"""
        ✅ **Dataset Loaded Successfully!**
        
        - **Rows**: {len(state.df):,}
        - **Columns**: {len(state.df.columns)}
        - **Features**: {', '.join(state.df.columns.tolist())}
        
        **Data Types**:
        {state.df.dtypes.to_string()}
        
        **Missing Values**:
        {state.df.isnull().sum().to_string()}
        """
        
        # Return column choices for target selection
        column_choices = gr.Dropdown(choices=state.df.columns.tolist(), label="Select Target Column")
        
        return profile_text, column_choices
        
    except Exception as e:
        return f"❌ Error loading dataset: {str(e)}", gr.Dropdown(choices=[], label="Select Target Column")


def train_models_demo(target_column: str, model_list: list, enable_automl: bool) -> Tuple[str, str, Any]:
    """Train selected models"""
    if state.df is None:
        return "❌ Please upload a dataset first!", "", None
    
    if not target_column:
        return "❌ Please select a target column!", "", None
    
    if not model_list:
        return "❌ Please select at least one model!", "", None
    
    state.target_col = target_column
    state.models = {}
    state.metrics = {}
    
    results_text = "## 🎯 Training Results\n\n"
    
    for model_name in model_list:
        try:
            results_text += f"### Training {model_name}...\n"
            
            model, metrics = train_model(
                model_name,
                state.df,
                target_column,
                optimize=enable_automl
            )
            
            if model:
                state.models[model_name] = model
                state.metrics[model_name] = metrics
                
                results_text += f"""
                ✅ **{model_name}** trained successfully!
                - Accuracy: {metrics.get('accuracy', 0):.4f}
                - Precision: {metrics.get('precision', 0):.4f}
                - Recall: {metrics.get('recall', 0):.4f}
                - F1 Score: {metrics.get('f1', 0):.4f}
                
                """
        except Exception as e:
            results_text += f"❌ Failed to train {model_name}: {str(e)}\n\n"
    
    # Find best model
    if state.metrics:
        state.best_model_name = max(state.metrics.items(), key=lambda x: x[1].get('accuracy', 0))[0]
        results_text += f"\n🏆 **Best Model**: {state.best_model_name}\n"
    
    # Create visualization
    viz_engine = VisualizationEngine()
    fig = viz_engine.visualize_model_performance(state.metrics, title="Model Performance Comparison")
    
    # Model choices for prediction
    model_choices = gr.Dropdown(choices=list(state.models.keys()), value=state.best_model_name, label="Select Model for Prediction")
    
    return results_text, "✅ Training complete! You can now make predictions.", model_choices


def make_prediction(model_name: str, feature_values: str) -> str:
    """Make prediction with selected model"""
    if not state.models:
        return "❌ Please train models first!"
    
    if model_name not in state.models:
        return f"❌ Model '{model_name}' not found!"
    
    try:
        # Parse feature values
        features = [float(x.strip()) for x in feature_values.split(',')]
        X = np.array(features).reshape(1, -1)
        
        # Get model
        model = state.models[model_name]
        
        # Make prediction
        prediction = model.predict(X)[0]
        
        # Get probability if available
        prob_text = ""
        if hasattr(model, 'predict_proba'):
            probabilities = model.predict_proba(X)[0]
            prob_text = "\n\n**Probabilities**:\n"
            for i, prob in enumerate(probabilities):
                prob_text += f"- Class {i}: {prob:.4f}\n"
        
        result = f"""
        ## 🎯 Prediction Result
        
        **Model**: {model_name}
        **Prediction**: {prediction}
        {prob_text}
        """
        
        return result
        
    except Exception as e:
        return f"❌ Prediction failed: {str(e)}"


def explain_model(model_name: str, instance_idx: int, method: str) -> Tuple[Any, str]:
    """Generate model explanation"""
    if not state.models or state.df is None:
        return None, "❌ Please train models first!"
    
    if model_name not in state.models:
        return None, f"❌ Model '{model_name}' not found!"
    
    try:
        # Prepare data
        X = state.df.drop(columns=[state.target_col])
        
        # Create explainer
        explainer = ExplainabilityEngine()
        
        if method == "SHAP":
            result = explainer.explain_with_shap(state.models[model_name], X)
            
            if 'error' in result:
                return None, f"❌ {result['error']}"
            
            # Create summary plot
            fig = explainer.create_shap_summary_plot(
                result['shap_values'],
                result['X'],
                plot_type='bar'
            )
            
            # Feature importance text
            importance_text = "## 🔍 Feature Importance (SHAP)\n\n"
            for feat, imp in list(result['feature_importance'].items())[:10]:
                importance_text += f"- **{feat}**: {imp:.4f}\n"
            
            return fig, importance_text
            
        elif method == "LIME":
            result = explainer.explain_with_lime(
                state.models[model_name],
                X,
                instance_idx
            )
            
            if 'error' in result:
                return None, f"❌ {result['error']}"
            
            # Create LIME plot
            fig = explainer.create_lime_plot(result['explanation'])
            
            # Explanation text
            explanation_text = f"## 🔍 LIME Explanation (Instance {instance_idx})\n\n"
            for feat, imp in list(result['feature_importance'].items())[:10]:
                explanation_text += f"- **{feat}**: {imp:.4f}\n"
            
            return fig, explanation_text
        
    except Exception as e:
        return None, f"❌ Explanation failed: {str(e)}"


def visualize_data() -> Tuple[Any, Any]:
    """Create data visualizations"""
    if state.df is None or state.target_col is None:
        return None, None
    
    try:
        viz_engine = VisualizationEngine()
        
        # 3D visualization
        X = state.df.drop(columns=[state.target_col]).values
        y = state.df[state.target_col].values
        
        fig_3d = viz_engine.create_3d_feature_space(X, y, method='pca', title="3D Feature Space (PCA)")
        
        # Statistical plots
        stat_figs = viz_engine.plot_statistical_analysis(state.df, state.target_col)
        correlation_fig = stat_figs.get('correlation_heatmap')
        
        return fig_3d, correlation_fig
        
    except Exception as e:
        return None, None


# ==========================================
# GRADIO INTERFACE
# ==========================================

def create_demo():
    """Create Gradio demo interface"""
    
    with gr.Blocks(theme=gr.themes.Soft(), title="Meta AI Builder Demo") as demo:
        gr.Markdown("""
        # 🧬 META AI BUILDER - Interactive Demo
        
        **Production-Ready AutoML Platform** with Advanced Explainability
        
        Upload your dataset, train models, make predictions, and explore explanations!
        """)
        
        with gr.Tabs():
            # ===== TAB 1: DATA UPLOAD =====
            with gr.Tab("📁 Data Upload"):
                gr.Markdown("### Upload Your Dataset")
                
                file_input = gr.File(label="Upload CSV File", file_types=[".csv"])
                load_btn = gr.Button("Load Dataset", variant="primary")
                
                profile_output = gr.Markdown()
                target_dropdown = gr.Dropdown(label="Select Target Column", choices=[])
                
                load_btn.click(
                    fn=load_dataset,
                    inputs=[file_input],
                    outputs=[profile_output, target_dropdown]
                )
            
            # ===== TAB 2: MODEL TRAINING =====
            with gr.Tab("🎯 Model Training"):
                gr.Markdown("### Train Machine Learning Models")
                
                with gr.Row():
                    with gr.Column():
                        model_checkboxes = gr.CheckboxGroup(
                            choices=["RandomForest", "XGBoost", "LightGBM", "LogisticRegression", "GradientBoosting"],
                            label="Select Models to Train",
                            value=["RandomForest", "XGBoost"]
                        )
                        automl_checkbox = gr.Checkbox(label="Enable AutoML (Optuna)", value=False)
                        train_btn = gr.Button("🚀 Start Training", variant="primary")
                    
                    with gr.Column():
                        training_output = gr.Markdown()
                        training_status = gr.Textbox(label="Status", interactive=False)
                
                model_dropdown = gr.Dropdown(label="Trained Models", choices=[])
                
                train_btn.click(
                    fn=train_models_demo,
                    inputs=[target_dropdown, model_checkboxes, automl_checkbox],
                    outputs=[training_output, training_status, model_dropdown]
                )
            
            # ===== TAB 3: PREDICTIONS =====
            with gr.Tab("🔮 Predictions"):
                gr.Markdown("### Make Predictions")
                
                with gr.Row():
                    with gr.Column():
                        pred_model_dropdown = gr.Dropdown(label="Select Model", choices=[])
                        feature_input = gr.Textbox(
                            label="Feature Values (comma-separated)",
                            placeholder="1.5, 2.3, 4.1, 0.8",
                            lines=2
                        )
                        predict_btn = gr.Button("Predict", variant="primary")
                    
                    with gr.Column():
                        prediction_output = gr.Markdown()
                
                predict_btn.click(
                    fn=make_prediction,
                    inputs=[pred_model_dropdown, feature_input],
                    outputs=[prediction_output]
                )
            
            # ===== TAB 4: EXPLAINABILITY =====
            with gr.Tab("🔍 Explainability"):
                gr.Markdown("### Model Explanations (SHAP & LIME)")
                
                with gr.Row():
                    with gr.Column():
                        explain_model_dropdown = gr.Dropdown(label="Select Model", choices=[])
                        explain_method = gr.Radio(
                            choices=["SHAP", "LIME"],
                            label="Explanation Method",
                            value="SHAP"
                        )
                        instance_slider = gr.Slider(
                            minimum=0,
                            maximum=100,
                            value=0,
                            step=1,
                            label="Instance Index (for LIME)"
                        )
                        explain_btn = gr.Button("Generate Explanation", variant="primary")
                    
                    with gr.Column():
                        explanation_text = gr.Markdown()
                
                explanation_plot = gr.Plot(label="Explanation Visualization")
                
                explain_btn.click(
                    fn=explain_model,
                    inputs=[explain_model_dropdown, instance_slider, explain_method],
                    outputs=[explanation_plot, explanation_text]
                )
            
            # ===== TAB 5: VISUALIZATIONS =====
            with gr.Tab("📊 Visualizations"):
                gr.Markdown("### Data Visualizations")
                
                viz_btn = gr.Button("Generate Visualizations", variant="primary")
                
                with gr.Row():
                    plot_3d = gr.Plot(label="3D Feature Space")
                    plot_corr = gr.Plot(label="Correlation Heatmap")
                
                viz_btn.click(
                    fn=visualize_data,
                    inputs=[],
                    outputs=[plot_3d, plot_corr]
                )
        
        gr.Markdown("""
        ---
        **Meta AI Builder v3.0** | Powered by: Scikit-learn, XGBoost, LightGBM, SHAP, LIME, Plotly, Gradio
        """)
    
    return demo


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":
    demo = create_demo()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True
    )
