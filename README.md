# 🚀 META AI BUILDER++ - Quick Start Guide

## Overview

**Meta AI Builder++** is a production-ready AutoML platform integrating **30+ cutting-edge technologies** for comprehensive machine learning workflows.

## 🎯 Features

✅ **Advanced Visualization**: Plotly 3D, Matplotlib, Seaborn  
✅ **Deep Learning**: PyTorch, TensorFlow, TabNet  
✅ **Explainability**: SHAP, LIME  
✅ **MLOps**: MLflow, DVC  
✅ **Multi-Interface**: Streamlit, FastAPI, Gradio  
✅ **Databases**: MySQL, PostgreSQL, MongoDB  
✅ **RAG System**: FAISS, ChromaDB, LangChain  
✅ **Cloud Ready**: AWS, GCP, Azure  
✅ **Containerized**: Docker, docker-compose  

---

## 🚀 Quick Start

### Option 1: Docker (Recommended)

```bash
# Start all services
docker-compose up -d

# Access interfaces
# Streamlit UI: http://localhost:8501
# FastAPI Docs: http://localhost:8000/docs
# Gradio Demo: http://localhost:7860
# MLflow UI: http://localhost:5000
```

### Option 2: Local Installation

```bash
# Install dependencies
pip install -r requirements.txt

# Run Streamlit app
streamlit run app.py

# Or run FastAPI server
uvicorn api.fastapi_server:app --reload

# Or run Gradio demo
python interface/gradio_demo.py
```

---

## 📊 Usage Examples

### 1. Streamlit UI

```bash
streamlit run app.py
```

- Upload CSV dataset
- Select compute engine (Turbo or Neural)
- Enable AutoML optimization
- Train models and view results
- Explore SHAP/LIME explanations
- Chat with AI assistant

### 2. FastAPI REST API

```bash
# Start server
uvicorn api.fastapi_server:app --host 0.0.0.0 --port 8000

# Upload dataset
curl -X POST "http://localhost:8000/upload-dataset" \
  -F "file=@data.csv" \
  -F "dataset_name=my_dataset"

# Train models
curl -X POST "http://localhost:8000/train" \
  -H "Content-Type: application/json" \
  -d '{
    "target_column": "target",
    "model_names": ["RandomForest", "XGBoost"],
    "optimize": true
  }'

# Make predictions
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "features": [[1.0, 2.0, 3.0, 4.0]],
    "model_name": "RandomForest"
  }'
```

### 3. Gradio Interactive Demo

```bash
python interface/gradio_demo.py
```

Access at `http://localhost:7860` for interactive model training and exploration.

---

## 🗄️ Database Setup

### MySQL

```bash
# Using Docker
docker-compose up mysql -d

# Manual setup
mysql -u root -p
CREATE DATABASE meta_ai_builder;
```

### PostgreSQL

```bash
# Using Docker
docker-compose up postgres -d

# Manual setup
psql -U postgres
CREATE DATABASE meta_ai_builder;
```

### MongoDB

```bash
# Using Docker
docker-compose up mongodb -d
```

---

## ☁️ Cloud Deployment

### AWS (SageMaker)

```python
from deployment.aws.sagemaker_deploy import AWSDeployer

deployer = AWSDeployer(region_name="us-east-1")
deployer.create_bucket("my-models-bucket")
deployer.upload_to_s3("model.tar.gz", "my-models-bucket", "models/model.tar.gz")

# Deploy to SageMaker
deployer.deploy_to_sagemaker(
    model_name="my-model",
    model_data_s3_uri="s3://my-models-bucket/models/model.tar.gz",
    framework="sklearn"
)
```

### GCP (Vertex AI)

```python
from deployment.gcp.vertex_ai_deploy import GCPDeployer

deployer = GCPDeployer(project_id="my-project", location="us-central1")
deployer.upload_to_gcs("model.pkl", "my-models-bucket", "models/model.pkl")

# Deploy to Vertex AI
deployer.deploy_sklearn_model(
    model_name="my-model",
    model_gcs_uri="gs://my-models-bucket/models/model.pkl"
)
```

### Azure (Azure ML)

```python
from deployment.azure.azure_ml_deploy import AzureDeployer

deployer = AzureDeployer(
    subscription_id="your-sub-id",
    resource_group="my-rg",
    workspace_name="my-workspace"
)

# Deploy to Azure ML
deployer.deploy_sklearn_model(
    model_name="my-model",
    model_path="model.pkl",
    endpoint_name="my-endpoint"
)
```

---

## 🔍 Advanced Features

### RAG System

```python
from llm.rag_system import RAGSystem

# Initialize RAG
rag = RAGSystem(embedding_model="openai", vector_store="faiss")

# Ingest experiment results
rag.ingest_experiment_results(experiment_data)

# Ask questions
result = rag.answer_question("What was the best model for classification?")
print(result['answer'])

# Get recommendations
recommendations = rag.recommend_models(
    dataset_description="Tabular data with 10 features, binary classification",
    problem_type="classification"
)
```

### Explainability

```python
from core.explainability import ExplainabilityEngine

explainer = ExplainabilityEngine()

# SHAP explanations
shap_result = explainer.explain_with_shap(model, X)
fig = explainer.create_shap_summary_plot(shap_result['shap_values'], X)

# LIME explanations
lime_result = explainer.explain_with_lime(model, X, instance_idx=0)
fig = explainer.create_lime_plot(lime_result['explanation'])
```

### Visualization

```python
from core.visualization_engine import VisualizationEngine

viz = VisualizationEngine()

# 3D feature space
fig_3d = viz.create_3d_feature_space(X, y, method='pca')

# Statistical analysis
stat_figs = viz.plot_statistical_analysis(df, target_col='target')

# Model performance
fig_perf = viz.visualize_model_performance(metrics_dict)
```

---

## 📚 API Documentation

- **Streamlit UI**: Interactive web interface
- **FastAPI Docs**: http://localhost:8000/docs
- **Gradio Demo**: http://localhost:7860

---

## 🛠️ Technology Stack

**Data Science**: NumPy, Pandas, Matplotlib, Seaborn, Plotly  
**ML Frameworks**: Scikit-learn, XGBoost, LightGBM, CatBoost  
**Deep Learning**: PyTorch, TensorFlow, Keras, TabNet  
**Optimization**: Optuna, GridSearchCV, RandomizedSearchCV  
**Explainability**: SHAP, LIME  
**MLOps**: MLflow, DVC  
**Web Frameworks**: FastAPI, Flask, Streamlit, Gradio  
**Databases**: MySQL, PostgreSQL, MongoDB  
**LLM/RAG**: OpenAI, LangChain, FAISS, ChromaDB, Hugging Face  
**Cloud**: AWS (boto3, SageMaker), GCP (Vertex AI), Azure (Azure ML)  
**Containerization**: Docker, docker-compose  

---

## 📖 Documentation

See `implementation_plan.md` for detailed architecture and component descriptions.

---

## 🤝 Support

For issues or questions, check the API documentation or review the implementation plan.

**Status**: Production-Ready ✅
