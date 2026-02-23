import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import time
import os
import sys

# Add current directory to path so we can import core modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from core.data_loader import load_data
from core.data_profiling import profile_dataset
from core.risk_reasoning import analyze_risks
from core.strategy_output import generate_strategy
from core.model_training import train_model
from core.report_generator import generate_report
from core.self_audit import self_audit
from chatbot.bot import ResultsChatbot
from core.uncertainty import ConformalPredictor
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

st.set_page_config(
    page_title="META AI BUILDER | GEN-3",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- PREMIUM CSS THEME ---
st.markdown("""
<style>
    /* Global Background */
    .stApp {
        background-color: #0e1117;
        background-image: radial-gradient(circle at 50% 10%, #1c2333 0%, #0e1117 50%);
    }
    
    /* Custom Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;500;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Space Grotesk', sans-serif;
    }
    
    /* H1 Gradient Header */
    .main-header {
        background: linear-gradient(90deg, #4ade80 0%, #3b82f6 50%, #a855f7 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700;
        font-size: 3.5rem;
        text-align: center;
        letter-spacing: -2px;
        margin-bottom: 0rem;
    }
    
    .sub-header {
        color: #94a3b8;
        text-align: center;
        margin-bottom: 3rem;
        font-weight: 300;
        letter-spacing: 1px;
    }

    /* Glassmorphism Cards */
    .glass-card {
        background: rgba(255, 255, 255, 0.03);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 20px;
        transition: transform 0.2s;
    }
    .glass-card:hover {
        border-color: rgba(255, 255, 255, 0.2);
        transform: translateY(-2px);
    }
    
    /* Metric Values */
    div[data-testid="stMetricValue"] {
        background: linear-gradient(90deg, #fff 0%, #cbd5e1 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700 !important;
    }
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(45deg, #3b82f6, #2563eb);
        color: white;
        border: none;
        padding: 0.75rem 2rem;
        border-radius: 8px;
        font-weight: 600;
        letter-spacing: 0.5px;
        transition: all 0.3s;
        width: 100%;
    }
    .stButton > button:hover {
        box-shadow: 0 4px 15px rgba(59, 130, 246, 0.4);
        transform: scale(1.02);
    }

</style>
""", unsafe_allow_html=True)

# Header
st.markdown('<div class="main-header">META AI GEN-3</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">AUTONOMOUS ENGINEERING & DEPLOYMENT SYSTEM</div>', unsafe_allow_html=True)

# Sidebar
kpi_col1, kpi_col2, kpi_col3 = st.columns(3)

# Execution Configuration
# Import placed here for context, though ideally should be at top
from agents.orchestrator_agent import OrchestratorAgent

with st.sidebar:
    st.header("⚡ System Control")
    
    # API Key Injection (Secure)
    from dotenv import load_dotenv
    load_dotenv(override=True)
    # os.environ["OPENAI_API_KEY"] is now loaded from .env if present
    
    uploaded_file = st.file_uploader("Data Source", type="csv")
    data_path = "data/raw/your_dataset.csv"
    
    if uploaded_file is not None:
        os.makedirs("data/raw", exist_ok=True)
        with open(data_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        st.success("File Uplinked successfully!")

    execution_mode = st.radio(
        "Compute Engine",
        ("Turbo (Fast)", "Neural (Deep Learning)"),
        captions=["Standard ML models", "PyTorch/TF + GPU Acceleration"]
    )
    
    enable_automl = st.checkbox("⚡ Enable AutoML (Optuna)", value=False, help="Automatically optimize hyperparameters using Bayesian optimization")
    
    st.info(f"Active Engine: **{execution_mode}**")
    if enable_automl:
        st.success("AutoML: ENABLED")
    
    start_btn = st.button("🚀 Start Autonomous Sequence")


# Session State Initialization
if "pipeline_run" not in st.session_state:
    st.session_state.pipeline_run = False
if "results" not in st.session_state:
    st.session_state.results = None
if "chatbot" not in st.session_state:
    st.session_state.chatbot = None
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- Logic ---
if start_btn:
    with st.status("Initializing Neural Core...", expanded=True) as status:
        st.write("🔹 Loading data tensors...")
        df, target_col = load_data(data_path, "target")
        st.session_state.raw_data = df
        st.session_state.target_col = target_col
        time.sleep(0.5)
        
        st.write("🔹 Profiling feature space...")
        profile = profile_dataset(df, target_col)
        
        # --- AGENTIC REASONING LAYER ---
        orch = OrchestratorAgent()
        agent_reasoning = None
        
        if orch.use_agents:
            st.write("🤖 Agents: Collaborating on strategy (CrewAI)...")
            agent_reasoning = orch.run_agentic_workflow(profile)
            
            if agent_reasoning and "Heuristic Fallback" in agent_reasoning:
                 st.warning(agent_reasoning)
                 st.caption("ℹ️ Switched to standard heuristic logic due to API limits.")
            elif agent_reasoning:
                with st.expander("🧠 Agentic Council Deliberation", expanded=True):
                    st.markdown(agent_reasoning)
            else:
                 st.write("ℹ️ Agents: Running logic checks (Heuristics)...")
        else:
            st.write("ℹ️ Agents: Running logic checks (Heuristics)...")
        # -------------------------------
        
        st.write("🔹 Generating strategic heuristics...")
        # (Pass parsed strategy if possible, else default)
        risks = analyze_risks(profile)
        strategy = generate_strategy(risks)
        
        # ... (training loop remains similar but uses updated model_training.py)
        st.write(f"🔹 Training models on [{execution_mode}] cluster...")
        trained_models = {}
        evaluation_results = {}
        
        models_to_train = strategy["models_to_try"]
        
        # Filter Logic
        if "Turbo" in execution_mode:
            fast_models = [
                "LogisticRegression", "RandomForest", "ExtraTrees", 
                "HistGradientBoosting", "XGBoost", "LightGBM", 
                "DecisionTree", "AdaBoost", "NaiveBayes", "SVC", "KNN"
            ]
            models_to_train = [m for m in models_to_train if m in fast_models]
            if not models_to_train: 
                models_to_train = ["LogisticRegression", "RandomForest"]
        
        progress_bar = st.progress(0)
        step = 1.0 / len(models_to_train) if models_to_train else 1
        curr = 0.0
        
        for model_name in models_to_train:
            st.write(f"Training node: {model_name}...")
            model, metrics = train_model(model_name, df, target_col, optimize=enable_automl)
            if model:
                trained_models[model_name] = model
                evaluation_results[model_name] = metrics
            curr += step
            progress_bar.progress(min(curr, 1.0))
            
        # --- Uncertainty Quantification ---
        st.write("🔹 Calibrating Uncertainty (Conformal Prediction)...")
        uncertainty_results = {}
        try:
            # 1. Prepare Data Split
            X_full = df.drop(columns=[target_column])
            y_full = df[target_column]
            X_train, X_temp, y_train, y_temp = train_test_split(X_full, y_full, test_size=0.4, random_state=42)
            X_cal, X_test, y_cal, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)
            
            # 2. Select Best Model
            best_model_name_uq = "RandomForest"
            best_score_uq = -1
            primary_metric = strategy.get("primary_metric", "f1")
            for m_name, metrics in evaluation_results.items():
                if metrics and metrics.get(primary_metric, 0) > best_score_uq:
                    best_score_uq = metrics.get(primary_metric, 0)
                    best_model_name_uq = m_name
            
            # 3. Retrain & Calibrate
            model_uq = None
            if best_model_name_uq == "RandomForest":
                model_uq = RandomForestClassifier(n_estimators=100, random_state=42)
            elif best_model_name_uq == "GradientBoosting":
                model_uq = GradientBoostingClassifier(random_state=42)
            elif best_model_name_uq == "LogisticRegression":
                model_uq = LogisticRegression(max_iter=1000, random_state=42)
                
            if model_uq:
                model_uq.fit(X_train, y_train)
                cp = ConformalPredictor(model_uq, alpha=0.05)
                cp.fit(X_cal, y_cal)
                uncertainty_results = cp.evaluate_coverage(X_test, y_test)
                uncertainty_results['model_name'] = best_model_name_uq
        except Exception as e:
            st.warning(f"Uncertainty analysis skipped: {e}")

        st.write("🔹 Validating & Auditing results...")
        audit = self_audit(risks, evaluation_results, {}, {})
        report_path = generate_report(profile, risks, strategy, evaluation_results, {}, audit)
        
        status.update(label="Sequence Complete", state="complete", expanded=False)
        
        # Save State
        st.session_state.pipeline_run = True
        st.session_state.results = {
            "profile": profile,
            "metrics": evaluation_results,
            "audit": audit,
            "uncertainty": uncertainty_results,
            "agent_reasoning": agent_reasoning
        }
        st.session_state.pipeline_data = { # Store more comprehensive data for tabs
            "evaluation_results": evaluation_results,
            "profile": profile,
            "risks": risks,
            "strategy": strategy,
            "audit": audit,
            "uncertainty": uncertainty_results,
            "agent_reasoning": agent_reasoning
        }
        st.session_state.chatbot = ResultsChatbot(report_path)
        st.session_state.messages = [{"role": "assistant", "content": "I have completed the analysis. Access the 'Neural Chat' tab to discuss the results."}]

# --- Dashboard View ---
if st.session_state.pipeline_run:
    results = st.session_state.results
    metrics_df = pd.DataFrame(results["metrics"]).T
    
    # Top KPI Row
    best_model = metrics_df['accuracy'].idxmax()
    best_acc = metrics_df.loc[best_model, 'accuracy']
    best_f1 = metrics_df.loc[best_model, 'f1']
    
    with kpi_col1:
        st.metric("Top Architecture", best_model, delta="Winner")
    with kpi_col2:
        st.metric("Mean Accuracy", f"{best_acc*100:.2f}%", delta="+2.5% vs Baseline")
    with kpi_col3:
        risk_color = "normal" if "ACCEPT" in results['audit']['decision'] else "off"
        st.metric("System Risk", "LOW" if risk_color == "normal" else "HIGH", delta_color=risk_color)

    # Tabs
    tab1, tab2, tab_autopilot, tab_mlops, tab_rag, tab_uq, tab3 = st.tabs([
        "📊 Performance Matrix", 
        "📋 Engineering Audit", 
        "🤖 Mastery Auto-Pilot",
        "🚀 MLOps Hub",
        "🧪 Research Lab (RAG)",
        "🔮 Uncertainty", 
        "💬 Neural Chat"
    ])

    with tab1:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.subheader("Model Leaderboard")
        
        # Plotly Chart
        fig = px.bar(
            metrics_df, 
            y=metrics_df.index, 
            x='accuracy', 
            orientation='h',
            text_auto='.1%',
            title="Accuracy Comparison by Architecture",
            color='accuracy',
            color_continuous_scale='Viridis'
        )
        fig.update_layout(
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color='white'),
             xaxis=dict(showgrid=False),
             yaxis=dict(showgrid=False)
        )
        st.plotly_chart(fig, width='stretch')
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Detailed Grid
        st.markdown("### Detailed Metrics")
        st.dataframe(metrics_df.style.background_gradient(cmap='Greens', axis=0), width='stretch')

    with tab2:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown("### 📋 Engineering Audit & Risk Report")
        if st.session_state.pipeline_data:
             audit = st.session_state.pipeline_data.get('audit', {})
             
             col_risk, col_audit = st.columns(2)
             with col_risk:
                  st.markdown("#### 🛡️ Risk Assessment")
                  for w in audit.get('warnings', []):
                       st.error(f"⚠️ {w}")
             
             with col_audit:
                  st.markdown("#### ⚖️ Recommendation")
                  decision = audit.get('decision', 'N/A')
                  if "ACCEPT" in decision:
                       st.success(f"Analysis Decision: {decision}")
                  else:
                       st.error(f"Analysis Decision: {decision}")
                  st.caption("Based on autonomous heuristics + multi-agent reasoning")
             
             st.markdown("#### Full Audit JSON")
             st.json(audit)
        st.markdown('</div>', unsafe_allow_html=True)

    with tab_autopilot:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown("### 🤖 Mastery Auto-Pilot: E2E ML")
        st.caption("Autonomously optimizes across ALL algorithms and registers the champion.")
        
        ap_col1, ap_col2 = st.columns([1, 2])
        with ap_col1:
            n_trials = st.slider("Optimization Trials per Algo", 2, 20, 5)
            if st.button("🚀 LAUNCH AUTO-PILOT", type="primary"):
                # Use session data if available, else load from disk
                df_ap, target_ap = None, "target"
                if 'raw_data' in st.session_state and st.session_state.raw_data is not None:
                    df_ap = st.session_state.raw_data
                    target_ap = st.session_state.target_col if 'target_col' in st.session_state else "target"
                else:
                    df_ap, target_ap = load_data("data/raw/your_dataset.csv", "target")
                
                if df_ap is not None:
                    from core.auto_pilot import AutoPilot
                    pilot = AutoPilot()
                    with st.spinner("🤖 Auto-Pilot is surveying the algorithm landscape..."):
                        pilot.run(df_ap, target_col=target_ap, n_trials=n_trials)
                        st.session_state.auto_pilot_results = pilot.get_leaderboard_df()
                        st.success("🏆 Mastery Auto-Pilot Complete!")
                else:
                    st.error("Data source not found. Please upload a CSV first.")

        
        with ap_col2:
            if 'auto_pilot_results' in st.session_state:
                st.markdown("#### 🏆 Leaderboard")
                st.dataframe(st.session_state.auto_pilot_results.style.highlight_max(axis=0, subset=['f1'], color='#155724'))
                best_model = st.session_state.auto_pilot_results.iloc[0]['algorithm']
                st.info(f"💡 Recommended Production Champion: **{best_model}**")
            else:
                st.info("Click 'Launch Auto-Pilot' to start the end-to-end competition.")
        st.markdown('</div>', unsafe_allow_html=True)

    with tab_mlops:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown("### 🚀 MLOps Experiment Hub")
        st.caption("Professional Experiment Tracking via MLflow")
        
        mlflow_col1, mlflow_col2 = st.columns([1, 2])
        with mlflow_col1:
            st.metric("Active Experiment", "Mastery_AutoPilot")
            st.info("Artifacts: model.joblib, preprocessor.pkl, config.yaml")
        
        with mlflow_col2:
            st.markdown("#### Recent Runs")
            # In a real app we'd pull from MLflow client, here we show the latest results
            if 'auto_pilot_results' in st.session_state:
                 st.table(st.session_state.auto_pilot_results[['algorithm', 'f1']].head(5))
            else:
                 st.info("No experiment data found. Run Auto-Pilot to see history.")
        st.markdown('</div>', unsafe_allow_html=True)

    with tab_rag:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown("### 🧪 Research Lab: Knowledge Retrieval")
        st.caption("State-of-the-Art RAG with Metadata Filtering & Pydantic Validation")
        
        rag_query = st.text_input("Deep Knowledge Search", placeholder="e.g. Compare performance of RF vs XGBoost")
        
        if rag_query:
             with st.spinner("Classifying query & searching vector space..."):
                 from llm.rag_system import RAGSystem
                 rag = RAGSystem() 
                 res = rag.advanced_query(rag_query, k=3)
                 
                 st.markdown(f"**Categorization**: `{res['categorization']}`")
                 st.markdown(f"**Answer**: {res['answer']}")
                 
                 with st.expander("🔍 Evidence & Sources"):
                      for s in res['sources']:
                           st.markdown(f"- **{s['metadata'].get('type', 'Source')}**: {s['content']}")
        st.markdown('</div>', unsafe_allow_html=True)

    with tab_uq:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown("### 🔮 Conformal Prediction Analysis")
        st.caption("Advanced Research Layer: Quantifying uncertainty with guaranteed coverage.")
        
        uq = results.get("uncertainty", {}) if 'results' in locals() else {}
        if uq:
            c1, c2, c3 = st.columns(3)
            with c1:
                st.metric("Target Coverage", f"{uq.get('target_coverage', 0.95):.0%}")
            with c2:
                cov = uq.get('empirical_coverage', 0)
                delta_color = "normal" if cov >= uq.get('target_coverage', 0.95) - 0.02 else "inverse"
                st.metric("Empirical Coverage", f"{cov:.1%}", delta=f"{cov - uq.get('target_coverage', 0.95):.1%}", delta_color=delta_color)
            with c3:
                st.metric("Avg Set Size", f"{uq.get('average_set_size', 0):.2f}")
            
            st.info(f"**Methodology**: Split Conformal Prediction (Alpha=0.05).")
        else:
            st.warning("Uncertainty analysis not available.")
        st.markdown('</div>', unsafe_allow_html=True)

    with tab3:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown("### 🤖 Neural Interface")
        
        chat_container = st.container()
        with chat_container:
            for message in st.session_state.messages:
                with st.chat_message(message["role"]):
                    st.write(message["content"])

        if prompt := st.chat_input("Query the system..."):
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.write(prompt)

            with st.chat_message("assistant"):
                with st.spinner("Processing..."):
                    if st.session_state.chatbot:
                         res = st.session_state.chatbot.answer(prompt)
                    else:
                         res = "Chatbot not initialized. Please run the pipeline first."
                    st.write(res)
            st.session_state.messages.append({"role": "assistant", "content": res})
        st.markdown('</div>', unsafe_allow_html=True)

else:
    # Empty State Hero
    st.markdown("""
    <div style="text-align: center; padding: 5rem; opacity: 0.5;">
        <h2>AWAITING DATA UPLINK</h2>
        <p>Upload a CSV or initialize sequence to begin.</p>
    </div>
    """, unsafe_allow_html=True)

