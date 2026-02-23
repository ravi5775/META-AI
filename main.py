import pandas as pd
from core.data_profiling import profile_dataset
from core.risk_reasoning import analyze_risks
from core.strategy_output import generate_strategy
from core.model_training import train_model
from core.stability_analysis import stability_test
from core.explainability import compute_feature_importance
from core.failure_analysis import analyze_failures
from core.self_audit import self_audit
from core.report_generator import generate_report
from core.data_validation import validate_dataset
from core.model_card import generate_model_card
from core.llm_advisor import generate_llm_insights

from core.data_loader import load_data

# Load dataset (Robust: Loads file if exists, else generates synthetic)
df, target_column = load_data("data/raw/your_dataset.csv", "target")

# Phase 1: Data Profiling
profile = profile_dataset(df, target_column)
validation = validate_dataset(df, target_column)

# Phase 2: Risk Reasoning
risks = analyze_risks(profile)

# Phase 3: Strategy Output
strategy = generate_strategy(risks)

print("\n--- DATA PROFILE ---")
for k, v in profile.items():
    print(f"{k}: {v}")

print("\n--- DATA VALIDATION ---")
for k, v in validation.items():
    print(f"{k}: {v}")

print("\n--- IDENTIFIED RISKS ---")
for k, v in risks.items():
    print(f"{k}: {v}")

print("\n--- STRATEGY DECISION ---")
for k, v in strategy.items():
    print(f"{k}: {v}")

print("\n--- MODEL TRAINING & EVALUATION ---")

trained_models = {}
evaluation_results = {}

for model_name in strategy["models_to_try"]:
    model, metrics = train_model(
        model_name,
        df,
        target_column,
        random_state=42
    )

    trained_models[model_name] = model
    evaluation_results[model_name] = metrics

    print(f"\nModel: {model_name}")
    if metrics:
        for k, v in metrics.items():
            print(f"{k}: {round(v, 4)}")
    else:
        print("Training failed or insufficient data.")


print("\n--- RELIABILITY & STABILITY ANALYSIS ---")

stability_results = {}

for model_name in strategy["models_to_try"]:
    stability = stability_test(
        train_model,
        model_name,
        df,
        target_column,
        strategy["primary_metric"],
        runs=3
    )

    stability_results[model_name] = stability

    print(f"\nModel: {model_name}")
    print(f"F1 Scores: {stability['scores']}")
    print(f"Mean F1: {round(stability['mean'], 4)}")
    print(f"Std Dev: {round(stability['std'], 4)}")
    print(f"Stability: {stability['stability']}")


print("\n--- EXPLAINABILITY & FAILURE ANALYSIS ---")

for model_name, model in trained_models.items():
    print(f"\nModel: {model_name}")

    X = df.drop(columns=[target_column])
    y = df[target_column]

    if model is None:
        print("Model not available.")
        continue

    y_pred = model.predict(X)

    shap_importance = compute_feature_importance(model, X)
    failures = analyze_failures(y, y_pred)

    print("Top Features:")
    for f, v in list(shap_importance.items())[:5]:
        print(f"{f}: {round(v, 4)}")

    print("False Positives:", failures["false_positives"])
    print("False Negatives:", failures["false_negatives"])


print("\n--- SELF AUDIT & FINAL DECISION ---")

failure_results = {}

for model_name, model in trained_models.items():
    X = df.drop(columns=[target_column])
    y = df[target_column]
    if model is None:
        continue
    y_pred = model.predict(X)
    failure_results[model_name] = analyze_failures(y, y_pred)

audit = self_audit(
    risks,
    evaluation_results,
    stability_results,
    failure_results,
    validation=validation
)

print("FINAL DECISION:", audit["decision"])
for w in audit["warnings"]:
    print("WARNING:", w)

print("\n--- UNCERTAINTY QUANTIFICATION (RESEARCH LAYER) ---")
try:
    from core.uncertainty import ConformalPredictor
    from sklearn.model_selection import train_test_split
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    
    # 1. Prepare Data Split for Research Verification
    X_full = df.drop(columns=[target_column])
    y_full = df[target_column]
    
    # Split: 60% Train, 20% Calibration, 20% Test
    X_train, X_temp, y_train, y_temp = train_test_split(X_full, y_full, test_size=0.4, random_state=42)
    X_cal, X_test, y_cal, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)
    
    print(f"Data Splits - Train: {len(X_train)}, Cal: {len(X_cal)}, Test: {len(X_test)}")
    
    # 2. Retrain Best Model on Train Split
    best_model_name_uq = "RandomForest" # Default fallback
    best_score_uq = -1
    primary_metric = strategy.get("primary_metric", "f1")
    
    for m_name, metrics in evaluation_results.items():
        if metrics and metrics.get(primary_metric, 0) > best_score_uq:
            best_score_uq = metrics.get(primary_metric, 0)
            best_model_name_uq = m_name
            
    print(f"Selected Best Model for Uncertainty Analysis: {best_model_name_uq}")
    
    model_uq = None
    if best_model_name_uq == "RandomForest":
        model_uq = RandomForestClassifier(n_estimators=100, random_state=42)
    elif best_model_name_uq == "GradientBoosting":
        model_uq = GradientBoostingClassifier(random_state=42)
    elif best_model_name_uq == "LogisticRegression":
        model_uq = LogisticRegression(max_iter=1000, random_state=42)
        
    if model_uq:
        model_uq.fit(X_train, y_train)
        
        # 3. Apply Conformal Prediction
        cp = ConformalPredictor(model_uq, alpha=0.05) # 95% Confidence
        cp.fit(X_cal, y_cal)
        
        uq_metrics = cp.evaluate_coverage(X_test, y_test)
        
        print(f"Target Coverage: {uq_metrics.get('target_coverage', 0.95):.2%}")
        print(f"Empirical Coverage: {uq_metrics.get('empirical_coverage', 0):.2%}")
        print(f"Avg Prediction Set Size: {uq_metrics.get('average_set_size', 0):.2f}")
        
    else:
        print("Skipping Uncertainty: Best model type not supported for auto-retraining in this demo.")

except Exception as e:
    print(f"Uncertainty Analysis Failed: {e}")

print("\n--- GENERATING ENGINEERING REPORT ---")

best_model_name = None
best_score = -1
primary_metric = strategy.get("primary_metric", "f1")
for model_name, metrics in evaluation_results.items():
    if metrics and metrics.get(primary_metric, 0) > best_score:
        best_score = metrics.get(primary_metric, 0)
        best_model_name = model_name

best_metrics = evaluation_results.get(best_model_name, {})

model_card = generate_model_card(
    best_model_name or "BestModel",
    best_metrics,
    profile,
    risks,
    stability_results,
    validation,
    None
)

report_path = generate_report(
    profile,
    risks,
    strategy,
    evaluation_results,
    stability_results,
    audit,
    validation=validation,
    model_card=model_card,
    failure_analysis=failure_results,
    llm_insights=generate_llm_insights(
        profile,
        risks,
        strategy,
        evaluation_results,
        validation,
        stability_results,
        failure_results
    )
)

print("Report generated:", report_path)
