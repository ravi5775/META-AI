def self_audit(risks, eval_results, stability_results, failure_results, validation=None):
    audit = {}
    reasons = []
    warnings = []

    # Fairness & imbalance
    if risks["class_imbalance"]:
        warnings.append("Class imbalance detected; fairness risk exists.")

    # Overfitting risk
    if risks["overfitting_risk"] == "high":
        warnings.append("High overfitting risk due to limited data.")

    # Stability check
    unstable_models = [
        m for m, s in stability_results.items()
        if s["stability"] == "low"
    ]
    if unstable_models:
        warnings.append(
            f"Unstable performance observed in models: {unstable_models}"
        )

    # Failure severity (focus on false negatives)
    high_fn_models = []
    for m, f in failure_results.items():
        if f["false_negatives"] > f["false_positives"]:
            high_fn_models.append(m)

    if high_fn_models:
        warnings.append(
            f"High false-negative risk in models: {high_fn_models}"
        )

    # Data validation warnings
    if validation and validation.get("warnings"):
        warnings.append("Data validation issues detected.")

    # Final decision logic
    if warnings:
        audit["decision"] = "ACCEPT_WITH_WARNINGS"
        reasons.append(
            "Model demonstrates acceptable behavior but requires caution."
        )
    else:
        audit["decision"] = "ACCEPT"
        reasons.append(
            "Model is reliable, stable, and suitable for deployment."
        )

    audit["reasons"] = reasons
    audit["warnings"] = warnings
    return audit
