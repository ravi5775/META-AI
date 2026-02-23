from sklearn.metrics import confusion_matrix, classification_report

def analyze_failures(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)

    failures = {
        "confusion_matrix": cm.tolist(),
        "classification_report": report
    }
    try:
        failures["error_rate"] = float((y_true != y_pred).mean())
    except Exception:
        failures["error_rate"] = None

    # Binary-case convenience fields
    if cm.shape == (2, 2):
        failures["false_positives"] = int(cm[0][1])
        failures["false_negatives"] = int(cm[1][0])
    else:
        failures["false_positives"] = None
        failures["false_negatives"] = None

    # Per-class FP/FN for multiclass
    per_class = {}
    for i in range(cm.shape[0]):
        fp = int(cm[:, i].sum() - cm[i, i])
        fn = int(cm[i, :].sum() - cm[i, i])
        per_class[str(i)] = {"false_positives": fp, "false_negatives": fn}
    failures["per_class"] = per_class

    return failures
