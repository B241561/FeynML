import joblib

from engine.paths import is_desktop_mode

MODEL_UPLOAD_UNAVAILABLE = "Model upload is available in the Desktop Edition."

# Authoritative feature list for FeynML Failure Detector
# These are the ONLY 16 features the RandomForestClassifier was trained on
FEYNML_MODEL_FEATURES = [
    "prediction_confidence",
    "data_drift_score",
    "feature_drift_score",
    "missing_rate",
    "outlier_rate",
    "class_imbalance_ratio",
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "auc_roc",
    "ece",
    "prediction_entropy",
    "latency_ms",
    "error_rate",
    "sample_count",
]


def load_model(filepath):
    """
    Loads a trained ML model from disk.
    Supports .pkl (pickle) and .joblib formats.
    
    Handles both:
    A) Raw estimator (e.g., RandomForestClassifier)
    B) Wrapped artifact (e.g., {"model": RandomForestClassifier, "features": [...], "metadata": {...}})

    Args:
        filepath (str): Path to the model file.

    Returns:
        The loaded and normalized model object with predict() and predict_proba() methods.

    Raises:
        ValueError: If the file extension is not supported or the model is invalid.
    """
    # Unpickling runs arbitrary code, so never do it on a shared web server.
    if not is_desktop_mode():
        raise PermissionError(MODEL_UPLOAD_UNAVAILABLE)

    if not (filepath.endswith('.pkl') or filepath.endswith('.joblib')):
        raise ValueError("Unsupported model format. Please upload a .pkl or .joblib file.")

    # joblib.load() handles both joblib-saved AND plain pickle-saved files —
    # it's a superset of pickle, so this works regardless of which
    # library the user's .pkl was originally saved with.
    model = joblib.load(filepath)

    # Normalize: if the loaded artifact is a dictionary, extract the actual estimator
    if isinstance(model, dict):
        # Try common keys that might contain the actual model
        for key in ['model', 'estimator', 'clf', 'classifier', 'regressor', 'algorithm']:
            if key in model:
                model = model[key]
                break
        else:
            # If no recognized key, raise an error
            raise ValueError(
                "Loaded model is a dictionary but does not contain a recognized model key. "
                "Expected keys: 'model', 'estimator', 'clf', 'classifier', 'regressor', or 'algorithm'. "
                "Please upload a raw estimator or a dictionary with one of these keys."
            )

    # Validate that the normalized model has the required methods
    if not hasattr(model, 'predict'):
        raise ValueError(
            "Model does not have a 'predict' method. "
            "Please upload a valid scikit-learn estimator or compatible model."
        )

    return model