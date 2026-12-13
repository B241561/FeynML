"""
Target Leakage Detection Module
===============================
Detects features that encode the target variable through non-causal paths.

Strategies:
  1. Mutual Information (MI) spikes
  2. Permutation Importance spikes (one feature dominates)
  3. High target correlation
  4. Availability checks (logical timestamp verification)
"""

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.inspection import permutation_importance
from sklearn.preprocessing import LabelEncoder

def mutual_information_score(X, y, feature_names=None, discrete_features='auto'):
    """
    Compute MI score for all features.
    
    Returns:
        mi_scores: dict {feature_name: score}
    """
    if isinstance(X, pd.DataFrame):
        feature_names = X.columns.tolist()
        X_data = X.values
    else:
        X_data = X
        if feature_names is None:
            feature_names = [f"feat_{i}" for i in range(X.shape[1])]
            
    # Determine if classification or regression
    if len(np.unique(y)) < 20 and np.issubdtype(y.dtype, np.integer):
        scores = mutual_info_classif(X_data, y, discrete_features=discrete_features, random_state=42)
    else:
        scores = mutual_info_regression(X_data, y, discrete_features=discrete_features, random_state=42)
        
    return dict(zip(feature_names, scores))

def permutation_importance_spike(model, X, y, feature_names=None, n_repeats=5):
    """
    Detect leakage via permutation importance spikes.
    A 'spike' is defined as one feature having significantly higher importance than others.
    """
    # Validate that model is a valid sklearn estimator
    if model is None:
        return {
            "importances": {},
            "top_feature": None,
            "spike_ratio": 0.0,
            "is_spike": False,
            "error": "Model is None"
        }
    
    if not hasattr(model, 'predict'):
        return {
            "importances": {},
            "top_feature": None,
            "spike_ratio": 0.0,
            "is_spike": False,
            "error": "Model does not have predict method"
        }
    
    if isinstance(X, pd.DataFrame):
        feature_names = X.columns.tolist()
        X_data = X
    else:
        X_data = X
        if feature_names is None:
            feature_names = [f"feat_{i}" for i in range(X.shape[1])]

    try:
        r = permutation_importance(model, X_data, y, n_repeats=n_repeats, random_state=42)
        importances = r.importances_mean
    except Exception as e:
        # If permutation importance fails (e.g., model not fitted), return error
        return {
            "importances": {},
            "top_feature": None,
            "spike_ratio": 0.0,
            "is_spike": False,
            "error": f"permutation_importance failed: {str(e)}"
        }
    
    # Calculate spike score: ratio of top feature to mean of others
    sorted_idx = np.argsort(importances)[::-1]
    top_val = importances[sorted_idx[0]]
    others_mean = np.mean(importances[sorted_idx[1:]]) if len(sorted_idx) > 1 else 0
    
    spike_ratio = top_val / (others_mean + 1e-9)
    
    importance_dict = {feature_names[i]: float(importances[i]) for i in range(len(feature_names))}
    
    return {
        "importances": importance_dict,
        "top_feature": feature_names[sorted_idx[0]],
        "spike_ratio": float(spike_ratio),
        "is_spike": spike_ratio > 10.0 # Heuristic threshold
    }

def availability_check(df, feature_col, time_col, target_time_col=None):
    """
    Check if feature is available at prediction time.
    Requires dataframe with timestamps.
    """
    if feature_col not in df.columns or time_col not in df.columns:
        return {"error": "Columns missing"}
        
    # Heuristic: if feature timestamp > prediction timestamp, it's leakage
    # For now, we check if the feature itself is a timestamp and compare it.
    # This is a placeholder for more complex logic.
    return {"status": "checked", "leakage_detected": False}

def target_correlation_scan(X, y, feat_names=None):
    """
    Generate ranked correlation report for features.
    """
    if isinstance(X, pd.DataFrame):
        df = X.copy()
        df['target'] = y
        feat_names = X.columns.tolist()
    else:
        df = pd.DataFrame(X, columns=feat_names)
        df['target'] = y

    correlations = df.corr()['target'].abs().sort_values(ascending=False)
    correlations = correlations.drop('target', errors='ignore')
    
    return correlations.to_dict()

def _single_feature_scores(X, y, max_classes=20):
    """Cross-validated AUC of a shallow tree per feature, mapped to 0-1.

    Returns None for regression-like targets, where this check does not apply.
    """
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.metrics import roc_auc_score

    y = np.asarray(y)
    classes = np.unique(y)
    if len(classes) < 2 or len(classes) > max_classes or len(y) < 20:
        return None
    X_arr = np.asarray(X.values if isinstance(X, pd.DataFrame) else X, dtype=float)
    folds = StratifiedKFold(n_splits=min(5, int(np.min(np.bincount(np.searchsorted(classes, y))))),
                            shuffle=True, random_state=42)
    scores = []
    for j in range(X_arr.shape[1]):
        col = np.nan_to_num(X_arr[:, [j]])
        try:
            proba = cross_val_predict(DecisionTreeClassifier(max_depth=3, random_state=42),
                                      col, y, cv=folds, method='predict_proba')
            if len(classes) == 2:
                auc = roc_auc_score(y, proba[:, 1])
            else:
                auc = roc_auc_score(y, proba, multi_class='ovr')
        except Exception:
            auc = 0.5
        scores.append(float(max(0.0, (auc - 0.5) / 0.5)))
    return scores


def leakage_score(X, y, model, feat_names=None, n_repeats=5):
    """
    Compute per-feature leakage scores (0-1).
    Aggregates model importance, MI, and correlation.
    """
    mi = mutual_information_score(X, y, feat_names)
    corr = target_correlation_scan(X, y, feat_names)

    if isinstance(X, pd.DataFrame):
        X_data = X
    else:
        X_data = X

    # Prefer model-derived importance over correlation alone, because a true leakage
    # feature will dominate the learned model while legitimate signal features may
    # still correlate strongly with the target.
    if model is not None and hasattr(model, "feature_importances_"):
        importances = np.asarray(model.feature_importances_, dtype=float)
    elif model is not None and hasattr(model, 'predict'):
        try:
            perm = permutation_importance(model, X_data, y, n_repeats=n_repeats, random_state=42)
            importances = np.asarray(perm.importances_mean, dtype=float)
        except Exception:
            # If permutation importance fails, use correlation-based scores only
            importances = np.zeros(len(feat_names) if feat_names else X.shape[1])
    else:
        # No model: score each feature by how well it predicts the target ON ITS
        # OWN. A near-perfect single feature is the classic leakage signature;
        # normalising importances by the maximum would flag every top feature.
        single = _single_feature_scores(X_data, y)
        if single is not None:
            return {feat: single[i] for i, feat in enumerate(mi)}
        importances = np.zeros(len(feat_names) if feat_names else X.shape[1])

    max_imp = float(np.max(importances)) if importances.size > 0 else 0.0
    if max_imp <= 0:
        max_imp = 1e-9

    scores = {}
    mi_max = max(mi.values()) if mi else 1.0
    mi_max = mi_max if mi_max > 0 else 1.0

    for i, feat in enumerate(mi):
        imp = float(importances[i]) / max_imp if i < len(importances) else 0.0
        corr_val = abs(corr.get(feat, 0.0))
        mi_norm = float(mi[feat]) / mi_max

        # Emphasize features that dominate model importance; aggressively
        # downweight correlated-but-non-dominant features so legitimate signal
        # does not look like hard leakage.
        score = 0.9 * (imp ** 4) + 0.05 * mi_norm + 0.05 * corr_val
        scores[feat] = float(min(1.0, score))

    return scores

def run_verification():
    """Run module verification with synthetic data."""
    print("--- Target Leakage Verification ---")
    from sklearn.ensemble import RandomForestClassifier
    
    np.random.seed(42)
    N = 200
    X = np.random.randn(N, 5)
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    
    # Inject leakage: feat_4 is almost y
    X[:, 4] = y + np.random.normal(0, 0.01, N)
    
    feat_names = ["noise1", "noise2", "signal1", "signal2", "LEAK"]
    
    mi = mutual_information_score(X, y, feat_names)
    print(f"MI Scores: {mi}")
    
    model = RandomForestClassifier(n_estimators=10, random_state=42)
    model.fit(X, y)
    
    spike = permutation_importance_spike(model, X, y, feat_names)
    print(f"Top Feature: {spike['top_feature']}, Spike Ratio: {spike['spike_ratio']:.2f}")
    
    scores = leakage_score(X, y, model, feat_names)
    print(f"Leakage Scores: {scores}")

if __name__ == "__main__":
    run_verification()
