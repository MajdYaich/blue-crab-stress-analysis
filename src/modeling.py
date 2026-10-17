# ==============================
# MODELING
# ==============================

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.ensemble import RandomForestClassifier
from lazypredict.Supervised import LazyClassifier


def split_data(X, y):
    """Séparation train/test"""
    return train_test_split(X, y, test_size=0.2, random_state=42)


def run_lazypredict(X_train, X_test, y_train, y_test):
    """Comparaison des modèles"""
    clf = LazyClassifier(verbose=0, ignore_warnings=True)
    models, predictions = clf.fit(X_train, X_test, y_train, y_test)
    print("\nComparaison des modèles :")
    print(models)
    return models


def optimize_random_forest(X_train, y_train):
    """Optimisation RandomForest - Version rapide"""
    # Reduced parameters for faster training
    param_grid = {
        "n_estimators": [50],          # Reduced from [100, 150]
        "max_depth": [10]               # Single value instead of [10, 15]
    }

    grid = GridSearchCV(
        RandomForestClassifier(random_state=42, n_jobs=-1),
        param_grid,
        cv=2,                           # Reduced from 3 to 2
        n_jobs=-1,
        verbose=1
    )

    grid.fit(X_train, y_train)
    print("\nMeilleurs paramètres :", grid.best_params_)
    print("Score du meilleur modèle :", grid.best_score_)
    return grid.best_estimator_


def evaluate_model(model, X_test, y_test):
    """Évaluation finale"""
    y_pred = model.predict(X_test)

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # ROC AUC: handle binary and multiclass classifiers. For multiclass,
    # use predict_proba (ovr) when available and specify multi_class.
    try:
        unique_labels = len(set(y_test))
        if unique_labels > 2:
            # multiclass
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(X_test)
                auroc = roc_auc_score(y_test, probs, multi_class="ovr", average="macro")
            elif hasattr(model, "decision_function"):
                scores = model.decision_function(X_test)
                auroc = roc_auc_score(y_test, scores, multi_class="ovr", average="macro")
            else:
                auroc = "n/a (no probability/decision_function)"
        else:
            # binary
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(X_test)[:, 1]
                auroc = roc_auc_score(y_test, probs)
            else:
                auroc = roc_auc_score(y_test, y_pred)
    except Exception as e:
        auroc = f"error computing ROC AUC: {e}"

    print("\nROC AUC:", auroc)
