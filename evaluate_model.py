"""
Model Evaluation Module
"""

from sklearn.metrics import accuracy_score, roc_auc_score, classification_report


def evaluate(model, X_test, y_test):
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    print("Accuracy:", accuracy_score(y_test, predictions))
    print("ROC-AUC:", roc_auc_score(y_test, probabilities))
    print("\nClassification Report:\n")
    print(classification_report(y_test, predictions))
