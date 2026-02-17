"""
Model Training Module
Compares Logistic Regression and XGBoost.
"""

from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier


def train_logistic(X_train, y_train):
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    return model


def train_xgboost(X_train, y_train):
    model = XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.05,
        random_state=42
    )
    model.fit(X_train, y_train)
    return model
