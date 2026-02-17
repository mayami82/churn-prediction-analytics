from src.data_preprocessing import load_data, preprocess_data
from src.train_model import train_logistic, train_xgboost
from src.evaluate_model import evaluate
import shap


def main():
    df = load_data("data/churn.csv.csv")

    X_train, X_test, y_train, y_test, scaler = preprocess_data(df)

    print("Training Logistic Regression...")
    log_model = train_logistic(X_train, y_train)
    evaluate(log_model, X_test, y_test)

    print("\nTraining XGBoost...")
    xgb_model = train_xgboost(X_train, y_train)
    evaluate(xgb_model, X_test, y_test)

    # SHAP Explainability
    print("\nGenerating SHAP Explanation...")
    explainer = shap.Explainer(xgb_model)
    shap_values = explainer(X_test)
    shap.plots.bar(shap_values)


if __name__ == "__main__":
    main()
