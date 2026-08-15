import joblib


def load_model(model_path="models/xgboost_sales_forecasting.pkl"):
    """
    Load the trained XGBoost model.
    """
    model = joblib.load(model_path)
    return model


def predict(model, X):
    predictions = model.predict(X)

    # Demand cannot be negative
    predictions = predictions.clip(min=0)

    return predictions