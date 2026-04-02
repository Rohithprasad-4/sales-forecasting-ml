from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np


def evaluate_models(models, X_test, y_test):
    """
    Evaluate all models and return results
    """

    results = {}

    for name, model in models.items():
        preds = model.predict(X_test)

        mae = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        r2 = r2_score(y_test, preds)

        results[name] = {
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2
        }

    return results