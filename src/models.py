from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV
from xgboost import XGBRegressor


def train_models(X_train, y_train):
    """
    Train 3 models:
    - Linear Regression
    - Random Forest (with hyperparameter tuning)
    - XGBoost (with hyperparameter tuning)
    """
    models = {}

    # Linear Regression
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    models["Linear Regression"] = lr

    # Random Forest with hyperparameter tuning
    rf = RandomForestRegressor(random_state=42)
    rf_params = {
        'n_estimators': [50, 100, 200],
        'max_depth': [None, 5, 10],
        'min_samples_split': [2, 5]
    }
    rf_grid = GridSearchCV(rf, rf_params, cv=3, scoring='neg_mean_absolute_error', n_jobs=-1)
    rf_grid.fit(X_train, y_train)
    models["Random Forest"] = rf_grid.best_estimator_

    # XGBoost with hyperparameter tuning
    xgb = XGBRegressor(objective='reg:squarederror', random_state=42)
    xgb_params = {
        'n_estimators': [50, 100, 200],
        'max_depth': [3, 5, 7],
        'learning_rate': [0.01, 0.1, 0.2]
    }
    xgb_grid = GridSearchCV(xgb, xgb_params, cv=3, scoring='neg_mean_absolute_error', n_jobs=-1)
    xgb_grid.fit(X_train, y_train)
    models["XGBoost"] = xgb_grid.best_estimator_

    return models