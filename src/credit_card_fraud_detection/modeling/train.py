import mlflow
import pandas as pd
import mlflow.xgboost
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import recall_score


# Training and logging model.
def train_model(train: pd.DataFrame, test: pd.DataFrame, target_col: str = "is_fraud") -> None:
    
    """
    "Trains an XGBoost model and logs with MLflow.
    """
    
    X_train = train.drop(columns=[target_col])
    X_test = test.drop(columns=[target_col])
    y_train, y_test = train[target_col], test[target_col]
    
    params = {
        "n_estimators": 300,
        "learning_rate": 0.1,
        "max_depth": 6,
        "random_state": 42, 
        "n_jobs": -1, 
        "eval_metric":"logloss"
     }
    
    model = XGBClassifier(**params)
    
    with mlflow.start_run():
        # Train model
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        rec = recall_score(y_test, preds)

        # Log params, metrics, and model
        mlflow.log_params(params)
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("recall", rec)
        mlflow.xgboost.log_model(model, "model")

        # 🔑 Log dataset so it shows in MLflow UI
        train_ds = mlflow.data.from_pandas(train, source="training_data")
        test_ds = mlflow.data.from_pandas(test, source="testing_data")
        mlflow.log_input(train_ds, context="training")
        mlflow.log_input(test_ds, context="testing")

    
    