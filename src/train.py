# src/train.py
import os
import joblib
import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

MODEL_OUT = "models/xgb.joblib"
DATA_PATH = "data/raw/synthetic_loans.csv"

def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    if 'default' not in df.columns:
        raise ValueError("Dataset must contain 'default' column as target.")
    X = df.drop(columns=['default'])
    y = df['default']
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

def basic_preprocess(X_train, X_test):
    # minimal consistent preprocessing: fillna numeric, keep category columns as-is
    num_cols = X_train.select_dtypes(include=['number']).columns.tolist()
    X_train[num_cols] = X_train[num_cols].fillna(X_train[num_cols].median())
    X_test[num_cols] = X_test[num_cols].fillna(X_train[num_cols].median())
    # no encoding here for simplicity; keep columns list
    return X_train, X_test

def train_and_save(model_path=MODEL_OUT, data_path=DATA_PATH):
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    X_train, X_test, y_train, y_test = load_data(data_path)
    X_train, X_test = basic_preprocess(X_train, X_test)

    # define protected attributes to keep for fairness checks (do not train on them)
    protected = [c for c in X_train.columns if c.lower() in ('gender', 'sex', 'race')]

    features = [c for c in X_train.columns if c not in protected]

    clf = XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.05,
                        use_label_encoder=False, eval_metric='logloss', random_state=42)
    clf.fit(X_train[features], y_train)

    # save a consistent artifact dict
    artifact = {
        "model": clf,
        "features": features,
        "protected": protected
    }
    joblib.dump(artifact, model_path)
    # evaluate
    preds_proba = clf.predict_proba(X_test[features])[:, 1]
    auc = roc_auc_score(y_test, preds_proba)
    print(f"Saved model to {model_path}. AUC = {auc:.4f}")
    return artifact

if __name__ == "__main__":
    train_and_save()
