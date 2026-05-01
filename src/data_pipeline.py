# src/data_pipeline.py
import pandas as pd
from category_encoders import TargetEncoder

def load_and_split(path="data/raw/synthetic_loans.csv", target='default'):
    df = pd.read_csv(path)
    X = df.drop(columns=[target])
    y = df[target]

    from sklearn.model_selection import train_test_split
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


def basic_preprocess(X_train, X_test, y_train):
    """
    Preprocess numeric + categorical features.
    Returns: X_train_p, X_test_p, encoder
    """
    cat_cols = X_train.select_dtypes(include=['object', 'category']).columns.tolist()
    num_cols = X_train.select_dtypes(include=['number']).columns.tolist()

    # Fill numeric missing values
    X_train[num_cols] = X_train[num_cols].fillna(X_train[num_cols].median())
    X_test[num_cols] = X_test[num_cols].fillna(X_train[num_cols].median())

    encoder = None
    if cat_cols:
        encoder = TargetEncoder(cols=cat_cols)
        encoder.fit(X_train[cat_cols], y_train)

        X_train[cat_cols] = encoder.transform(X_train[cat_cols])
        X_test[cat_cols] = encoder.transform(X_test[cat_cols])

    return X_train, X_test, encoder
