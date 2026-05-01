# src/synthetic.py
import numpy as np
import pandas as pd

def generate_synthetic(n=5000, seed=42):
    rng = np.random.RandomState(seed)
    age = rng.randint(18, 70, size=n)
    income = np.maximum(1000, rng.normal(30000, 15000, n).astype(int))
    credit_history_months = rng.randint(0, 240, size=n)
    credit_util = np.clip(rng.beta(2,5,size=n),0,1)
    recent_missed = rng.poisson(0.2, n)
    num_products = rng.randint(0,5, n)
    # simple "true" risk
    score = 0.3*(credit_util) + 0.00002*(50000-income) + 0.01*recent_missed + 0.02*(credit_history_months<12)
    p_default = 1/(1+np.exp(- (score*6 - 1)))
    default = (rng.rand(n) < p_default).astype(int)
    df = pd.DataFrame({
        'age': age,
        'income': income,
        'credit_history_months': credit_history_months,
        'credit_util': credit_util,
        'recent_missed': recent_missed,
        'num_products': num_products,
        'default': default
    })
    # add a protected attribute to test fairness
    df['gender'] = rng.choice(['M','F'], size=n, p=[0.7,0.3])
    return df

if __name__ == "__main__":
    df = generate_synthetic(10000)
    df.to_csv("data/raw/synthetic_loans.csv", index=False)
