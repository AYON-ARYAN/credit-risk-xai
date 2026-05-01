# src/synthetic_rich.py
import numpy as np
import pandas as pd

# -------------------------------------------------------
# Helper generators
# -------------------------------------------------------
def generate_bank_txn_aggregates(n, rng):
    avg_monthly_balance = rng.normal(25000, 18000, n).clip(1000).astype(int)
    salary_credit_count = rng.poisson(1, n)
    avg_inflow = np.abs(rng.normal(30000, 22000, n)).astype(int)
    avg_outflow = (avg_inflow * rng.uniform(0.6, 0.9, n)).astype(int)
    cash_withdrawals = rng.poisson(1.5, n)
    bounced_txns = rng.poisson(0.05, n)
    return avg_monthly_balance, salary_credit_count, avg_inflow, avg_outflow, cash_withdrawals, bounced_txns


def generate_loan_history(n, rng):
    prev_loans = rng.poisson(1.0, n)
    worst_dpd = rng.choice([0, 30, 60, 90], size=n, p=[0.8, 0.12, 0.06, 0.02])
    months_since_default = rng.randint(12, 240, n)
    return prev_loans, worst_dpd, months_since_default


def generate_device_signals(n, rng):
    device_age = rng.randint(6, 60, n)
    rooted = rng.choice([0, 1], size=n, p=[0.99, 0.01])
    apps_installed = rng.poisson(35, n)
    return device_age, rooted, apps_installed


# -------------------------------------------------------
# Main synthetic generator
# -------------------------------------------------------
def generate_synthetic(n=10000, seed=42):
    rng = np.random.RandomState(seed)

    # ---------------- DEMOGRAPHICS ----------------
    age = rng.randint(21, 65, size=n)
    gender = rng.choice(['M', 'F', 'O'], size=n, p=[0.68, 0.30, 0.02])
    education = rng.choice(
        ['none', 'high_school', 'grad', 'postgrad'],
        size=n, p=[0.06, 0.44, 0.40, 0.10]
    )
    marital = rng.choice(['single', 'married'], size=n, p=[0.48, 0.52])

    # ---------------- EMPLOYMENT & INCOME ----------------
    employment_type = rng.choice(
        ['salaried', 'self_employed', 'business', 'unemployed'],
        size=n, p=[0.62, 0.23, 0.10, 0.05]
    )

    base_income = rng.normal(35000, 18000, n).clip(6000).astype(int)
    income_volatility = np.where(
        employment_type == 'salaried',
        rng.uniform(0.05, 0.15, n),
        rng.uniform(0.2, 0.6, n)
    )

    monthly_inflow = (base_income * (1 + rng.normal(0, income_volatility))).astype(int).clip(3000)

    # ---------------- CREDIT HISTORY ----------------
    prev_loans, worst_dpd, months_since_default = generate_loan_history(n, rng)
    total_active_loans = prev_loans + rng.poisson(0.5, n)
    total_loan_amount = (total_active_loans * rng.uniform(40000, 250000, n)).astype(int)
    credit_util = np.clip(rng.beta(2.2, 4.5, n) + total_active_loans*0.025, 0, 1)

    # ---------------- BANK TRANSACTIONS ----------------
    avg_balance, salary_credit_count, avg_inflow, avg_outflow, cash_withdrawals, bounced_txns = generate_bank_txn_aggregates(n, rng)

    # ---------------- DEVICE / FRAUD SIGNALS ----------------
    device_age, rooted, apps_installed = generate_device_signals(n, rng)
    phone_change_count = rng.poisson(0.15, n)
    recent_address_change = rng.choice([0, 1], size=n, p=[0.92, 0.08])

    # ---------------- LOAN APPLICATION ----------------
    requested_amount = rng.uniform(20000, 400000, n).astype(int)
    tenure_months = rng.choice([12, 24, 36, 48, 60], size=n, p=[0.18, 0.32, 0.25, 0.15, 0.10])
    purpose = rng.choice(
        ['personal', 'education', 'home', 'vehicle', 'business', 'medical'],
        size=n, p=[0.28, 0.10, 0.22, 0.15, 0.15, 0.10]
    )

    # ---------------- TRUE RISK SCORE ----------------
    score = (
        0.025*(65 - age) +
        0.00004*(45000 - base_income) +
        1.2*credit_util +
        0.035*(worst_dpd/30) +
        0.10*bounced_txns +
        0.04*total_active_loans +
        0.03*(requested_amount/100000) -
        0.25*(salary_credit_count > 0).astype(int) +
        0.05*recent_address_change +
        0.08*rooted
    )

    # Reduced noise (IMPORTANT)
    noise = rng.normal(0, 0.25, n)
    score = score + noise

    # ---------------- PROBABILITY OF DEFAULT ----------------
    p_default = 1/(1 + np.exp(-(score*1.0 - 1.2)))


    # Clip to realistic range
    p_default = np.clip(p_default, 0.01, 0.95)

    default = (rng.rand(n) < p_default).astype(int)

    # ---------------- DATAFRAME ----------------
    df = pd.DataFrame({
        'age': age,
        'gender': gender,
        'education': education,
        'marital': marital,
        'employment_type': employment_type,
        'base_income': base_income,
        'monthly_inflow': monthly_inflow,
        'avg_monthly_balance': avg_balance,
        'salary_credits': salary_credit_count,
        'avg_outflow': avg_outflow,
        'cash_withdrawals': cash_withdrawals,
        'bounced_txns': bounced_txns,
        'prev_loans': prev_loans,
        'total_active_loans': total_active_loans,
        'total_loan_amount': total_loan_amount,
        'credit_util': credit_util,
        'worst_dpd': worst_dpd,
        'months_since_default': months_since_default,
        'device_age_months': device_age,
        'rooted_device': rooted,
        'apps_installed': apps_installed,
        'phone_change_count': phone_change_count,
        'recent_address_change': recent_address_change,
        'requested_amount': requested_amount,
        'tenure_months': tenure_months,
        'purpose': purpose,
        'default': default
    })

    return df


if __name__ == "__main__":
    df = generate_synthetic(12000, seed=42)
    df.to_csv("data/raw/synthetic_rich.csv", index=False)
    print("✅ Saved realistic synthetic credit dataset")
    print("Default rate:", df['default'].mean().round(3))
