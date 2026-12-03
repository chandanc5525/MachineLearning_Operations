"""Datasets used in the bootcamp.

Most labs use datasets bundled with scikit-learn, so nothing has to be
downloaded in class. Three business datasets are generated here with a fixed
seed, so every learner gets exactly the same rows:

* churn      - telecom customers, target `churned` (Days 12, 19, 26-30)
* customers  - mall customers for segmentation (Day 13)
* sms        - a small labelled SMS set for spam filtering (Day 7)
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"

CHURN_NUMERIC = ["tenure_months", "monthly_charges", "support_calls", "senior_citizen"]
CHURN_CATEGORICAL = ["contract", "internet_service", "payment_method", "paperless_billing"]
CHURN_TARGET = "churned"


def make_churn(n: int = 4000, seed: int = 42) -> pd.DataFrame:
    """Synthetic but realistic telecom churn data.

    The churn probability is driven by a known logistic formula, which is
    handy in class: we can check whether a model recovers the real drivers.
    """
    rng = np.random.default_rng(seed)
    contract = rng.choice(["month-to-month", "one-year", "two-year"], n, p=[0.55, 0.25, 0.20])
    internet = rng.choice(["fiber", "dsl", "none"], n, p=[0.45, 0.35, 0.20])
    payment = rng.choice(
        ["electronic-check", "credit-card", "bank-transfer", "mailed-check"], n, p=[0.35, 0.22, 0.22, 0.21]
    )
    paperless = rng.choice(["yes", "no"], n, p=[0.6, 0.4])
    senior = rng.binomial(1, 0.16, n)

    tenure = np.where(
        contract == "month-to-month", rng.gamma(1.6, 9, n), rng.gamma(4.0, 10, n)
    ).clip(1, 72).round()
    base_charge = np.select([internet == "fiber", internet == "dsl"], [80, 55], default=25)
    monthly = (base_charge + rng.normal(0, 12, n)).clip(18, 120).round(2)
    support_calls = rng.poisson(1.2 + 0.8 * (internet == "fiber"), n)

    logit = (
        -1.6
        - 0.045 * tenure
        + 0.018 * (monthly - 60)
        + 1.25 * (contract == "month-to-month")
        - 0.9 * (contract == "two-year")
        + 0.55 * (payment == "electronic-check")
        + 0.38 * support_calls
        + 0.35 * (internet == "fiber")
        + 0.30 * senior
        + 0.15 * (paperless == "yes")
    )
    p = 1 / (1 + np.exp(-logit))
    churned = rng.binomial(1, p)

    return pd.DataFrame({
        "customer_id": [f"C{100000 + i}" for i in range(n)],
        "tenure_months": tenure.astype(int),
        "monthly_charges": monthly,
        "support_calls": support_calls,
        "senior_citizen": senior,
        "contract": contract,
        "internet_service": internet,
        "payment_method": payment,
        "paperless_billing": paperless,
        CHURN_TARGET: churned,
    })


def load_churn() -> pd.DataFrame:
    """Read data/churn.csv, creating it the first time."""
    path = DATA_DIR / "churn.csv"
    if not path.exists():
        DATA_DIR.mkdir(exist_ok=True)
        make_churn().to_csv(path, index=False)
    return pd.read_csv(path)


def make_customers(n: int = 600, seed: int = 7) -> pd.DataFrame:
    """Mall customers with five hidden segments (income vs spending score)."""
    rng = np.random.default_rng(seed)
    centres = np.array([[25, 20], [25, 80], [55, 50], [90, 18], [90, 82]])  # income (k), score
    sizes = rng.multinomial(n, [0.15, 0.15, 0.35, 0.17, 0.18])
    rows = []
    for (income, score), size in zip(centres, sizes):
        pts = rng.normal([income, score], [7, 8], size=(size, 2))
        rows.append(pts)
    X = np.vstack(rows).clip([12, 1], [140, 99])
    age = rng.integers(18, 70, n)
    return pd.DataFrame({
        "customer_id": np.arange(1, n + 1),
        "age": age,
        "annual_income_k": X[:, 0].round(1),
        "spending_score": X[:, 1].round().astype(int),
    }).sample(frac=1, random_state=seed).reset_index(drop=True)


def load_customers() -> pd.DataFrame:
    path = DATA_DIR / "mall_customers.csv"
    if not path.exists():
        DATA_DIR.mkdir(exist_ok=True)
        make_customers().to_csv(path, index=False)
    return pd.read_csv(path)


_SPAM = [
    "WINNER! You have won a 1000 cash prize. Call now to claim",
    "Free entry in a weekly contest. Text WIN to 80086 now",
    "URGENT your account is suspended, verify at this link today",
    "Congratulations you are selected for a free holiday, reply YES",
    "Claim your free mobile upgrade now, limited offer, call 0800",
    "You won a lottery prize of 5 lakh, send your bank details",
    "Get cheap loans approved instantly, no documents, click here",
    "Exclusive deal: 70 percent off, offer ends tonight, buy now",
    "Your number won our prize draw, call now to collect cash",
    "Free ringtones and wallpapers, text GO to 89555",
    "Last chance! Claim your reward points before midnight",
    "Earn 50000 per week from home, no experience needed, join now",
    "You have a pending refund, click the link to claim money",
    "Hot singles near you, reply now for free chat",
    "Lowest price guaranteed, order now and win a free gift",
    "Act now: your credit card prize is waiting, call this number",
    "Free trial! Win an iPhone, text CLAIM to 87121",
    "Cash bonus credited, verify now to withdraw your prize",
    "Limited offer, free voucher for you, claim at the link now",
    "Congratulations winner, collect your free cash reward today",
]
_HAM = [
    "Are we still meeting for lunch at one?",
    "Can you send me the report before the review call",
    "I will be late today, stuck in traffic near the station",
    "Happy birthday! Have a great day with the family",
    "Please check the attached invoice and confirm",
    "Mom says dinner is at eight, do not be late",
    "The class is moved to room 204 tomorrow morning",
    "Did you finish the assignment for the data science batch",
    "Call me when you reach home",
    "Thanks for your help with the presentation yesterday",
    "Let us catch up this weekend over coffee",
    "The meeting notes are on the shared drive",
    "Can you pick up milk and bread on the way back",
    "Your train ticket is confirmed for Friday",
    "I have pushed the code, please review the pull request",
    "Good luck for the interview tomorrow",
    "We are planning a trip to Lonavala next month, join us",
    "The doctor appointment is at five thirty",
    "Okay, see you at the office then",
    "Send me the slides when you get a chance",
    "Running ten minutes late, start without me",
    "Is the project deadline still on Monday",
    "Lunch was great, thanks for the treat",
    "Please share the updated budget sheet",
    "I reached safely, will call you later",
]


def load_sms() -> pd.DataFrame:
    """45 short messages labelled spam (1) or ham (0)."""
    df = pd.DataFrame({
        "text": _SPAM + _HAM,
        "label": [1] * len(_SPAM) + [0] * len(_HAM),
    })
    return df.sample(frac=1, random_state=0).reset_index(drop=True)
