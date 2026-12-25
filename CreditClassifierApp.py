from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier

HERE = Path(__file__).parent

BOUNDS = {"Age": (14, 100), "Annual_Income": (0, 300_000), "Num_Bank_Accounts": (0, 15),
          "Num_Credit_Card": (0, 15), "Interest_Rate": (1, 40), "Num_of_Loan": (0, 10),
          "Num_of_Delayed_Payment": (0, 40), "Num_Credit_Inquiries": (0, 30),
          "Total_EMI_per_month": (0, 3000), "Amount_invested_monthly": (0, 5000),
          "Monthly_Balance": (0, 5000)}
NUMS = list(BOUNDS) + ["Monthly_Inhand_Salary", "Delay_from_due_date", "Outstanding_Debt",
                       "Changed_Credit_Limit", "Credit_Utilization_Ratio"]
STABLE = ["Age", "Annual_Income", "Monthly_Inhand_Salary", "Num_Bank_Accounts",
          "Num_Credit_Card", "Interest_Rate", "Num_of_Loan", "Num_Credit_Inquiries",
          "Outstanding_Debt", "Total_EMI_per_month"]
CATS = ["Occupation", "Credit_Mix", "Payment_of_Min_Amount", "Payment_Behaviour"]
LOANS = ["Auto Loan", "Credit-Builder Loan", "Debt Consolidation Loan", "Home Equity Loan",
         "Mortgage Loan", "Payday Loan", "Personal Loan", "Student Loan", "Not Specified"]
REQUIRED = NUMS + CATS + ["Customer_ID", "Month", "Type_of_Loan", "Credit_History_Age"]
FEATURES = (NUMS + CATS + ["Credit_History_Months", "Debt_to_Income", "EMI_to_Salary"]
            + ["Loan_" + name for name in LOANS])


def clean(raw):
    df = raw.copy().reset_index(drop=True)
    for c in NUMS:
        df[c] = pd.to_numeric(df[c].astype(str).str.strip("_ "), errors="coerce").astype(float)
    for c, (low, high) in BOUNDS.items():
        df.loc[~df[c].between(low, high), c] = np.nan

    age = df["Credit_History_Age"].fillna("").astype(str)
    parts = age.str.extract(r"(\d+) Years and (\d+) Months").astype(float)
    df["Credit_History_Months"] = parts[0] * 12 + parts[1]

    loans = df["Type_of_Loan"].fillna("").astype(str)
    for name in LOANS:
        df["Loan_" + name] = loans.str.count(name)
    for c in CATS:
        df[c] = df[c].replace({"_": np.nan, "_______": np.nan, "!@9#%8": np.nan,
                               "NM": np.nan, "": np.nan})

    group = df["Customer_ID"]
    for c in STABLE:
        median = df.groupby(group)[c].transform("median")
        bad = df[c].isna() | ((df[c] - median).abs() > 0.5 * median.abs() + 2)
        df.loc[bad, c] = median[bad]
    for c in ["Occupation", "Credit_Mix"]:
        known = df.dropna(subset=[c]).groupby("Customer_ID")[c]
        modes = {key: values.mode().iat[0] for key, values in known}
        df[c] = df[c].fillna(group.map(modes))

    month = pd.to_datetime(df["Month"], format="%B", errors="coerce").dt.month
    start = (df["Credit_History_Months"] - month).groupby(group).transform("median")
    df["Credit_History_Months"] = df["Credit_History_Months"].fillna(start + month)

    df["Debt_to_Income"] = df["Outstanding_Debt"] / df["Annual_Income"]
    df["EMI_to_Salary"] = df["Total_EMI_per_month"] / df["Monthly_Inhand_Salary"]
    return df.replace([np.inf, -np.inf], np.nan)


def to_matrix(df, levels):
    X = df[FEATURES].copy()
    for c in CATS:
        X[c] = pd.Categorical(X[c], categories=levels[c]).codes
    return X.astype(float)


@st.cache_resource(show_spinner="Training the model (first run only)...")
def train_model():
    path = HERE / "train.csv"
    if not path.exists():
        path = HERE / "train.zip"
    train = clean(pd.read_csv(path, low_memory=False))
    levels = {c: sorted(train[c].dropna().unique()) for c in CATS}
    model = RandomForestClassifier(n_estimators=60, min_samples_leaf=10,
                                   random_state=42, n_jobs=-1)
    model.fit(to_matrix(train, levels), train["Credit_Score"])
    return model, levels


def predict(raw, model, levels):
    return model.predict(to_matrix(clean(raw), levels))


st.set_page_config(page_title="Credit Score Classifier")
st.title("Credit Score Classifier")

if not ((HERE / "train.csv").exists() or (HERE / "train.zip").exists()):
    st.error("Put train.csv in the same folder as app.py.")
    st.stop()

model, levels = train_model()
single, batch = st.tabs(["One person", "Upload CSV"])

with single:
    with st.form("person"):
        left, right = st.columns(2)
        with left:
            age = st.number_input("Age", 14, 100, 30)
            occupation = st.selectbox("Occupation", levels["Occupation"])
            income = st.number_input("Annual income", 0.0, 300000.0, 40000.0)
            salary = st.number_input("Monthly in-hand salary", 0.0, 25000.0, 3000.0)
            accounts = st.number_input("Bank accounts", 0, 15, 4)
            cards = st.number_input("Credit cards", 0, 15, 5)
            rate = st.number_input("Interest rate (%)", 1, 40, 12)
            loan_types = st.multiselect("Loans", LOANS)
            delay = st.number_input("Days delayed from due date", -10, 90, 15)
            late = st.number_input("Number of delayed payments", 0, 40, 10)
            limit_change = st.number_input("Changed credit limit", -20.0, 50.0, 9.0)
        with right:
            inquiries = st.number_input("Credit inquiries", 0, 30, 4)
            mix = st.selectbox("Credit mix", levels["Credit_Mix"])
            debt = st.number_input("Outstanding debt", 0.0, 10000.0, 1200.0)
            utilization = st.number_input("Credit utilization (%)", 0.0, 100.0, 32.0)
            years = st.number_input("Credit history (years)", 0, 60, 15)
            months = st.number_input("Credit history (extra months)", 0, 11, 0)
            minimum = st.selectbox("Pays only minimum amount", levels["Payment_of_Min_Amount"])
            emi = st.number_input("Total EMI per month", 0.0, 3000.0, 100.0)
            invested = st.number_input("Amount invested monthly", 0.0, 5000.0, 150.0)
            behaviour = st.selectbox("Payment behaviour", levels["Payment_Behaviour"])
            balance = st.number_input("Monthly balance", 0.0, 5000.0, 350.0)
        submitted = st.form_submit_button("Predict")

    if submitted:
        row = pd.DataFrame([{
            "Customer_ID": "single", "Month": "January", "Age": age,
            "Occupation": occupation, "Annual_Income": income,
            "Monthly_Inhand_Salary": salary, "Num_Bank_Accounts": accounts,
            "Num_Credit_Card": cards, "Interest_Rate": rate,
            "Num_of_Loan": len(loan_types), "Type_of_Loan": ", ".join(loan_types),
            "Delay_from_due_date": delay, "Num_of_Delayed_Payment": late,
            "Changed_Credit_Limit": limit_change, "Num_Credit_Inquiries": inquiries,
            "Credit_Mix": mix, "Outstanding_Debt": debt,
            "Credit_Utilization_Ratio": utilization,
            "Credit_History_Age": f"{years} Years and {months} Months",
            "Payment_of_Min_Amount": minimum, "Total_EMI_per_month": emi,
            "Amount_invested_monthly": invested, "Payment_Behaviour": behaviour,
            "Monthly_Balance": balance,
        }])
        st.success(f"Predicted credit score: {predict(row, model, levels)[0]}")

with batch:
    upload = st.file_uploader("CSV with the same columns as test.csv", type="csv")
    if upload is not None:
        data = pd.read_csv(upload, low_memory=False)
        missing = [c for c in REQUIRED if c not in data.columns]
        if missing:
            st.error("Missing columns: " + ", ".join(missing))
        elif data.empty:
            st.error("The file has no rows.")
        else:
            keep = [c for c in ["ID", "Customer_ID", "Month"] if c in data.columns]
            result = data[keep].assign(Credit_Score=predict(data, model, levels))
            st.dataframe(result.head(100))
            st.download_button("Download all predictions", result.to_csv(index=False),
                               "predictions.csv", "text/csv")
