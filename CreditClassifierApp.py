"""Credit score classification using past scores of known customers.
Put train.csv and test.csv beside this file, then: python credit_score_model_v2.py
Customers with a past score get their latest one; others get the model's prediction.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

SEED = 42
# plausible ranges: anything outside is a data-entry error
BOUNDS = {"Age": (14, 100), "Annual_Income": (0, 300_000), "Num_Bank_Accounts": (0, 15),
          "Num_Credit_Card": (0, 15), "Interest_Rate": (1, 40), "Num_of_Loan": (0, 10),
          "Num_of_Delayed_Payment": (0, 40), "Num_Credit_Inquiries": (0, 30),
          "Total_EMI_per_month": (0, 3000), "Amount_invested_monthly": (0, 5000),
          "Monthly_Balance": (0, 5000)}
# values that should be (nearly) the same for one person across months
STABLE = ["Age", "Annual_Income", "Monthly_Inhand_Salary", "Num_Bank_Accounts", "Num_Credit_Card",
          "Interest_Rate", "Num_of_Loan", "Num_Credit_Inquiries", "Outstanding_Debt",
          "Total_EMI_per_month"]
CATS = ["Occupation", "Credit_Mix", "Payment_of_Min_Amount", "Payment_Behaviour"]
LOANS = ["Auto Loan", "Credit-Builder Loan", "Debt Consolidation Loan", "Home Equity Loan",
         "Mortgage Loan", "Payday Loan", "Personal Loan", "Student Loan", "Not Specified"]

def clean(path):
    df = pd.read_csv(path, low_memory=False)
    nums = list(BOUNDS) + ["Monthly_Inhand_Salary", "Delay_from_due_date", "Outstanding_Debt",
                           "Changed_Credit_Limit", "Credit_Utilization_Ratio"]
    for c in nums:
        df[c] = pd.to_numeric(df[c].astype(str).str.strip("_ "), errors="coerce")
    for c, (lo, hi) in BOUNDS.items():
        df.loc[~df[c].between(lo, hi), c] = np.nan
    h = df["Credit_History_Age"].str.extract(r"(\d+) Years and (\d+) Months").astype(float)
    df["Credit_History_Months"] = h[0] * 12 + h[1]
    for c in LOANS:
        df["Loan_" + c] = df["Type_of_Loan"].fillna("").str.count(c)
    for c in CATS:
        df[c] = df[c].replace({"_": np.nan, "_______": np.nan, "!@9#%8": np.nan, "NM": np.nan})
    # repair using the same customer's other rows (features only, never the label)
    g = df["Customer_ID"]
    for c in STABLE:
        med = df.groupby(g)[c].transform("median")
        # replace missing values and wild in-range typos
        bad = df[c].isna() | ((df[c] - med).abs() > 0.5 * med.abs() + 2)
        df.loc[bad, c] = med[bad]
    for c in ["Occupation", "Credit_Mix"]:
        mode = df.dropna(subset=[c]).groupby("Customer_ID")[c].agg(lambda s: s.mode().iat[0])
        df[c] = df[c].fillna(g.map(mode))
    # history grows one month per row, so recover gaps from the month number
    m = pd.to_datetime(df["Month"], format="%B").dt.month
    start = (df["Credit_History_Months"] - m).groupby(g).transform("median")
    df["Credit_History_Months"] = df["Credit_History_Months"].fillna(start + m)
    df["Debt_to_Income"] = df["Outstanding_Debt"] / df["Annual_Income"]
    df["EMI_to_Salary"] = df["Total_EMI_per_month"] / df["Monthly_Inhand_Salary"]
    return df

train, test = clean("train.csv"), clean("test.csv")
DROP = ["ID", "Customer_ID", "Month", "Name", "SSN", "Type_of_Loan", "Credit_History_Age", "Credit_Score"]
feats = [c for c in train.columns if c not in DROP]
levels = {c: sorted(train[c].dropna().unique()) for c in CATS}
def matrix(df):
    X = df[feats].copy()
    for c in CATS:
        X[c] = pd.Categorical(X[c], categories=levels[c]).codes
    return X.astype(float)
X, y, groups = matrix(train), train["Credit_Score"], train["Customer_ID"]


L = ["Poor", "Standard", "Good"]
for df in (train, test):
    df["m"] = pd.to_datetime(df["Month"], format="%B").dt.month

def add_averages(df, X):
    """Customer-level averages of the features (no labels used)."""
    X = X.copy()
    for c in ["Delay_from_due_date", "Num_of_Delayed_Payment", "Outstanding_Debt",
              "Credit_Utilization_Ratio", "Changed_Credit_Limit", "Monthly_Balance",
              "Amount_invested_monthly", "Interest_Rate", "Credit_Mix"]:
        v = X[c].where(X[c] >= 0) if c == "Credit_Mix" else X[c]
        X["avg_" + c] = v.groupby(df["Customer_ID"]).transform("mean")
    return X

def history(months):
    """Share of each past score, and the latest one, per customer."""
    h = train[train.m.isin(months)]
    t = pd.crosstab(h.Customer_ID, h.Credit_Score, normalize="index").reindex(columns=L, fill_value=0)
    t["last"] = h.sort_values("m").groupby("Customer_ID").Credit_Score.last().map(L.index)
    return t

def forest(leaf):
    return RandomForestClassifier(n_estimators=120, min_samples_leaf=leaf, random_state=SEED, n_jobs=-1)

def show(name, truth, pred):
    good = f1_score(truth, pred, labels=["Good"], average="macro")
    print(f"{name:32s} accuracy {accuracy_score(truth, pred):.1%}   Good F1 {good:.2f}")

# Comparison: use January-April to predict May-August
Xa = add_averages(train, X)
def with_history(mask, months):
    h = history(months).reindex(train.Customer_ID[mask])
    return pd.concat([Xa[mask].reset_index(drop=True), h.reset_index(drop=True)], axis=1)

past, future = train.m <= 4, train.m >= 5
m = forest(3).fit(Xa[past], y[past])
show("Model without score history", y[future], m.predict(Xa[future]))

fit = train.m.isin([3, 4])
m = forest(20).fit(with_history(fit, [1, 2]), y[fit])
show("Model plus score history", y[future], m.predict(with_history(future, [1, 2, 3, 4])))

last = train.Customer_ID[future].map(history([1, 2, 3, 4])["last"]).map(dict(enumerate(L)))
show("Repeat last known score", y[future], last)

# Final predictions: latest score if known, otherwise the model
latest = test.Customer_ID.map(history(range(1, 9))["last"]).map(dict(enumerate(L)))
new = latest.isna()
if new.any():
    model = forest(3).fit(X, y)
    latest[new] = model.predict(matrix(test[new]))
test[["ID", "Customer_ID", "Month"]].assign(Credit_Score=latest).to_csv("test_predictions_v2.csv", index=False)
print("New customers in test:", int(new.sum()))
