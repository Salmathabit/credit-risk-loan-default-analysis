"""
01_generate_data.py
Generates a synthetic multi-table loan dataset (applications, bureau records, previous applications)
with realistic data-quality issues. Default risk depends on income burden, credit score, age,
education, employment and credit history, so the analysis finds meaningful patterns.
"""
import numpy as np, pandas as pd
from pathlib import Path

rng = np.random.default_rng(7)
OUT = Path(__file__).resolve().parent.parent / "data" / "raw"
OUT.mkdir(parents=True, exist_ok=True)
N = 25_000
sig = lambda x: 1 / (1 + np.exp(-x))

educ = rng.choice(["Secondary", "Higher", "Incomplete Higher", "Lower Secondary", "Academic Degree"], N, p=[.62, .24, .07, .05, .02])
inc_type = rng.choice(["Working", "Commercial Associate", "Pensioner", "State Servant", "Student"], N, p=[.50, .23, .19, .07, .01])
age = np.clip(rng.normal(40, 11, N), 21, 68).round().astype(int)
age = np.where(inc_type == "Pensioner", np.clip(age + 15, 55, 75), age)
age = np.where(inc_type == "Student", rng.integers(19, 27, N), age)
income = rng.lognormal(11.85, 0.45, N) * pd.Series(educ).map({"Academic Degree": 1.9, "Higher": 1.4, "Incomplete Higher": 1.05, "Secondary": 1.0, "Lower Secondary": 0.8}).values
income = np.round(income, -2)
contract = rng.choice(["Cash loans", "Revolving loans"], N, p=[.90, .10])
loan = np.round(income * rng.uniform(0.7, 4.8, N), -2)
annuity = np.round(loan * rng.uniform(0.05, 0.11, N), -1)
dti = annuity / income
emp_years = np.round(np.clip(rng.gamma(2.2, 3.0, N), 0, age - 19), 1)
emp_days = np.where(inc_type == "Pensioner", 365243, (emp_years * 365).astype(int))   # known sentinel trap
children = np.clip(rng.poisson(0.5, N), 0, 5)
own_realty = rng.choice(["Y", "N"], N, p=[.68, .32])
own_car = rng.choice(["Y", "N"], N, p=[.34, .66])
family = rng.choice(["Married", "Single", "Civil marriage", "Separated", "Widow"], N, p=[.63, .15, .10, .07, .05])
region = rng.choice(["Greater Cairo", "Alexandria", "Delta", "Upper Egypt", "Canal & Sinai"], N, p=[.34, .14, .28, .18, .06])
score = np.clip(rng.beta(5, 4, N), 0.01, 0.99)
latent = rng.normal(0, 1, N)                                   # unobserved behavior (drives history + default)
app_date = pd.to_datetime("2023-01-01") + pd.to_timedelta(rng.integers(0, 730, N), unit="D")

# ---- history tables ----
cust = np.array([f"C{i:06d}" for i in range(1, N + 1)])
nb = rng.poisson(2.0, N)
bid = np.repeat(np.arange(N), nb)
b_lat = latent[bid]
bureau = pd.DataFrame({
    "bureau_id": np.arange(1, len(bid) + 1),
    "customer_id": cust[bid],
    "credit_type": rng.choice(["Consumer credit", "Credit card", "Car loan", "Mortgage", "Microloan"], len(bid), p=[.55, .25, .1, .05, .05]),
    "credit_status": rng.choice(["Active", "Closed"], len(bid), p=[.4, .6]),
    "days_overdue": np.where(rng.random(len(bid)) < sig(-3.2 + 1.1 * b_lat), rng.integers(1, 120, len(bid)), 0),
    "credit_debt": np.round(rng.lognormal(10.2, 1.0, len(bid)), -1),
})
npv = rng.poisson(1.8, N)
pid = np.repeat(np.arange(N), npv)
p_lat = latent[pid]
u = rng.random(len(pid)); pr = sig(-1.6 + 0.9 * p_lat)
prev = pd.DataFrame({
    "prev_id": np.arange(1, len(pid) + 1),
    "customer_id": cust[pid],
    "prev_contract": rng.choice(["Cash loans", "Consumer loans", "Revolving loans"], len(pid), p=[.3, .6, .1]),
    "prev_status": np.where(u < pr, "Refused", np.where(u < pr + 0.08, "Canceled", "Approved")),
    "prev_amount": np.round(rng.lognormal(10.9, 0.8, len(pid)), -2),
})
# per-customer history signals (true values, used for default)
refused = prev.groupby("customer_id").prev_status.apply(lambda s: (s == "Refused").sum()).reindex(cust, fill_value=0).values
overdue = (bureau.groupby("customer_id").days_overdue.max().reindex(cust, fill_value=0).values > 0).astype(int)

def logit(b0):
    z = (b0 + 4.2 * (dti - 0.35) - 3.3 * (score - 0.5) - 0.022 * (age - 40) - 0.05 * np.minimum(emp_years, 15)
         + pd.Series(educ).map({"Lower Secondary": .55, "Secondary": .25, "Incomplete Higher": .1, "Higher": -.3, "Academic Degree": -.55}).values
         + pd.Series(inc_type).map({"Working": .1, "Commercial Associate": .05, "Pensioner": -.25, "State Servant": -.3, "Student": .35}).values
         + np.where(contract == "Revolving loans", -.3, 0) + np.where(own_realty == "N", .15, 0) + .07 * children
         + .3 * np.minimum(refused, 3) + .7 * overdue + .35 * latent)
    return sig(z)
lo, hi = -8, 2
for _ in range(40):                               # calibrate intercept to ~8.5% default rate
    mid = (lo + hi) / 2
    lo, hi = (mid, hi) if logit(mid).mean() < 0.085 else (lo, mid)
default = (rng.random(N) < logit((lo + hi) / 2)).astype(int)

app = pd.DataFrame({
    "loan_id": [f"L{i:06d}" for i in range(1, N + 1)], "customer_id": cust, "application_date": app_date.strftime("%Y-%m-%d"),
    "contract_type": contract, "gender": rng.choice(["F", "M"], N, p=[.62, .38]), "age": age, "education": educ,
    "income_type": inc_type, "family_status": family, "region": region, "children": children, "own_car": own_car, "own_realty": own_realty,
    "annual_income": income, "loan_amount": loan, "annuity": annuity, "employment_days": emp_days, "credit_score": score.round(3), "default": default})

# ---- inject realistic dirt ----
app.loc[rng.choice(N, int(N * .12), replace=False), "credit_score"] = np.nan
app.loc[rng.choice(N, int(N * .008), replace=False), "annual_income"] = np.nan
app.loc[rng.choice(N, 25, replace=False), "annual_income"] *= 50           # outliers
app.loc[rng.choice(N, 15, replace=False), "age"] = rng.choice([0, 150, 999], 15)  # impossible ages
app.loc[rng.choice(N, int(N * .01), replace=False), "gender"] = "XNA"
idx = rng.choice(N, int(N * .02), replace=False); app.loc[idx, "education"] = app.loc[idx, "education"].str.upper()
app = pd.concat([app, app.sample(int(N * .005), random_state=2)]).sample(frac=1, random_state=3).reset_index(drop=True)

app.to_csv(OUT / "applications_raw.csv", index=False); bureau.to_csv(OUT / "bureau.csv", index=False); prev.to_csv(OUT / "previous_applications.csv", index=False)
print(f"applications={len(app):,} bureau={len(bureau):,} previous={len(prev):,} default_rate={default.mean():.2%}")
