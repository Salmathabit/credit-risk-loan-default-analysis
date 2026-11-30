"""
02_clean_and_analyze.py
1) Clean applications  2) Join bureau + previous-application history (multi-table features)
3) Default rate by segment  4) Rank financial indicators with Information Value (IV)
5) Save charts, a master table and a SQLite database for the SQL queries.
"""
import sqlite3
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RAW, CLEAN, CHARTS = ROOT / "data" / "raw", ROOT / "data" / "clean", ROOT / "charts"
CLEAN.mkdir(parents=True, exist_ok=True); CHARTS.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False})
COLOR, RED = "#1F4E79", "#C00000"

app = pd.read_csv(RAW / "applications_raw.csv", parse_dates=["application_date"])
bureau = pd.read_csv(RAW / "bureau.csv")
prev = pd.read_csv(RAW / "previous_applications.csv")
print(f"Raw applications: {len(app):,}")

# ------------------------------------------------------------------ CLEANING
log = []
n = len(app); app = app.drop_duplicates(subset="loan_id"); log.append(("Removed duplicate applications", n - len(app)))
app["education"] = app["education"].str.title(); log.append(("Standardized education text", "all rows"))
bad = ~app["age"].between(18, 80); log.append(("Impossible ages set to missing, imputed with median", int(bad.sum())))
app.loc[bad, "age"] = np.nan; app["age"] = app["age"].fillna(app["age"].median()).astype(int)
x = (app["gender"] == "XNA").sum(); app["gender"] = app["gender"].replace("XNA", "Unknown"); log.append(("Gender 'XNA' relabeled Unknown", int(x)))
s = (app["employment_days"] == 365243).sum(); app["employment_years"] = np.where(app["employment_days"] == 365243, np.nan, app["employment_days"] / 365)
log.append(("Sentinel employment value 365243 -> missing (pensioners)", int(s)))
m = app["annual_income"].isna().sum()
app["annual_income"] = app["annual_income"].fillna(app.groupby(["income_type", "education"])["annual_income"].transform("median")).fillna(app["annual_income"].median())
log.append(("Missing income imputed (median by income type + education)", int(m)))
cap = app["annual_income"].quantile(0.999); o = (app["annual_income"] > cap * 3).sum()
app.loc[app["annual_income"] > cap * 3, "annual_income"] = cap; log.append(("Extreme income outliers capped", int(o)))
log.append(("Missing credit score kept and flagged as 'Missing' band", int(app["credit_score"].isna().sum())))
print("\n--- Cleaning log ---"); [print(f"{k}: {v}") for k, v in log]
pd.DataFrame(log, columns=["step", "rows_affected"]).to_csv(CLEAN / "cleaning_log.csv", index=False)

# ------------------------------------------------------------ MULTI-TABLE FEATURES
b = bureau.groupby("customer_id").agg(bureau_loans=("bureau_id", "count"), bureau_active=("credit_status", lambda s: (s == "Active").sum()),
                                      max_days_overdue=("days_overdue", "max"), total_bureau_debt=("credit_debt", "sum")).reset_index()
p = prev.groupby("customer_id").agg(prev_apps=("prev_id", "count"), prev_refused=("prev_status", lambda s: (s == "Refused").sum()),
                                    prev_approved=("prev_status", lambda s: (s == "Approved").sum())).reset_index()
df = app.merge(b, on="customer_id", how="left").merge(p, on="customer_id", how="left")
for c in ["bureau_loans", "bureau_active", "max_days_overdue", "total_bureau_debt", "prev_apps", "prev_refused", "prev_approved"]:
    df[c] = df[c].fillna(0)
df["dti"] = df["annuity"] / df["annual_income"]
df["loan_to_income"] = df["loan_amount"] / df["annual_income"]
df["age_band"] = pd.cut(df["age"], [17, 25, 35, 45, 55, 100], labels=["18-25", "26-35", "36-45", "46-55", "56+"]).astype(str)
df["score_band"] = pd.cut(df["credit_score"], [0, .3, .5, .7, 1], labels=["<0.3 (Poor)", "0.3-0.5", "0.5-0.7", ">0.7 (Good)"]).astype(str).replace("nan", "Missing")
df["dti_band"] = pd.cut(df["dti"], [0, .2, .35, .5, 5], labels=["<20%", "20-35%", "35-50%", ">50%"]).astype(str)
df["refusal_band"] = pd.cut(df["prev_refused"], [-1, 0, 1, 2, 99], labels=["0", "1", "2", "3+"]).astype(str)
df["overdue_band"] = pd.cut(df["max_days_overdue"], [-1, 0, 30, 999], labels=["None", "1-30 days", "30+ days"]).astype(str)
for _c in ["age_band", "score_band", "dti_band", "refusal_band", "overdue_band"]:
    df[_c] = df[_c].fillna("Missing")          # pandas keeps NaN in astype(str); label it explicitly
df["loan_month"] = df["application_date"].dt.to_period("M").astype(str)
df["quarter"] = df["application_date"].dt.to_period("Q").astype(str)
df["defaulted_amount"] = df["loan_amount"] * df["default"]
print(f"Clean applications: {len(df):,}  | default rate: {df['default'].mean():.2%}\n")

# ------------------------------------------------------------ DEFAULT RATE BY SEGMENT
kpis = {"loans": len(df), "default_rate_pct": round(df["default"].mean() * 100, 2), "total_exposure_m": round(df["loan_amount"].sum() / 1e6, 1),
        "defaulted_exposure_m": round(df["defaulted_amount"].sum() / 1e6, 1), "avg_loan": round(df["loan_amount"].mean())}
print("--- KPIs ---", kpis)
segs = ["education", "income_type", "contract_type", "region", "family_status", "gender", "age_band", "score_band", "dti_band", "refusal_band", "overdue_band", "own_realty"]
rows = []
for sname in segs:
    g = df.groupby(sname).agg(loans=("loan_id", "count"), defaults=("default", "sum"), exposure=("loan_amount", "sum")).reset_index().rename(columns={sname: "segment_value"})
    g.insert(0, "segment", sname); g["default_rate_pct"] = g["defaults"] / g["loans"] * 100; rows.append(g)
seg = pd.concat(rows); seg["default_rate_pct"] = seg["default_rate_pct"].round(2)
seg.to_csv(CLEAN / "default_by_segment.csv", index=False)
print("\n--- Highest-risk segments (min 300 loans) ---")
print(seg[seg.loans >= 300].sort_values("default_rate_pct", ascending=False).head(8).to_string(index=False))


def barplot(col, title, order=None, fname=None):
    g = df.groupby(col)["default"].agg(["mean", "count"]).mul([100, 1]); g = g.reindex(order) if order else g.sort_values("mean")
    fig, ax = plt.subplots(figsize=(7, 3.8)); ax.bar(g.index, g["mean"], color=[RED if v > df["default"].mean() * 100 else COLOR for v in g["mean"]])
    ax.axhline(df["default"].mean() * 100, color="grey", ls="--", lw=1); ax.set_title(title); ax.set_ylabel("Default rate (%)")
    plt.xticks(rotation=25, ha="right"); plt.tight_layout(); plt.savefig(CHARTS / fname); plt.close()


barplot("education", "Default Rate by Education (dashed = portfolio average)", fname="01_default_by_education.png")
barplot("income_type", "Default Rate by Income Type", fname="02_default_by_income_type.png")
barplot("age_band", "Default Rate by Age Group", ["18-25", "26-35", "36-45", "46-55", "56+"], "03_default_by_age.png")
barplot("score_band", "Default Rate by Credit Score Band", ["<0.3 (Poor)", "0.3-0.5", "0.5-0.7", ">0.7 (Good)", "Missing"], "04_default_by_score.png")
barplot("dti_band", "Default Rate by Debt-to-Income (annuity / income)", ["<20%", "20-35%", "35-50%", ">50%"], "05_default_by_dti.png")
barplot("refusal_band", "Default Rate by Number of Previously Refused Loans", ["0", "1", "2", "3+"], "06_default_by_refusals.png")
barplot("overdue_band", "Default Rate by Worst Bureau Overdue", ["None", "1-30 days", "30+ days"], "07_default_by_overdue.png")

# ------------------------------------------------------------ INFORMATION VALUE
def iv(series, y, bins=5):
    s = series.copy()
    if pd.api.types.is_numeric_dtype(s) and s.nunique() > 8:
        s = pd.qcut(s, bins, duplicates="drop").astype(str).where(s.notna(), "Missing")
    s = s.astype(str)
    t = pd.crosstab(s, y) + 0.5
    good, bad = t[0] / t[0].sum(), t[1] / t[1].sum()
    return float(((good - bad) * np.log(good / bad)).sum())


feats = {"Credit score": "credit_score", "Debt-to-income": "dti", "Loan-to-income": "loan_to_income", "Worst bureau overdue": "overdue_band",
         "Previous refusals": "prev_refused", "Education": "education", "Age": "age", "Employment years": "employment_years", "Income type": "income_type",
         "Annual income": "annual_income", "Bureau debt": "total_bureau_debt", "Bureau active loans": "bureau_active", "Own realty": "own_realty", "Region": "region", "Gender": "gender", "Contract type": "contract_type"}
ivt = pd.DataFrame([(k, iv(df[v], df["default"])) for k, v in feats.items()], columns=["indicator", "information_value"]).sort_values("information_value", ascending=False)
ivt["strength"] = pd.cut(ivt["information_value"], [-1, .02, .1, .3, 99], labels=["Useless", "Weak", "Medium", "Strong"]).astype(str)
ivt.round(3).to_csv(CLEAN / "information_value.csv", index=False)
print("\n--- Information Value ranking ---"); print(ivt.round(3).to_string(index=False))
fig, ax = plt.subplots(figsize=(7, 5)); v = ivt.sort_values("information_value")
ax.barh(v["indicator"], v["information_value"], color=COLOR); ax.set_title("Predictive Strength of Indicators (Information Value)")
plt.tight_layout(); plt.savefig(CHARTS / "08_information_value.png"); plt.close()

# quarterly trend
q = df.groupby("quarter").agg(loans=("loan_id", "count"), default_rate=("default", "mean")); q["default_rate"] *= 100
fig, ax = plt.subplots(figsize=(7, 3.6)); ax.plot(q.index, q["default_rate"], marker="o", color=COLOR); ax.set_title("Default Rate by Application Quarter (%)")
plt.xticks(rotation=25); plt.tight_layout(); plt.savefig(CHARTS / "09_default_trend.png"); plt.close()

# ------------------------------------------------------------ SAVE
df.assign(application_date=df["application_date"].dt.strftime("%Y-%m-%d")).to_csv(CLEAN / "loans_master.csv", index=False)
pd.DataFrame([kpis]).to_csv(CLEAN / "kpis.csv", index=False)
db = ROOT / "data" / "credit_risk.db"; db.unlink(missing_ok=True); con = sqlite3.connect(db)
df.assign(application_date=df["application_date"].dt.strftime("%Y-%m-%d")).to_sql("loans", con, index=False)
bureau.to_sql("bureau", con, index=False); prev.to_sql("previous_applications", con, index=False)
for ix in ["loans(customer_id)", "bureau(customer_id)", "previous_applications(customer_id)"]:
    con.execute(f"CREATE INDEX idx_{ix.split('(')[0]} ON {ix}")
con.commit(); con.close(); print("\nDone.")
