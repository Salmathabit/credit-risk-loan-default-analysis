# 💳 Credit Risk & Loan Default Analysis (Python & SQL)

An in-depth credit risk analysis that investigates **loan default patterns** and **borrower financial characteristics**. It combines a multi-table loan dataset (applications, credit bureau records, previous applications), compares default rates across customer segments, ranks the financial indicators linked to repayment difficulty, and presents the results in an **interactive credit portfolio dashboard**.

> **Note:** The dataset is **synthetic**, generated with Python to mimic a real multi-table lending dataset, including data-quality issues. No real customer data is used.

## 🎯 Business Questions
1. What is the portfolio default rate, and how much exposure is at risk?
2. Which customer segments (education, income type, age, region, contract type) default the most?
3. Which financial indicators best separate good borrowers from risky ones?
4. How much does credit history (bureau overdue days, previous refusals) add to the picture?
5. Is default risk changing over time?

## 🛠️ Tools
| Stage | Tools |
|---|---|
| Data generation & cleaning | Python (pandas, numpy) |
| Analysis & visualization | Python (matplotlib), Information Value (IV) ranking |
| Querying (multi-table joins) | SQL (CTEs, window functions: NTILE, RANK, LAG) |


## 📁 Project Structure
```
├── python/
│   ├── 01_generate_data.py        # builds 3 related tables (applications, bureau, previous applications)
│   └── 02_clean_and_analyze.py    # cleaning, feature engineering, segment analysis, IV ranking, SQLite DB
├── sql/credit_risk_analysis.sql   # 13 queries incl. multi-table joins and risk watchlist

```

## ▶️ How to Run
```bash
pip install pandas numpy matplotlib
python python/01_generate_data.py
python python/02_clean_and_analyze.py
```
This creates the raw tables, the cleaned master table, the charts, and `data/credit_risk.db`. Then run the queries in `sql/credit_risk_analysis.sql` on that database (for example with DB Browser for SQLite).

## 🗂️ Data Model
| Table | Grain | Key fields |
|---|---|---|
| `applications` (cleaned into `loans`) | one row per loan application | loan_id, customer_id, income, loan amount, annuity, credit score, education, income type, **default (target)** |
| `bureau` | one row per external credit record | customer_id, credit type, status, days overdue, debt |
| `previous_applications` | one row per earlier application | customer_id, status (Approved / Refused / Canceled), amount |

Bureau and previous-application history are aggregated per customer and joined to each loan (number of refusals, worst overdue days, active credits, total debt).

## 🧹 Data Cleaning (25,125 → 25,000 applications)
| Issue | Action | Rows |
|---|---|---|
| Duplicate applications | Removed | 125 |
| Sentinel employment value (365243 days, pensioners) | Converted to missing | 4,746 |
| Missing credit score | Kept and flagged as its own "Missing" band | 3,000 |
| Missing annual income | Imputed (median by income type + education) | 200 |
| Extreme income outliers | Capped | 24 |
| Impossible ages (0, 150, 999) | Imputed with median | 15 |
| Gender "XNA" | Relabeled "Unknown" | 250 |
| Inconsistent education casing | Standardized | all rows |

## 🔍 Key Findings
- The portfolio default rate is **8.7%**, and defaulted loans represent about **9.8%** of total exposure.
- **Credit history is the strongest warning sign:** borrowers with 3+ previously refused loans default at about **22%** versus about 7% for those with none; borrowers with 30+ overdue days in the bureau default at about **18%**.
- **Credit score:** loans scored below 0.3 default at about **18.6%**, versus about **4.5%** for scores above 0.7.
- **Debt burden:** default rises from about 6% when the annual installment is under 20% of income to about **14.5%** when it is 35-50%.
- **Segments:** young borrowers (18-25) default at about 14.5%, lower-secondary-educated borrowers at about 12%, and students are the riskiest income type.
- **Combined profile:** borrowers aged 26-35 with a score of 0.3-0.5 and an installment burden of 35-50% default at about **26%**.
- **Information Value ranking:** credit score, debt-to-income, previous refusals, and bureau overdue days are the most predictive indicators; region, gender, and contract type add almost nothing.

## 💡 Recommendations
- Add stricter review rules for applicants with multiple previous refusals, 30+ overdue days, or an installment above 35% of income.
- Use credit score bands with different approval limits instead of one cut-off.
- Apply tighter limits to young and low-score borrowers, and monitor quarterly default rates against the portfolio average.
- Keep region and gender out of risk rules; they show no predictive value in this data.


## 👩‍💻 Author
**Salma Mohsen Thabit**, Computer Science Master's student, Data Analysis
[LinkedIn](https://linkedin.com/in/salma-thabit-45aa88239)
