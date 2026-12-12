"""
AttritionGuard: an AI early-warning tool for employee attrition (HRMS620 prototype)

Model: tuned Gradient Boosting, the best model from the ML end-term project (Notebook 2).
Data: synthetic Indian IT services workforce (Notebook 1). No real employee data is used.

Run locally:   streamlit run app.py
"""
from datetime import datetime

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# ---------------------------------------------------------------- settings
TRAIN_FILE = "synthetic_attrition_indian_it.csv"   # labelled history (from Notebook 1)
DEMO_FILE = "current_employees.csv"                 # current workforce to score (no labels)
TARGET, ID_COL = "Attrition", "EmployeeID"
PROTECTED = ["Gender"]                              # never a model input
SEED = 42
DEFAULT_THRESHOLD = 0.25                            # F1-maximising cut-off chosen on training data

st.set_page_config(page_title="AttritionGuard", page_icon="🛡️", layout="wide")


# ---------------------------------------------------------------- model (same pipeline as Notebook 2)
def add_features(frame):
    f = frame.copy()
    f["TenureShare"] = f["YearsAtCompany"] / (f["TotalExperience"] + 1)
    f["JobHopRate"] = f["NumPrevCompanies"] / (f["TotalExperience"] + 1)
    f["PromotionGap"] = f["YearsSinceLastPromotion"] / (f["YearsAtCompany"] + 1)
    f["SatisfactionMean"] = f[["JobSatisfaction", "ManagerRelationship", "WorkLifeBalance",
                               "CareerGrowthSatisfaction"]].mean(axis=1)
    f["LongHours"] = (f["AvgWeeklyHours"] > 50).astype(int)
    return f


def prepare(df):
    X = df.drop(columns=[c for c in [TARGET] + PROTECTED if c in df.columns])
    if ID_COL in X.columns:
        X = X.set_index(ID_COL)
    return X


@st.cache_resource(show_spinner="Training the model on the synthetic history…")
def train_model():
    df = pd.read_csv(TRAIN_FILE)
    y = (df[TARGET] == "Yes").astype(int).values
    X = prepare(df)
    num_cols = add_features(X).select_dtypes("number").columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]
    prep = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), num_cols),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
    ])
    model = Pipeline([
        ("fe", FunctionTransformer(add_features)),
        ("prep", prep),
        ("gb", GradientBoostingClassifier(learning_rate=0.02, n_estimators=400, max_depth=2,
                                          min_samples_leaf=1, subsample=0.8, random_state=SEED)),
    ])
    idx = np.arange(len(df))
    tr, te = train_test_split(idx, test_size=0.30, stratify=y, random_state=SEED)
    model.fit(X.iloc[tr], y[tr])
    test = df.iloc[te].copy()
    test["Risk"] = model.predict_proba(X.iloc[te])[:, 1]
    test["Left"] = y[te]
    reference = X.iloc[tr].median(numeric_only=True)        # "typical employee" values
    return model, test, reference, X.columns.tolist()


model, test_df, REF, FEATURES = train_model()

# Levers HR can act on, with a "healthy" reference value and the retention action to suggest
LEVERS = {
    "JobSatisfaction": ("Job satisfaction", 4, "Stay interview to understand role fit and day-to-day frustrations"),
    "CareerGrowthSatisfaction": ("Career-growth satisfaction", 4, "Discuss a clear promotion path or an internal move"),
    "ManagerRelationship": ("Manager relationship", 4, "HRBP check-in; manager coaching or a change of reporting line"),
    "WorkLifeBalance": ("Work-life balance", 4, "Review workload; offer hybrid or flexible hours"),
    "AvgWeeklyHours": ("Weekly hours", 45, "Rebalance project load to bring hours under 50"),
    "LastHikePct": ("Last pay rise (%)", 10, "Review pay in the next cycle"),
    "CompaRatio": ("Pay vs market (compa-ratio)", 1.0, "Correct pay that is below market band"),
    "YearsSinceLastPromotion": ("Years since promotion", 1, "Assess promotion readiness"),
    "TrainingHoursLastYear": ("Training hours last year", 36, "Enrol in a certification / reskilling program"),
    "OnBench": ("On bench", "No", "Redeploy to a project or reskill within 30 days"),
    "WorkMode": ("Work mode", "Hybrid", "Offer a hybrid arrangement"),
}


def score(X):
    return model.predict_proba(X)[:, 1]


def band(p, thr):
    return np.where(p >= thr, "High", np.where(p >= thr / 2, "Watch", "Low"))


def explain(row):
    """What-if attribution: how much the risk falls if one lever moves to a healthy value."""
    base = score(row)[0]
    out = []
    for col, (label, healthy, action) in LEVERS.items():
        current = row.iloc[0][col]
        if pd.isna(current) or current == healthy:
            continue
        if isinstance(healthy, (int, float)):
            better = (current < healthy) if col not in ("AvgWeeklyHours", "YearsSinceLastPromotion") else (current > healthy)
            if not better:
                continue
        alt_row = row.copy()
        alt_row[col] = healthy
        drop = base - score(alt_row)[0]
        if drop > 0.005:
            out.append({"Factor": label, "Current": current, "If changed to": healthy,
                        "Risk reduction (pts)": round(drop * 100, 1), "Suggested action": action})
    return base, pd.DataFrame(out).sort_values("Risk reduction (pts)", ascending=False) if out else pd.DataFrame()


# ---------------------------------------------------------------- sidebar
st.sidebar.title("🛡️ AttritionGuard")
st.sidebar.caption("AI early-warning tool for voluntary attrition · prototype on synthetic data")
source = st.sidebar.radio("Employees to score", ["Demo workforce (400 synthetic employees)", "Upload a CSV"])
if source.startswith("Upload"):
    up = st.sidebar.file_uploader("CSV with the same columns as the demo file", type="csv")
    if up is None:
        st.info("Upload a CSV to start, or switch to the demo workforce.")
        st.stop()
    raw = pd.read_csv(up)
else:
    raw = pd.read_csv(DEMO_FILE)

missing = [c for c in FEATURES if c not in raw.columns]
if missing:
    st.error(f"The file is missing these columns: {', '.join(missing)}")
    st.stop()

threshold = st.sidebar.slider("Risk threshold for a 'High' flag", 0.05, 0.60, DEFAULT_THRESHOLD, 0.01,
                              help="0.25 maximised F1 on training data. Lower = catch more leavers, contact more staff.")
st.sidebar.markdown("**Cost assumptions** (used in the Model tab)")
repl_pct = st.sidebar.slider("Replacement cost, % of annual CTC", 50, 200, 50, 10)
action_cost = st.sidebar.number_input("Cost of one retention action (₹)", 0, 500000, 50000, 5000)
success = st.sidebar.slider("Share of flagged leavers retained", 0.1, 0.9, 0.5, 0.05)
st.sidebar.divider()
st.sidebar.caption("Gender is never used by the model. Scores are advisory: every flag is reviewed by an HRBP.")

X_new = prepare(raw)[FEATURES]
scored = raw.set_index(ID_COL).copy() if ID_COL in raw.columns else raw.copy()
scored["Risk %"] = (score(X_new) * 100).round(1)
scored["Band"] = band(scored["Risk %"] / 100, threshold)
scored = scored.sort_values("Risk %", ascending=False)

if "audit" not in st.session_state:
    st.session_state.audit = []

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["📊 Risk dashboard", "👤 Employee view & what-if", "✅ HR review", "📈 Model & fairness", "ℹ️ About & governance"])

# ---------------------------------------------------------------- 1. dashboard
with tab1:
    n, hi = len(scored), int((scored.Band == "High").sum())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Employees scored", n)
    c2.metric("High risk", hi, f"{hi / n:.0%} of workforce", delta_color="off")
    c3.metric("Watch list", int((scored.Band == "Watch").sum()))
    c4.metric("Average risk", f"{scored['Risk %'].mean():.1f}%")

    left, right = st.columns(2)
    dept = scored.groupby("Department").agg(Employees=("Band", "size"),
                                            HighRisk=("Band", lambda s: (s == "High").mean() * 100)).reset_index()
    left.markdown("**Share of high-risk employees by department**")
    left.altair_chart(alt.Chart(dept).mark_bar(color="#D9534F").encode(
        x=alt.X("HighRisk:Q", title="% high risk"), y=alt.Y("Department:N", sort="-x", title=None),
        tooltip=["Department", "Employees", alt.Tooltip("HighRisk:Q", format=".1f")]), width="stretch")
    loc = scored.groupby("Location")["Risk %"].mean().reset_index()
    right.markdown("**Average risk by location**")
    right.altair_chart(alt.Chart(loc).mark_bar(color="#F0AD4E").encode(
        x=alt.X("Risk %:Q", title="Average risk %"), y=alt.Y("Location:N", sort="-x", title=None)),
        width="stretch")

    st.markdown("**Employees ranked by risk**")
    show = ["Risk %", "Band", "Department", "Location", "JobLevel", "YearsAtCompany", "JobSatisfaction",
            "CareerGrowthSatisfaction", "LastHikePct", "AvgWeeklyHours", "OnBench"]
    pick = st.multiselect("Show bands", ["High", "Watch", "Low"], ["High", "Watch"])
    st.dataframe(scored.loc[scored.Band.isin(pick), show], width="stretch", height=380)
    st.download_button("Download risk list (CSV)", scored[show].to_csv().encode(), "risk_list.csv", "text/csv")

# ---------------------------------------------------------------- 2. employee view
with tab2:
    emp_id = st.selectbox("Choose an employee (sorted by risk)", scored.index.tolist())
    row = X_new.loc[[emp_id]] if emp_id in X_new.index else X_new.iloc[[0]]
    base, drivers = explain(row)
    c1, c2 = st.columns([1, 2])
    with c1:
        b = band(np.array([base]), threshold)[0]
        st.metric("Attrition risk (next 12 months)", f"{base:.0%}", b, delta_color="off")
        r = row.iloc[0]
        st.write(f"**{r.Department}**, {r.Location} · Level {r.JobLevel} · "
                 f"{r.YearsAtCompany} yrs here · {r.TotalExperience} yrs total")
    with c2:
        st.markdown("**What is driving the risk, and what HR could do**")
        if drivers.empty:
            st.success("No single lever reduces this employee's risk much. No action suggested.")
        else:
            st.dataframe(drivers.head(5), width="stretch", hide_index=True)
            st.caption("Each row: how much the predicted risk falls if only that factor moved to a healthy level. "
                       "Associations from the model, not proven causes.")

    st.markdown("#### What-if simulator")
    w = row.copy()
    a, b2, c = st.columns(3)
    w["LastHikePct"] = a.slider("Pay rise %", 0.0, 25.0, float(r.LastHikePct), 0.5)
    w["CompaRatio"] = a.slider("Compa-ratio", 0.6, 1.5, float(r.CompaRatio), 0.01)
    w["AvgWeeklyHours"] = b2.slider("Weekly hours", 38, 70, int(r.AvgWeeklyHours))
    w["TrainingHoursLastYear"] = b2.slider("Training hours", 0, 120, int(np.nan_to_num(r.TrainingHoursLastYear, nan=24)))
    likert = [1, 2, 3, 4, 5]
    def lk(v): return 3 if pd.isna(v) else int(v)
    w["JobSatisfaction"] = c.select_slider("Job satisfaction", likert, lk(r.JobSatisfaction))
    w["CareerGrowthSatisfaction"] = c.select_slider("Career-growth satisfaction", likert, lk(r.CareerGrowthSatisfaction))
    w["ManagerRelationship"] = c.select_slider("Manager relationship", likert, lk(r.ManagerRelationship))
    w["OnBench"] = a.radio("On bench", ["No", "Yes"], index=["No", "Yes"].index(r.OnBench), horizontal=True)
    new = score(w)[0]
    st.metric("Risk after these changes", f"{new:.0%}", f"{(new - base) * 100:+.1f} pts", delta_color="inverse")

# ---------------------------------------------------------------- 3. HR review (human in the loop)
with tab3:
    st.markdown("Every **High** flag must be reviewed by an HR business partner before any action. "
                "The model never triggers an action by itself, and scores are **not** used for appraisal, "
                "promotion or exit decisions.")
    reviewer = st.text_input("Reviewer name", "HRBP")
    queue = scored[scored.Band == "High"][["Risk %", "Department", "Location", "JobLevel"]].copy()
    queue.insert(0, "Decision", "Pending")
    queue["Reason / notes"] = ""
    edited = st.data_editor(
        queue, width="stretch", height=360, disabled=["Risk %", "Department", "Location", "JobLevel"],
        column_config={"Decision": st.column_config.SelectboxColumn(
            options=["Pending", "Schedule stay interview", "Pay / role review", "Override: no action needed"])})
    if st.button("Save decisions to audit log", type="primary"):
        done = edited[edited.Decision != "Pending"]
        bad = done[(done.Decision.str.startswith("Override")) & (done["Reason / notes"].str.strip() == "")]
        if len(bad):
            st.error(f"An override needs a reason: {', '.join(bad.index)}")
        else:
            for eid, rr in done.iterrows():
                st.session_state.audit.append({"Time": datetime.now().strftime("%Y-%m-%d %H:%M"), "Reviewer": reviewer,
                                               "Employee": eid, "Model risk %": rr["Risk %"],
                                               "Decision": rr.Decision, "Reason": rr["Reason / notes"]})
            st.success(f"Saved {len(done)} decisions.")
    if st.session_state.audit:
        log = pd.DataFrame(st.session_state.audit)
        st.markdown("**Audit log**")
        st.dataframe(log, width="stretch", hide_index=True)
        st.download_button("Download audit log", log.to_csv(index=False).encode(), "audit_log.csv", "text/csv")

# ---------------------------------------------------------------- 4. model & fairness
with tab4:
    y, p = test_df.Left.values, test_df.Risk.values
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    st.markdown(f"Held-out test set: **{len(y)} employees** never seen in training · threshold **{threshold:.2f}**")
    c = st.columns(5)
    c[0].metric("Leavers caught (recall)", f"{tp}/{tp + fn}", f"{recall_score(y, pred):.0%}", delta_color="off")
    c[1].metric("Precision", f"{precision_score(y, pred, zero_division=0):.0%}")
    c[2].metric("F1", f"{f1_score(y, pred):.2f}")
    c[3].metric("ROC-AUC", f"{roc_auc_score(y, p):.3f}")
    c[4].metric("Staff flagged", f"{pred.mean():.0%}")

    ctc = test_df.AnnualCTC_LPA.values * 1e5
    cost_no_model = (repl_pct / 100 * ctc * y).sum()
    cost_model = pred.sum() * action_cost + (repl_pct / 100 * ctc * y * (1 - success * pred)).sum()
    st.metric("Estimated saving vs no model (on this test set)", f"₹{(cost_no_model - cost_model) / 1e7:.2f} Cr",
              f"{(cost_no_model - cost_model) / cost_no_model:.0%} lower attrition cost", delta_color="off")

    ts = np.round(np.arange(0.05, 0.61, 0.01), 2)
    curve = pd.DataFrame([{"Threshold": t, "Recall": recall_score(y, p >= t),
                           "Precision": precision_score(y, p >= t, zero_division=0),
                           "Staff flagged": (p >= t).mean()} for t in ts]).melt("Threshold", var_name="Metric")
    line = alt.Chart(curve).mark_line().encode(x="Threshold:Q", y=alt.Y("value:Q", title=None, axis=alt.Axis(format="%")),
                                               color="Metric:N")
    rule = alt.Chart(pd.DataFrame({"t": [threshold]})).mark_rule(strokeDash=[4, 4]).encode(x="t:Q")
    st.markdown("**The trade-off: moving the threshold**")
    st.altair_chart(line + rule, width="stretch")

    st.markdown("**Fairness check by gender** (gender is not a model input)")
    rows = []
    for g, d in test_df.groupby("Gender"):
        gp = (d.Risk >= threshold).astype(int)
        rows.append({"Group": g, "Employees": len(d), "Leavers": int(d.Left.sum()),
                     "Recall": f"{recall_score(d.Left, gp, zero_division=0):.0%}",
                     "Flag rate": f"{gp.mean():.0%}", "Actual attrition": f"{d.Left.mean():.0%}"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("A gap in recall means the tool misses more leavers in one group. Groups are small here; "
               "in deployment this check runs before every quarterly refresh, and a gap above 10 points "
               "triggers a review of the model before it is used.")

# ---------------------------------------------------------------- 5. about
with tab5:
    st.markdown("""
**Problem.** Indian IT services firms lose about 13–15% of staff a year, and replacing an employee costs 50–200% of
annual salary. HR usually learns someone is leaving only when they resign.

**AI used.** A supervised machine-learning classifier (Gradient Boosting, scikit-learn) trained on 2,000 synthetic
employee records with 23 HR variables. It learns patterns from data rather than following hand-written rules,
which is what separates it from conventional HR automation. The app is built in Python with Streamlit.
Generative AI tools were used to help write code and documentation (see the prompt log).

**How it fits into HR.** Quarterly extract from the HRMS (e.g. SAP SuccessFactors, Darwinbox) and the engagement
survey → risk scores → HRBP review queue → stay interviews and retention actions → outcomes fed back to retrain the model.

**Human oversight.**
- The tool *supports* HR decisions; it does not make them. Every flag is reviewed by a person.
- Overrides require a reason and are logged.
- Scores are confidential to HR and never used for appraisal, promotion, exit or layoff decisions.

**Privacy and fairness.** Gender is excluded from the model, and fairness is checked by group. In deployment:
employee notice and a lawful purpose under India's DPDP Act, 2023; access limited to HRBPs; data minimisation.

**Limitations.** Synthetic data: effects are literature-based assumptions, so the model must be validated on a
real firm's data before use. Predictions show association, not cause. Life events (moves, outside offers) cannot
be predicted, so about one in three leavers will still be missed.
""")
