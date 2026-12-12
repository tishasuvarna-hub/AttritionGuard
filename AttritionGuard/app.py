"""
AttritionGuard: an AI early-warning tool for employee attrition (HRMS620 prototype)

Model: tuned Gradient Boosting, the best model from the ML end-term project (Notebook 2).
Data: synthetic Indian IT services workforce (Notebook 1). No real employee data is used.

Run locally:   streamlit run app.py
"""
from datetime import datetime
from pathlib import Path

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
HERE = Path(__file__).parent
TRAIN_FILE = HERE / "synthetic_attrition_indian_it.csv"   # labelled history (from Notebook 1)
DEMO_FILE = HERE / "current_employees.csv"                 # current workforce to score (no labels)
TARGET, ID_COL = "Attrition", "EmployeeID"
PROTECTED = ["Gender"]                                     # never a model input
SEED = 42
DEFAULT_THRESHOLD = 0.25                                   # F1-maximising cut-off chosen on training data

NAVY, TEAL, RED, AMBER, GREEN, MUTED = "#14213D", "#0F9D8A", "#E04F5F", "#F2A541", "#2BAE66", "#6B7280"
BAND_COLOR = {"High": RED, "Watch": AMBER, "Low": GREEN}
BAND_LABEL = {"High": "🔴 High", "Watch": "🟠 Watch", "Low": "🟢 Low"}

st.set_page_config(page_title="AttritionGuard", page_icon="🛡️", layout="wide")

# ---------------------------------------------------------------- look and feel
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, .stText, button, input, textarea {{ font-family: 'Inter', sans-serif; }}
.block-container {{ padding-top: 3rem; padding-bottom: 3rem; max-width: 1350px; }}
#MainMenu, footer {{ visibility: hidden; }}

.hero {{ background: linear-gradient(120deg, {NAVY} 0%, #1D3A6E 55%, {TEAL} 130%);
        border-radius: 18px; padding: 26px 32px; color: #fff; margin-bottom: 18px;
        box-shadow: 0 10px 30px rgba(20,33,61,.18); }}
.hero h1 {{ font-size: 2.05rem; font-weight: 800; margin: 0; color: #fff; letter-spacing: -.02em; }}
.hero p {{ margin: 6px 0 0; font-size: 1.02rem; opacity: .88; }}
.pill {{ display: inline-block; background: rgba(255,255,255,.16); border: 1px solid rgba(255,255,255,.28);
        padding: 4px 12px; border-radius: 999px; font-size: .78rem; margin: 12px 8px 0 0; }}

.kpi {{ background: #fff; border: 1px solid #E8EBF0; border-radius: 16px; padding: 18px 20px;
       box-shadow: 0 2px 10px rgba(20,33,61,.05); height: 100%; }}
.kpi .label {{ color: {MUTED}; font-size: .82rem; font-weight: 600; text-transform: uppercase; letter-spacing: .04em; }}
.kpi .value {{ color: {NAVY}; font-size: 2rem; font-weight: 800; margin-top: 4px; line-height: 1.1; }}
.kpi .sub {{ color: {MUTED}; font-size: .85rem; margin-top: 4px; }}
.kpi.red {{ border-top: 4px solid {RED}; }} .kpi.amber {{ border-top: 4px solid {AMBER}; }}
.kpi.green {{ border-top: 4px solid {GREEN}; }} .kpi.navy {{ border-top: 4px solid {NAVY}; }}
.kpi.teal {{ border-top: 4px solid {TEAL}; }}

.section {{ font-size: 1.1rem; font-weight: 700; color: {NAVY}; margin: 22px 0 8px; }}
.note {{ background: #F4F7FB; border-left: 4px solid {TEAL}; border-radius: 10px; padding: 12px 16px;
        color: #334155; font-size: .92rem; margin: 6px 0 12px; }}
.warn {{ background: #FFF6EA; border-left: 4px solid {AMBER}; border-radius: 10px; padding: 12px 16px;
        color: #5B4220; font-size: .92rem; margin: 6px 0 12px; }}

.riskcard {{ border-radius: 18px; padding: 22px; color: #fff; text-align: center; }}
.riskcard .big {{ font-size: 3.2rem; font-weight: 800; line-height: 1; }}
.riskcard .lab {{ font-size: .95rem; opacity: .92; margin-top: 6px; }}
.profile {{ background: #fff; border: 1px solid #E8EBF0; border-radius: 14px; padding: 14px 16px; margin-top: 12px;
           font-size: .92rem; color: #334155; line-height: 1.7; }}

.stTabs [data-baseweb="tab-list"] {{ gap: 6px; border-bottom: 1px solid #E8EBF0; }}
.stTabs [data-baseweb="tab"] {{ height: 46px; padding: 0 18px; border-radius: 10px 10px 0 0; font-weight: 600; }}
.stTabs [aria-selected="true"] {{ background: #EEF6F5; color: {TEAL} !important; }}

section[data-testid="stSidebar"] {{ background: {NAVY}; }}
section[data-testid="stSidebar"] * {{ color: #E6EAF2 !important; }}
section[data-testid="stSidebar"] input {{ color: {NAVY} !important; }}
.stButton > button[kind="primary"] {{ background: {TEAL}; border: 0; border-radius: 10px; font-weight: 600; }}
</style>
""", unsafe_allow_html=True)


def kpi(col, label, value, sub="", tone="navy"):
    col.markdown(f'<div class="kpi {tone}"><div class="label">{label}</div>'
                 f'<div class="value">{value}</div><div class="sub">{sub}</div></div>', unsafe_allow_html=True)


def section(text):
    st.markdown(f'<div class="section">{text}</div>', unsafe_allow_html=True)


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
    return model, test, X.columns.tolist()


model, test_df, FEATURES = train_model()

# Levers HR can act on: label, "healthy" value, suggested retention action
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
LOWER_IS_BETTER = ("AvgWeeklyHours", "YearsSinceLastPromotion")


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
            worse = current > healthy if col in LOWER_IS_BETTER else current < healthy
            if not worse:
                continue
        alt_row = row.copy()
        alt_row[col] = healthy
        drop = base - score(alt_row)[0]
        if drop > 0.005:
            out.append({"Factor": label, "Now": str(current), "Healthy level": str(healthy),
                        "Risk falls by": drop * 100, "Suggested HR action": action})
    df = pd.DataFrame(out)
    return base, (df.sort_values("Risk falls by", ascending=False) if len(df) else df)


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("## 🛡️ AttritionGuard")
    st.caption("AI early-warning tool for voluntary attrition")
    source = st.radio("Employees to score", ["Demo workforce (400 synthetic)", "Upload a CSV"])
    up = st.file_uploader("CSV with the same columns as the demo file", type="csv") if source.startswith("Upload") else None
    st.divider()
    threshold = st.slider("Risk threshold for a High flag", 0.05, 0.60, DEFAULT_THRESHOLD, 0.01,
                          help="0.25 maximised F1 on training data. Lower = catch more leavers but contact more staff.")
    with st.expander("Cost assumptions"):
        repl_pct = st.slider("Replacement cost, % of CTC", 50, 200, 50, 10)
        action_cost = st.number_input("Cost of one retention action (₹)", 0, 500000, 50000, 5000)
        success = st.slider("Share of flagged leavers retained", 0.1, 0.9, 0.5, 0.05)
    st.divider()
    st.caption("🔒 Gender is never a model input. Scores are advisory: every flag is reviewed by an HRBP. "
               "Prototype on synthetic data only.")

if source.startswith("Upload"):
    if up is None:
        st.info("Upload a CSV in the sidebar to start, or switch back to the demo workforce.")
        st.stop()
    raw = pd.read_csv(up)
else:
    raw = pd.read_csv(DEMO_FILE)

missing = [c for c in FEATURES if c not in raw.columns]
if missing:
    st.error(f"The file is missing these columns: {', '.join(missing)}")
    st.stop()

X_new = prepare(raw)[FEATURES]
scored = raw.set_index(ID_COL).copy() if ID_COL in raw.columns else raw.copy()
scored["Risk %"] = (score(X_new) * 100).round(1)
scored["Band"] = band(scored["Risk %"] / 100, threshold)
scored["Status"] = scored["Band"].map(BAND_LABEL)
scored = scored.sort_values("Risk %", ascending=False)

if "audit" not in st.session_state:
    st.session_state.audit = []

# ---------------------------------------------------------------- header
st.markdown(f"""
<div class="hero">
  <h1>🛡️ AttritionGuard</h1>
  <p>Spot employees likely to leave in the next 12 months, understand why, and act early, with HR in control.</p>
  <span class="pill">Gradient Boosting · ROC-AUC 0.87</span>
  <span class="pill">Human-in-the-loop review</span>
  <span class="pill">Synthetic data · Indian IT services</span>
</div>""", unsafe_allow_html=True)

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["📊 Risk dashboard", "👤 Employee view", "✅ HR review", "📈 Model & fairness", "ℹ️ About"])

# ---------------------------------------------------------------- 1. dashboard
with tab1:
    n, hi, wa = len(scored), int((scored.Band == "High").sum()), int((scored.Band == "Watch").sum())
    c1, c2, c3, c4 = st.columns(4)
    kpi(c1, "Employees scored", f"{n:,}", "current workforce", "navy")
    kpi(c2, "High risk", hi, f"{hi / n:.0%} of workforce · review now", "red")
    kpi(c3, "Watch list", wa, "check in this quarter", "amber")
    kpi(c4, "Average risk", f"{scored['Risk %'].mean():.1f}%", "next 12 months", "teal")

    left, mid, right = st.columns([1, 1.3, 1.3])
    with left:
        section("Risk bands")
        donut = scored.Band.value_counts().reindex(["High", "Watch", "Low"]).fillna(0).reset_index()
        donut.columns = ["Band", "Employees"]
        st.altair_chart(alt.Chart(donut).mark_arc(innerRadius=58, cornerRadius=4).encode(
            theta="Employees:Q",
            color=alt.Color("Band:N", scale=alt.Scale(domain=list(BAND_COLOR), range=list(BAND_COLOR.values())),
                            legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["Band", "Employees"]).properties(height=250), width="stretch")
    with mid:
        section("High-risk share by department")
        dept = scored.groupby("Department").agg(Employees=("Band", "size"),
                                                High=("Band", lambda s: (s == "High").mean() * 100)).reset_index()
        st.altair_chart(alt.Chart(dept).mark_bar(cornerRadiusEnd=5, color=RED).encode(
            x=alt.X("High:Q", title="% high risk"), y=alt.Y("Department:N", sort="-x", title=None),
            tooltip=["Department", "Employees", alt.Tooltip("High:Q", format=".1f", title="% high risk")]
        ).properties(height=250), width="stretch")
    with right:
        section("Average risk by location")
        loc = scored.groupby("Location")["Risk %"].mean().reset_index()
        st.altair_chart(alt.Chart(loc).mark_bar(cornerRadiusEnd=5, color=AMBER).encode(
            x=alt.X("Risk %:Q", title="Average risk %"), y=alt.Y("Location:N", sort="-x", title=None),
            tooltip=["Location", alt.Tooltip("Risk %:Q", format=".1f")]).properties(height=250), width="stretch")

    section("Employees ranked by risk")
    pick = st.segmented_control("Show", ["High", "Watch", "Low"], default=["High", "Watch"], selection_mode="multi")
    show = ["Status", "Risk %", "Department", "Location", "JobLevel", "YearsAtCompany", "JobSatisfaction",
            "CareerGrowthSatisfaction", "LastHikePct", "AvgWeeklyHours", "OnBench"]
    st.dataframe(
        scored.loc[scored.Band.isin(pick or []), show], height=400, width="stretch",
        column_config={
            "Risk %": st.column_config.ProgressColumn("Risk", min_value=0, max_value=100, format="%.0f%%"),
            "JobLevel": st.column_config.NumberColumn("Level"),
            "YearsAtCompany": st.column_config.NumberColumn("Tenure (yrs)"),
            "JobSatisfaction": st.column_config.NumberColumn("Job sat. (1–5)"),
            "CareerGrowthSatisfaction": st.column_config.NumberColumn("Growth sat. (1–5)"),
            "LastHikePct": st.column_config.NumberColumn("Last rise", format="%.1f%%"),
            "AvgWeeklyHours": st.column_config.NumberColumn("Hrs/week"),
            "OnBench": st.column_config.TextColumn("On bench"),
        })
    st.download_button("⬇️ Download risk list (CSV)", scored[show].to_csv().encode(), "risk_list.csv", "text/csv")

# ---------------------------------------------------------------- 2. employee view
with tab2:
    emp_id = st.selectbox("Choose an employee (sorted from highest risk)", scored.index.tolist(),
                          format_func=lambda e: f"{e}  ·  {scored.loc[e, 'Risk %']:.0f}% risk  ·  {scored.loc[e, 'Department']}")
    row = X_new.loc[[emp_id]]
    r = row.iloc[0]
    base, drivers = explain(row)
    b = band(np.array([base]), threshold)[0]

    c1, c2 = st.columns([1, 2.4])
    with c1:
        st.markdown(f'<div class="riskcard" style="background:{BAND_COLOR[b]}"><div class="big">{base:.0%}</div>'
                    f'<div class="lab">risk of leaving in 12 months<br><b>{b} risk</b></div></div>', unsafe_allow_html=True)
        st.markdown(f"""<div class="profile"><b>{emp_id}</b><br>{r.Department}<br>📍 {r.Location} · Level {r.JobLevel}<br>
        🕒 {r.YearsAtCompany} yrs here · {r.TotalExperience} yrs total<br>💼 {r.WorkMode} · Bench: {r.OnBench}</div>""",
                    unsafe_allow_html=True)
    with c2:
        section("What is driving the risk, and what HR could do")
        if drivers.empty:
            st.success("No single factor reduces this employee's risk much. No action suggested.")
        else:
            st.dataframe(drivers.head(5), hide_index=True, width="stretch", column_config={
                "Risk falls by": st.column_config.ProgressColumn("Risk falls by", min_value=0,
                                                                 max_value=float(max(drivers["Risk falls by"].max(), 1)),
                                                                 format="%.1f pts"),
                "Suggested HR action": st.column_config.TextColumn(width="large")})
            st.markdown('<div class="note">Each row shows how much the predicted risk falls if only that factor moved '
                        'to a healthy level. These are patterns the model learned, not proven causes. '
                        'The HRBP decides what to do.</div>', unsafe_allow_html=True)

    section("What-if simulator")
    w = row.copy()
    a, b2, c = st.columns(3)
    with a:
        w["LastHikePct"] = st.slider("Pay rise %", 0.0, 25.0, float(r.LastHikePct), 0.5)
        w["CompaRatio"] = st.slider("Compa-ratio (pay vs market)", 0.6, 1.5, float(r.CompaRatio), 0.01)
        w["OnBench"] = st.radio("On bench", ["No", "Yes"], index=["No", "Yes"].index(r.OnBench), horizontal=True)
    with b2:
        w["AvgWeeklyHours"] = st.slider("Weekly hours", 38, 70, int(r.AvgWeeklyHours))
        w["TrainingHoursLastYear"] = st.slider("Training hours", 0, 120,
                                               int(np.nan_to_num(r.TrainingHoursLastYear, nan=24)))
    likert = [1, 2, 3, 4, 5]
    def lk(v): return 3 if pd.isna(v) else int(v)
    with c:
        w["JobSatisfaction"] = st.select_slider("Job satisfaction", likert, lk(r.JobSatisfaction))
        w["CareerGrowthSatisfaction"] = st.select_slider("Career-growth satisfaction", likert, lk(r.CareerGrowthSatisfaction))
        w["ManagerRelationship"] = st.select_slider("Manager relationship", likert, lk(r.ManagerRelationship))
    new = score(w)[0]
    nb = band(np.array([new]), threshold)[0]
    c1, c2, c3 = st.columns(3)
    kpi(c1, "Risk now", f"{base:.0%}", f"{b} risk", {"High": "red", "Watch": "amber", "Low": "green"}[b])
    kpi(c2, "Risk after changes", f"{new:.0%}", f"{nb} risk", {"High": "red", "Watch": "amber", "Low": "green"}[nb])
    kpi(c3, "Change", f"{(new - base) * 100:+.1f} pts", "negative = lower risk", "teal")

# ---------------------------------------------------------------- 3. HR review (human in the loop)
with tab3:
    st.markdown('<div class="warn"><b>Human oversight.</b> Every High flag is reviewed by an HR business partner before '
                'any action. The model never acts by itself, and scores are <b>not</b> used for appraisal, '
                'promotion, exit or layoff decisions.</div>', unsafe_allow_html=True)
    reviewer = st.text_input("Reviewer name", "HRBP")
    queue = scored[scored.Band == "High"][["Risk %", "Department", "Location", "JobLevel"]].copy()
    queue.insert(0, "Decision", "Pending")
    queue["Reason / notes"] = ""
    edited = st.data_editor(
        queue, height=380, width="stretch", disabled=["Risk %", "Department", "Location", "JobLevel"],
        column_config={
            "Decision": st.column_config.SelectboxColumn(
                options=["Pending", "Schedule stay interview", "Pay / role review", "Override: no action needed"],
                width="medium"),
            "Risk %": st.column_config.ProgressColumn("Risk", min_value=0, max_value=100, format="%.0f%%"),
            "Reason / notes": st.column_config.TextColumn(width="large")})
    if st.button("Save decisions to audit log", type="primary"):
        done = edited[edited.Decision != "Pending"]
        bad = done[(done.Decision.str.startswith("Override")) & (done["Reason / notes"].str.strip() == "")]
        if len(done) == 0:
            st.info("No decisions yet: change 'Pending' for at least one employee.")
        elif len(bad):
            st.error(f"An override needs a reason: {', '.join(map(str, bad.index))}")
        else:
            for eid, rr in done.iterrows():
                st.session_state.audit.append({"Time": datetime.now().strftime("%Y-%m-%d %H:%M"), "Reviewer": reviewer,
                                               "Employee": eid, "Model risk %": rr["Risk %"],
                                               "Decision": rr.Decision, "Reason": rr["Reason / notes"]})
            st.success(f"Saved {len(done)} decision(s) to the audit log.")
    if st.session_state.audit:
        section("Audit log")
        log = pd.DataFrame(st.session_state.audit)
        st.dataframe(log, hide_index=True, width="stretch")
        st.download_button("⬇️ Download audit log", log.to_csv(index=False).encode(), "audit_log.csv", "text/csv")

# ---------------------------------------------------------------- 4. model & fairness
with tab4:
    y, p = test_df.Left.values, test_df.Risk.values
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    st.markdown(f'<div class="note">Tested on <b>{len(y)} employees</b> the model never saw during training, '
                f'at threshold <b>{threshold:.2f}</b>. Move the threshold in the sidebar to see the trade-off.</div>',
                unsafe_allow_html=True)
    c = st.columns(5)
    kpi(c[0], "Leavers caught", f"{tp}/{tp + fn}", f"recall {recall_score(y, pred):.0%}", "teal")
    kpi(c[1], "Precision", f"{precision_score(y, pred, zero_division=0):.0%}", "flags that were right", "navy")
    kpi(c[2], "F1 score", f"{f1_score(y, pred):.2f}", "balance of both", "navy")
    kpi(c[3], "ROC-AUC", f"{roc_auc_score(y, p):.3f}", "ranking quality", "navy")
    kpi(c[4], "Staff flagged", f"{pred.mean():.0%}", "HR workload", "amber")

    ctc = test_df.AnnualCTC_LPA.values * 1e5
    cost_no_model = (repl_pct / 100 * ctc * y).sum()
    cost_model = pred.sum() * action_cost + (repl_pct / 100 * ctc * y * (1 - success * pred)).sum()
    saving = cost_no_model - cost_model

    l, r_ = st.columns([1.6, 1])
    with l:
        section("The trade-off: moving the threshold")
        ts = np.round(np.arange(0.05, 0.61, 0.01), 2)
        curve = pd.DataFrame([{"Threshold": t, "Recall (leavers caught)": recall_score(y, p >= t),
                               "Precision": precision_score(y, p >= t, zero_division=0),
                               "Staff flagged": (p >= t).mean()} for t in ts]).melt("Threshold", var_name="Metric")
        line = alt.Chart(curve).mark_line(strokeWidth=3).encode(
            x="Threshold:Q", y=alt.Y("value:Q", title=None, axis=alt.Axis(format="%")),
            color=alt.Color("Metric:N", scale=alt.Scale(range=[TEAL, NAVY, AMBER]), legend=alt.Legend(orient="bottom", title=None)))
        rule = alt.Chart(pd.DataFrame({"t": [threshold]})).mark_rule(strokeDash=[5, 5], color=RED, strokeWidth=2).encode(x="t:Q")
        st.altair_chart((line + rule).properties(height=300), width="stretch")
    with r_:
        section("Business impact")
        kpi(st, "Estimated saving vs no model", f"₹{saving / 1e7:.2f} Cr",
            f"{saving / cost_no_model:.0%} lower attrition cost on this test set", "green")
        section("Confusion matrix")
        cm = pd.DataFrame({"Predicted: stays": [tn, fn], "Predicted: leaves": [fp, tp]},
                          index=["Actually stayed", "Actually left"])
        st.dataframe(cm, width="stretch")

    section("Fairness check by gender (gender is not a model input)")
    rows = []
    for g, d in test_df.groupby("Gender"):
        gp = (d.Risk >= threshold).astype(int)
        rows.append({"Group": g, "Employees": len(d), "Leavers": int(d.Left.sum()),
                     "Recall": recall_score(d.Left, gp, zero_division=0) * 100,
                     "Flag rate": gp.mean() * 100, "Actual attrition": d.Left.mean() * 100})
    fair = pd.DataFrame(rows)
    st.dataframe(fair, hide_index=True, width="stretch", column_config={
        "Recall": st.column_config.ProgressColumn("Recall", min_value=0, max_value=100, format="%.0f%%"),
        "Flag rate": st.column_config.NumberColumn(format="%.0f%%"),
        "Actual attrition": st.column_config.NumberColumn(format="%.0f%%")})
    gap = fair.Recall.max() - fair.Recall.min() if len(fair) > 1 else 0
    st.markdown(f'<div class="{"warn" if gap > 10 else "note"}">Recall gap between groups: <b>{gap:.0f} points</b>. '
                'Groups are small here, so part of the gap is noise. In deployment this check runs before every '
                'quarterly refresh, and a gap above 10 points triggers a model review before use.</div>',
                unsafe_allow_html=True)

# ---------------------------------------------------------------- 5. about
with tab5:
    a, b_ = st.columns(2)
    with a:
        st.markdown(f"""
<div class="kpi navy"><div class="label">The problem</div><div class="sub" style="font-size:.95rem;color:#334155">
Indian IT services firms lose about 13–15% of staff a year, and replacing an employee costs 50–200% of annual
salary. HR usually learns someone is leaving only when they resign.</div></div><br>
<div class="kpi teal"><div class="label">The AI</div><div class="sub" style="font-size:.95rem;color:#334155">
A supervised machine-learning classifier (Gradient Boosting, scikit-learn) trained on 2,000 synthetic employee
records with 23 HR variables. It <b>learns patterns from data</b> instead of following hand-written rules, which is
what separates it from conventional HR automation. Built in Python with Streamlit; generative AI tools helped write
code and documentation (see the prompt log).</div></div><br>
<div class="kpi amber"><div class="label">Limitations</div><div class="sub" style="font-size:.95rem;color:#334155">
Synthetic data: effects are literature-based assumptions, so the model must be validated on a real firm's data
before use. Predictions show association, not cause. Life events (moves, outside offers) cannot be predicted, so
about one in three leavers will still be missed.</div></div>""", unsafe_allow_html=True)
    with b_:
        st.markdown(f"""
<div class="kpi green"><div class="label">How it fits into HR</div><div class="sub" style="font-size:.95rem;color:#334155">
① Quarterly extract from the HRMS (e.g. SAP SuccessFactors, Darwinbox) and the engagement survey<br>
② Risk scores and drivers<br>③ HRBP review queue<br>④ Stay interviews and retention actions<br>
⑤ Outcomes fed back to retrain the model</div></div><br>
<div class="kpi red"><div class="label">Human oversight & ethics</div><div class="sub" style="font-size:.95rem;color:#334155">
• The tool <b>supports</b> HR decisions; it does not make them. Every flag is reviewed by a person.<br>
• Overrides need a reason and are logged.<br>
• Scores are confidential to HR and never used for appraisal, promotion, exit or layoff decisions.<br>
• Gender excluded from the model; fairness checked by group.<br>
• In deployment: employee notice and a lawful purpose under India's DPDP Act, 2023; access limited to HRBPs;
data minimisation.</div></div>""", unsafe_allow_html=True)
