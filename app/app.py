"""
CreditRisk AI — Dark Fintech Loan Default Prediction Dashboard (v2)
Run from repo root:
    streamlit run app/app.py
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from inference import (
    HOME_OPTIONS,
    MODEL_REGISTRY,
    PRESETS,
    PURPOSE_OPTIONS,
    SUB_GRADES,
    US_STATES,
    VERIF_OPTIONS,
    build_applicant_dataframe,
    compute_calibration_bins,
    compute_cost_curve,
    compute_single_shap,
    get_val_predictions,
    load_all_models,
    load_metadata,
    load_val_dataframe,
    score_all_models,
)

# ------------------------------------------------------------------
# Page Config & Dark Fintech Styling
# ------------------------------------------------------------------
st.set_page_config(
    page_title="CreditRisk AI | Loan Default Underwriting",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
        div[data-testid="stMetric"] {
            background-color: #111827;
            border: 1px solid #1F2937;
            border-radius: 10px;
            padding: 14px 16px;
        }
        div[data-testid="stMetricValue"] { font-size: 1.55rem; font-weight: 700; }
        .decision-card {
            border-radius: 12px;
            padding: 18px 22px;
            margin-bottom: 14px;
            border: 1px solid;
        }
        .decision-approve {
            background: rgba(0, 212, 170, 0.10);
            border-color: #00D4AA;
        }
        .decision-reject {
            background: rgba(239, 68, 68, 0.12);
            border-color: #EF4444;
        }
        .decision-title {
            font-size: 1.35rem;
            font-weight: 800;
            letter-spacing: 0.5px;
            margin: 0;
        }
        .decision-sub {
            color: #D1D5DB;
            font-size: 0.92rem;
            margin-top: 6px;
            margin-bottom: 0;
        }
        .subtle-caption { color: #9CA3AF; font-size: 0.85rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

PLOTLY_BASE = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(17,24,39,0.65)",
    font=dict(color="#E5E7EB", family="sans-serif"),
    margin=dict(l=20, r=20, t=42, b=20),
)


# ------------------------------------------------------------------
# Session State Initialization & Preset Callbacks
# ------------------------------------------------------------------
def apply_preset(preset_name: str):
    for field, val in PRESETS[preset_name].items():
        st.session_state[f"inp_{field}"] = val
    st.session_state["active_preset"] = preset_name


if "active_preset" not in st.session_state:
    apply_preset("Borderline Applicant")


# ------------------------------------------------------------------
# Load Cached Artifacts
# ------------------------------------------------------------------
metadata = load_metadata()
models = load_all_models()

if not models:
    st.error("No tuned models found in `models/`. Run `python3 -m src.tune_models` first.")
    st.stop()


# ------------------------------------------------------------------
# Sidebar: Model Selector, Policy Calibration & Presets
# ------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🏦 CreditRisk AI")
    st.markdown('<p class="subtle-caption">LendingClub Day-0 Underwriting Engine</p>', unsafe_allow_html=True)
    st.divider()

    st.markdown("### 1. Active Model")
    available_keys = list(models.keys())
    selected_model = st.selectbox(
        "Select Tuned Pipeline",
        options=available_keys,
        format_func=lambda k: MODEL_REGISTRY[k]["label"],
        index=0,
    )
    model_info = MODEL_REGISTRY[selected_model]
    st.caption(model_info["note"])

    if not model_info["calibrated"]:
        st.warning(
            "AdaBoost optimizes exponential loss, so raw probabilities are shifted toward 0.50. "
            "Use XGBoost or Gradient Boosting for calibrated cost-sensitive thresholding."
        )

    st.divider()
    st.markdown("### 2. Risk Threshold & Policy")
    policy_mode = st.radio(
        "Cutoff Mode",
        options=["Bayes Cost-Sensitive Ratio", "Manual Threshold Override"],
        index=0,
    )

    if policy_mode == "Bayes Cost-Sensitive Ratio":
        cost_ratio = st.slider(
            "Default-to-Rejection Cost Ratio (FN : FP)",
            min_value=1.0,
            max_value=20.0,
            value=10.0,
            step=0.5,
            help="10:1 ratio implies approving a defaulter costs 10x rejecting a creditworthy applicant.",
        )
        active_threshold = 1.0 / (1.0 + cost_ratio)
        st.info(f"Bayes Optimal Reject Cutoff: **{active_threshold * 100:.2f}%**  ($t^* = \\frac{{1}}{{1 + {cost_ratio:g}}}$)")
    else:
        cost_ratio = 10.0
        active_threshold = st.slider(
            "Manual Rejection Threshold",
            min_value=0.05,
            max_value=0.75,
            value=0.22,
            step=0.01,
            help="Borrowers with predicted default probability >= threshold are REJECTED.",
        )

    st.divider()
    st.markdown("### 3. Borrower Presets")
    st.caption(f"Current profile: **{st.session_state['active_preset']}**")
    p_cols = st.columns(1)
    with p_cols[0]:
        st.button("🟢 Prime Borrower (Low Risk)", use_container_width=True, on_click=apply_preset, args=("Prime Borrower",))
        st.button("🟡 Borderline Applicant", use_container_width=True, on_click=apply_preset, args=("Borderline Applicant",))
        st.button("🔴 High-Risk Applicant", use_container_width=True, on_click=apply_preset, args=("High-Risk Applicant",))


# ------------------------------------------------------------------
# Header & Top-Level Tabs
# ------------------------------------------------------------------
st.markdown("# CreditRisk AI — Loan Default Underwriting Suite")
st.markdown(
    '<p class="subtle-caption">Leak-free Day-0 underwriting • 79 engineered features • 6 tuned ML pipelines • Cost-sensitive decisioning</p>',
    unsafe_allow_html=True,
)

tab_sim, tab_policy, tab_batch = st.tabs([
    "⚡ Live Underwriting Simulator",
    "⚖️ Risk Policy & Calibration Lab",
    "📂 Batch Portfolio Scorer",
])


# ==================================================================
# TAB 1: LIVE UNDERWRITING SIMULATOR
# ==================================================================
with tab_sim:
    left_col, right_col = st.columns([1.05, 1.15], gap="large")

    with left_col:
        st.markdown("### Applicant Profile (Day-0 Inputs)")

        with st.container(border=True):
            st.markdown("**Loan Terms**")
            c1, c2 = st.columns(2)
            loan_amnt = c1.number_input("Loan Amount ($)", min_value=1000.0, max_value=40000.0, step=500.0, key="inp_loan_amnt")
            term_months = c2.selectbox("Loan Term (Months)", options=[36, 60], key="inp_term_months")

            c3, c4 = st.columns(2)
            int_rate = c3.slider("Interest Rate (%)", min_value=5.0, max_value=31.0, step=0.1, key="inp_int_rate")
            sub_grade = c4.selectbox("Credit Sub-Grade", options=SUB_GRADES, key="inp_sub_grade")

            purpose = st.selectbox("Loan Purpose", options=PURPOSE_OPTIONS, key="inp_purpose")

        with st.container(border=True):
            st.markdown("**Income & Debt Capacity**")
            c5, c6 = st.columns(2)
            annual_inc = c5.number_input("Annual Income ($)", min_value=5000.0, max_value=500000.0, step=2000.0, key="inp_annual_inc")
            dti = c6.slider("Debt-to-Income Ratio (DTI %)", min_value=0.0, max_value=60.0, step=0.5, key="inp_dti")

            c7, c8 = st.columns(2)
            home_ownership = c7.selectbox("Home Ownership", options=HOME_OPTIONS, key="inp_home_ownership")
            verification_status = c8.selectbox("Income Verification", options=VERIF_OPTIONS, key="inp_verification_status")

        with st.container(border=True):
            st.markdown("**Credit Bureau Summary**")
            c9, c10 = st.columns(2)
            fico_avg = c9.slider("FICO Score (Avg)", min_value=620.0, max_value=845.0, step=1.0, key="inp_fico_avg")
            revol_util = c10.slider("Revolving Utilization (%)", min_value=0.0, max_value=120.0, step=0.5, key="inp_revol_util")

            c11, c12 = st.columns(2)
            credit_history_months = c11.slider("Credit History (Months)", min_value=12.0, max_value=500.0, step=6.0, key="inp_credit_history_months")
            emp_length_years = c12.slider("Employment Length (Years)", min_value=0.0, max_value=10.0, step=1.0, key="inp_emp_length_years")

            c13, c14 = st.columns(2)
            delinq_2yrs = c13.number_input("Delinquencies (Past 2 Yrs)", min_value=0, max_value=20, step=1, key="inp_delinq_2yrs")
            inq_last_6mths = c14.number_input("Hard Inquiries (Past 6 Mo)", min_value=0, max_value=15, step=1, key="inp_inq_last_6mths")

        with st.expander("🛠️ Deep Credit Bureau & Missingness Calibration (Secondary Features)", expanded=False):
            st.caption(
                "All 60+ secondary bureau features default to training medians/modes. "
                "Adjust secondary accounts and informative missingness flags below:"
            )
            d1, d2 = st.columns(2)
            revol_bal = d1.number_input("Revolving Balance ($)", min_value=0.0, max_value=200000.0, step=500.0, key="inp_revol_bal")
            addr_state = d2.selectbox("State", options=US_STATES, key="inp_addr_state")

            d3, d4, d5 = st.columns(3)
            open_acc = d3.number_input("Open Accounts", min_value=1, max_value=60, step=1, key="inp_open_acc")
            total_acc = d4.number_input("Total Accounts", min_value=1, max_value=120, step=1, key="inp_total_acc")
            mort_acc = d5.number_input("Mortgage Accounts", min_value=0, max_value=20, step=1, key="inp_mort_acc")

            d6, d7 = st.columns(2)
            pub_rec = d6.number_input("Public Records", min_value=0, max_value=15, step=1, key="inp_pub_rec")
            pub_rec_bankruptcies = d7.number_input("Bankruptcies", min_value=0, max_value=10, step=1, key="inp_pub_rec_bankruptcies")

            st.markdown("**Informative Missingness Flags**")
            f1, f2, f3 = st.columns(3)
            never_delinq = f1.checkbox("Never Delinquent", key="inp_never_delinq")
            no_recent_inq = f2.checkbox("No Recent Inquiries", key="inp_no_recent_inq")
            emp_missing = f3.checkbox("Emp. Length Missing", key="inp_emp_missing")

    # Assemble mathematically consistent 79-column DataFrame & score
    user_inputs = {
        "loan_amnt": loan_amnt,
        "term_months": term_months,
        "int_rate": int_rate,
        "sub_grade": sub_grade,
        "annual_inc": annual_inc,
        "dti": dti,
        "fico_avg": fico_avg,
        "home_ownership": home_ownership,
        "purpose": purpose,
        "verification_status": verification_status,
        "emp_length_years": emp_length_years,
        "revol_util": revol_util,
        "credit_history_months": credit_history_months,
        "delinq_2yrs": delinq_2yrs,
        "inq_last_6mths": inq_last_6mths,
        "revol_bal": revol_bal,
        "addr_state": addr_state,
        "open_acc": open_acc,
        "total_acc": total_acc,
        "mort_acc": mort_acc,
        "pub_rec": pub_rec,
        "pub_rec_bankruptcies": pub_rec_bankruptcies,
        "never_delinq": never_delinq,
        "no_recent_inq": no_recent_inq,
        "emp_missing": emp_missing,
    }

    applicant_df, derived = build_applicant_dataframe(user_inputs, metadata)
    all_probs = score_all_models(applicant_df)
    active_prob = all_probs[selected_model]
    approved = active_prob < active_threshold

    with right_col:
        st.markdown("### Risk Assessment & Decision")

        margin_pts = (active_threshold - active_prob) * 100.0
        if approved:
            st.markdown(
                f"""
                <div class="decision-card decision-approve">
                    <p class="decision-title" style="color:#00D4AA;">✅ APPROVE APPLICATION</p>
                    <p class="decision-sub">
                        Predicted default risk (<strong>{active_prob*100:.2f}%</strong>) is
                        <strong>{abs(margin_pts):.2f} pts below</strong> the active rejection cutoff
                        (<strong>{active_threshold*100:.2f}%</strong>).
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="decision-card decision-reject">
                    <p class="decision-title" style="color:#EF4444;">⛔ REJECT / FLAG FOR MANUAL REVIEW</p>
                    <p class="decision-sub">
                        Predicted default risk (<strong>{active_prob*100:.2f}%</strong>) exceeds the active
                        rejection cutoff (<strong>{active_threshold*100:.2f}%</strong>) by
                        <strong>+{abs(margin_pts):.2f} pts</strong>.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Plotly Risk Gauge
        gauge_color = "#00D4AA" if active_prob < active_threshold else ("#F59E0B" if active_prob < active_threshold * 1.5 else "#EF4444")
        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number+delta",
                value=active_prob * 100.0,
                number={"suffix": "%", "valueformat": ".2f", "font": {"size": 40, "color": "#F9FAFB"}},
                delta={
                    "reference": active_threshold * 100.0,
                    "suffix": " pts vs cutoff",
                    "increasing": {"color": "#EF4444"},
                    "decreasing": {"color": "#00D4AA"},
                    "valueformat": ".2f",
                },
                title={"text": f"Default Probability — {MODEL_REGISTRY[selected_model]['label']}", "font": {"size": 15, "color": "#D1D5DB"}},
                gauge={
                    "axis": {"range": [0, 70], "tickwidth": 1, "tickcolor": "#4B5563"},
                    "bar": {"color": gauge_color, "thickness": 0.30},
                    "bgcolor": "#111827",
                    "borderwidth": 1,
                    "bordercolor": "#1F2937",
                    "steps": [
                        {"range": [0, active_threshold * 100.0], "color": "rgba(0,212,170,0.16)"},
                        {"range": [active_threshold * 100.0, min(active_threshold * 160.0, 70)], "color": "rgba(245,158,11,0.16)"},
                        {"range": [min(active_threshold * 160.0, 70), 70], "color": "rgba(239,68,68,0.18)"},
                    ],
                    "threshold": {
                        "line": {"color": "#F9FAFB", "width": 3},
                        "thickness": 0.80,
                        "value": active_threshold * 100.0,
                    },
                },
            )
        )
        fig_gauge.update_layout(**{**PLOTLY_BASE, "height": 250, "margin": dict(l=20, r=20, t=40, b=10)})
        st.plotly_chart(fig_gauge, use_container_width=True)

        # Underwriting Ratios
        m1, m2, m3 = st.columns(3)
        m1.metric("Monthly Installment", f"${derived['installment']:,.2f}", f"Grade {derived['grade']}")
        m2.metric("Loan / Annual Income", f"{derived['loan_to_income']*100:.1f}%")
        m3.metric("Installment / Mo. Inc", f"{derived['installment_to_monthly_inc']*100:.1f}%")

        # Live SHAP Attribution Chart
        st.markdown("#### Why Did the Model Score This Borrower This Way? (SHAP)")
        shap_df, shap_msg = compute_single_shap(selected_model, applicant_df, metadata, top_k=10)
        if shap_msg:
            st.info(shap_msg)
        else:
            if MODEL_REGISTRY[selected_model]["shap_mode"] == "tree_pca":
                st.caption("Showing top Principal Component drivers (PCA trades feature interpretability for compression).")
            bar_colors = ["#EF4444" if v > 0 else "#00D4AA" for v in shap_df["shap_value"]]
            fig_shap = go.Figure(
                go.Bar(
                    x=shap_df["shap_value"],
                    y=shap_df["feature"],
                    orientation="h",
                    marker_color=bar_colors,
                    hovertemplate="<b>%{y}</b><br>SHAP impact: %{x:+.4f}<extra></extra>",
                )
            )
            fig_shap.add_vline(x=0, line_color="#6B7280", line_width=1)
            fig_shap.update_layout(
                **{
                    **PLOTLY_BASE,
                    "height": 300,
                    "title": "Top 10 Risk Drivers (Red = Raises Risk, Teal = Lowers Risk)",
                    "xaxis_title": "SHAP Contribution to Default Log-Odds / Probability",
                    "yaxis_title": "",
                }
            )
            st.plotly_chart(fig_shap, use_container_width=True)

        # Cross-Model Consensus Bar
        st.markdown("#### Cross-Model Consensus (All 6 Tuned Pipelines)")
        cons_df = pd.DataFrame([
            {
                "Model": MODEL_REGISTRY[k]["label"],
                "Prob (%)": p * 100.0,
                "Color": "#EF4444" if p >= active_threshold else "#00D4AA",
            }
            for k, p in all_probs.items()
        ]).sort_values("Prob (%)", ascending=True)

        fig_cons = go.Figure(
            go.Bar(
                x=cons_df["Prob (%)"],
                y=cons_df["Model"],
                orientation="h",
                marker_color=cons_df["Color"],
                text=[f"{v:.2f}%" for v in cons_df["Prob (%)"]],
                textposition="outside",
            )
        )
        fig_cons.add_vline(
            x=active_threshold * 100.0,
            line_dash="dash",
            line_color="#F9FAFB",
            annotation_text=f"Cutoff {active_threshold*100:.1f}%",
            annotation_position="top right",
        )
        fig_cons.update_layout(
            **{
                **PLOTLY_BASE,
                "height": 230,
                "xaxis_title": "Predicted Default Probability (%)",
                "xaxis": dict(range=[0, max(cons_df["Prob (%)"].max() * 1.25, active_threshold * 130, 35)]),
            }
        )
        st.plotly_chart(fig_cons, use_container_width=True)


# ==================================================================
# TAB 2: RISK POLICY & CALIBRATION LAB
# ==================================================================
with tab_policy:
    st.markdown("### Cost-Sensitive Lending & Probability Calibration (Validation Cohort: 30,000 Loans)")
    st.caption("Evaluated on `processed/val.parquet` so `test.parquet` remains strictly sealed during policy calibration.")

    y_val, val_probs = get_val_predictions(selected_model)

    p1, p2, p3 = st.columns([1, 1, 1.2])
    loss_per_default = p1.number_input(
        "Expected Loss per Approved Default ($ — C_FN)",
        min_value=500.0, max_value=30000.0, value=8000.0, step=500.0,
    )
    profit_per_good = p2.number_input(
        "Forgone Profit per Rejected Good Loan ($ — C_FP)",
        min_value=100.0, max_value=10000.0, value=800.0, step=100.0,
    )
    lab_ratio = loss_per_default / max(profit_per_good, 1.0)
    bayes_t = profit_per_good / (profit_per_good + loss_per_default)
    p3.metric("Implied Cost Ratio (FN : FP)", f"{lab_ratio:.1f} : 1", f"Bayes t* = {bayes_t*100:.2f}%")

    cost_df = compute_cost_curve(y_val, val_probs, loss_per_default, profit_per_good)
    opt_row = cost_df.loc[cost_df["avg_cost_per_app"].idxmin()]
    naive50_row = cost_df.iloc[(cost_df["threshold"] - 0.50).abs().argsort()[:1]].iloc[0]
    approve_all_avg_cost = float((y_val == 1).mean() * loss_per_default)
    savings_vs_all = approve_all_avg_cost - opt_row["avg_cost_per_app"]

    # Policy Comparison KPIs with delta_color="inverse" so savings show in GREEN
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Empirical Optimal Cutoff", f"{opt_row['threshold']*100:.1f}%", f"Theory t*: {bayes_t*100:.1f}%")
    k2.metric(
        "Avg Cost @ Optimal",
        f"${opt_row['avg_cost_per_app']:,.0f} / loan",
        f"-${savings_vs_all:,.0f} vs Approve All",
        delta_color="inverse",
    )
    k3.metric("Avg Cost @ Naive 0.50", f"${naive50_row['avg_cost_per_app']:,.0f} / loan", f"Approval: {naive50_row['approval_rate_pct']:.1f}%")
    k4.metric("Approval Rate @ Optimal", f"{opt_row['approval_rate_pct']:.1f}%", f"Defaults Caught: {opt_row['default_recall_pct']:.1f}%")

    ch1, ch2 = st.columns(2, gap="large")

    with ch1:
        fig_cost = go.Figure()
        fig_cost.add_trace(
            go.Scatter(
                x=cost_df["threshold"] * 100.0,
                y=cost_df["avg_cost_per_app"],
                mode="lines",
                name="Expected Cost / App ($)",
                line=dict(color="#00D4AA", width=3),
            )
        )
        fig_cost.add_vline(x=opt_row["threshold"] * 100.0, line_color="#00D4AA", line_dash="dash", annotation_text=f"Optimal ({opt_row['threshold']*100:.1f}%)")
        fig_cost.add_vline(x=50.0, line_color="#EF4444", line_dash="dot", annotation_text="Naive 50%")
        fig_cost.add_hline(y=approve_all_avg_cost, line_color="#F59E0B", line_dash="dot", annotation_text=f"Approve All (${approve_all_avg_cost:,.0f})")
        fig_cost.update_layout(
            **{
                **PLOTLY_BASE,
                "height": 370,
                "title": f"Expected Financial Cost Curve — {MODEL_REGISTRY[selected_model]['label']}",
                "xaxis_title": "Rejection Probability Threshold (%)",
                "yaxis_title": "Expected Loss per Application ($)",
            }
        )
        st.plotly_chart(fig_cost, use_container_width=True)

    with ch2:
        fig_cal = go.Figure()
        fig_cal.add_trace(
            go.Scatter(
                x=[0, 60], y=[0, 60], mode="lines", name="Perfect Calibration",
                line=dict(color="#6B7280", dash="dash", width=1.5),
            )
        )
        compare_keys = list(dict.fromkeys([selected_model, "xgboost", "adaboost"]))
        palette = {
            "xgboost": "#00D4AA",
            "adaboost": "#EF4444",
            "gradient_boosting": "#38BDF8",
            "random_forest": "#A78BFA",
            "pca_xgboost": "#F59E0B",
            "decision_tree": "#F472B6",
        }
        for mk in compare_keys:
            if mk in models:
                yv, vp = get_val_predictions(mk)
                cal_df = compute_calibration_bins(yv, vp, n_bins=10)
                fig_cal.add_trace(
                    go.Scatter(
                        x=cal_df["mean_pred"] * 100.0,
                        y=cal_df["actual_rate"] * 100.0,
                        mode="lines+markers",
                        name=MODEL_REGISTRY[mk]["label"],
                        line=dict(color=palette.get(mk, "#FFFFFF"), width=3 if mk == selected_model else 2),
                    )
                )
        fig_cal.update_layout(
            **{
                **PLOTLY_BASE,
                "height": 370,
                "title": "Probability Reliability Curve (10 Quantile Bins)",
                "xaxis_title": "Mean Predicted Default Probability (%)",
                "yaxis_title": "Observed Default Rate (%)",
            }
        )
        st.plotly_chart(fig_cal, use_container_width=True)

    # Policy Comparison Table
    policy_summary = pd.DataFrame([
        {
            "Policy": "Approve All Borrowers",
            "Cutoff": "100.0%",
            "Approval Rate": "100.0%",
            "Defaults Caught": "0.0%",
            "Approved Default Rate": f"{(y_val == 1).mean() * 100:.2f}%",
            "Avg Cost / Loan": f"${approve_all_avg_cost:,.2f}",
        },
        {
            "Policy": "Standard 0.50 Cutoff",
            "Cutoff": "50.0%",
            "Approval Rate": f"{naive50_row['approval_rate_pct']:.1f}%",
            "Defaults Caught": f"{naive50_row['default_recall_pct']:.1f}%",
            "Approved Default Rate": f"{naive50_row['approved_default_rate_pct']:.2f}%",
            "Avg Cost / Loan": f"${naive50_row['avg_cost_per_app']:,.2f}",
        },
        {
            "Policy": f"Cost-Optimal Cutoff ({lab_ratio:.1f}:1)",
            "Cutoff": f"{opt_row['threshold']*100:.1f}%",
            "Approval Rate": f"{opt_row['approval_rate_pct']:.1f}%",
            "Defaults Caught": f"{opt_row['default_recall_pct']:.1f}%",
            "Approved Default Rate": f"{opt_row['approved_default_rate_pct']:.2f}%",
            "Avg Cost / Loan": f"${opt_row['avg_cost_per_app']:,.2f}",
        },
    ])
    st.dataframe(policy_summary, use_container_width=True, hide_index=True)


# ==================================================================
# TAB 3: BATCH PORTFOLIO SCORER
# ==================================================================
with tab_batch:
    st.markdown("### Batch Loan Portfolio Scorer")
    st.caption(f"Scores borrowers using **{MODEL_REGISTRY[selected_model]['label']}** at active cutoff **{active_threshold*100:.2f}%**.")

    bc_left, bc_right = st.columns([1.2, 1])
    uploaded = bc_left.file_uploader("Upload CSV (matching the 79 processed feature columns)", type=["csv"])
    use_sample = bc_right.button("🎲 Load 100 Random Borrowers from Validation Set", use_container_width=True)

    batch_df = None
    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
    elif use_sample:
        batch_df = load_val_dataframe().sample(100, random_state=42).reset_index(drop=True)
        st.session_state["batch_sample"] = batch_df
    elif "batch_sample" in st.session_state:
        batch_df = st.session_state["batch_sample"]

    if batch_df is not None:
        req_cols = metadata["raw_feature_cols"]
        missing_cols = [c for c in req_cols if c not in batch_df.columns]
        if missing_cols:
            st.error(f"Uploaded CSV is missing {len(missing_cols)} required columns (e.g., {missing_cols[:5]}).")
        else:
            pipe = models[selected_model]
            probs = pipe.predict_proba(batch_df[req_cols])[:, 1]
            out = batch_df[["loan_amnt", "term_months", "int_rate", "sub_grade", "annual_inc", "dti", "fico_avg"]].copy()
            out["default_prob_%"] = np.round(probs * 100.0, 2)
            out["decision"] = np.where(probs >= active_threshold, "REJECT", "APPROVE")
            if "target" in batch_df.columns:
                out["actual_outcome"] = np.where(batch_df["target"] == 1, "Defaulted", "Fully Paid")

            s1, s2, s3 = st.columns(3)
            s1.metric("Borrowers Scored", f"{len(out):,}")
            s2.metric("Approved", f"{(out['decision'] == 'APPROVE').sum()} ({(out['decision'] == 'APPROVE').mean()*100:.1f}%)")
            s3.metric("Mean Default Risk", f"{probs.mean()*100:.2f}%")

            st.dataframe(out.sort_values("default_prob_%", ascending=False), use_container_width=True, hide_index=True)
            st.download_button(
                "⬇️ Download Scored Portfolio CSV",
                data=out.to_csv(index=False).encode("utf-8"),
                file_name=f"scored_portfolio_{selected_model}.csv",
                mime="text/csv",
            )