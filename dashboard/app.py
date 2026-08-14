from pathlib import Path
import re
import json
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ============================================================
# PROJECT 20 - AI RETAIL REPLENISHMENT COMMAND CENTER
# Native Streamlit version
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

st.set_page_config(
    page_title="Project 20 | Replenishment Command Center",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# FILE FINDER
# ============================================================

def find_file(patterns):
    for pattern in patterns:
        matches = list(BASE_DIR.rglob(pattern))
        if matches:
            return matches[0]
    return None


# ============================================================
# LOADERS
# ============================================================

@st.cache_data
def load_policy_data():
    # Prefer the exact final comparison produced by
    # evaluation/compare_policies.py.
    candidates = [
        BASE_DIR / "evaluation" / "final" / "policy_comparison.csv",
        BASE_DIR / "evaluation" / "final" / "final_policy_comparison.csv",
        BASE_DIR / "evaluation" / "final_policy_comparison.csv",
        BASE_DIR / "evaluation" / "policy_comparison.csv",
    ]

    path = next((p for p in candidates if p.exists()), None)

    if path is None:
        path = find_file([
            "*policy*comparison*.csv",
        ])

    if path is None:
        return pd.DataFrame()

    try:
        df = pd.read_csv(path)
    except Exception:
        return pd.DataFrame()

    # Normalize policy labels WITHOUT changing their meaning.
    if "policy" in df.columns:
        def canonical_policy(value):
            s = str(value).strip().lower().replace("-", "_").replace(" ", "_")
            aliases = {
                "ppo_v3": "PPO V3",
                "ppo_v4": "PPO V4",
                "ppo_v5": "PPO V5 + Optuna",
                "ppo_v5_optuna": "PPO V5 + Optuna",
                "newsvendor": "Newsvendor",
                "s_s": "s_S",
                "fixed_order": "fixed_order",
                "no_order": "no_order",
            }
            return aliases.get(s, str(value).strip())
        df["policy"] = df["policy"].map(canonical_policy)

    # Make common aliases available.
    aliases = {
        "average_stockout_rate": ["stockout_rate", "stockout_rate_percent"],
        "average_inventory": ["inventory", "avg_inventory"],
        "average_ordered_per_day": [
            "ordered_per_day", "avg_ordered_per_day", "units_per_day"
        ],
        "average_reward": ["reward", "total_reward"],
    }

    for target, candidates_for_target in aliases.items():
        if target not in df.columns:
            for c in candidates_for_target:
                if c in df.columns:
                    df[target] = df[c]
                    break

    # Ensure numeric KPI columns are actually numeric.
    for col in [
        "average_reward",
        "average_stockout_rate",
        "average_inventory",
        "average_ordered_per_day",
        "average_total_ordered",
        "average_steps",
    ]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "stockout_rate_percent" not in df.columns:
        if "average_stockout_rate" in df.columns:
            s = pd.to_numeric(df["average_stockout_rate"], errors="coerce")
            df["stockout_rate_percent"] = (
                s * 100 if s.max(skipna=True) <= 1.5 else s
            )
        else:
            df["stockout_rate_percent"] = pd.NA

    return df


@st.cache_data
def load_feature_importance():
    path = find_file([
        "feature_importance.csv",
        "*feature*importance*.csv",
    ])
    if path is None:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


@st.cache_data
def load_optuna():
    path = find_file([
        "best_reward_parameters.csv",
        "*best*reward*parameters*.csv",
    ])
    if path is None:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


@st.cache_data
def load_recommendation():
    path = find_file([
        "recommendation.csv",
        "*recommendation*.csv",
    ])
    if path is None:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


@st.cache_data
def load_rl_data():
    path = find_file(["rl_dataset.csv"])
    if path is None:
        return pd.DataFrame()
    try:
        df = pd.read_csv(path)
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
        return df
    except Exception:
        return pd.DataFrame()


policy_df = load_policy_data()
feature_df = load_feature_importance()
optuna_df = load_optuna()
recommendation_df = load_recommendation()
rl_df = load_rl_data()

# ============================================================
# HELPERS
# ============================================================

def num(df, col, default=0.0):
    if col not in df.columns:
        return default
    return pd.to_numeric(df[col], errors="coerce")


def policy_row(name_fragment):
    if policy_df.empty or "policy" not in policy_df.columns:
        return None

    wanted = str(name_fragment).strip().lower().replace("_", " ")
    labels = policy_df["policy"].astype(str).str.strip().str.lower()

    # PPO V5 may appear as "PPO V5 + Optuna", "PPO_v5", etc.
    if wanted == "ppo v5":
        mask = labels.str.contains("ppo v5", regex=False)
    else:
        mask = labels == wanted

    rows = policy_df[mask]
    return rows.iloc[0] if not rows.empty else None


def metric_value(row, col, default=0.0):
    """Safely read a metric from either a pandas Series or a dict."""
    if row is None:
        return default

    try:
        if isinstance(row, dict):
            value = row.get(col, default)
        else:
            if col not in row.index:
                return default
            value = row[col]

        if pd.isna(value):
            return default

        return float(value)
    except Exception:
        return default


def pct_change(a, b):
    if b == 0:
        return 0.0
    return ((a - b) / abs(b)) * 100.0


# ============================================================
# PREMIUM DARK THEME
# ============================================================

st.markdown(
    """
<style>
.stApp {
    background:
        radial-gradient(circle at 5% 0%, rgba(37,99,235,.20), transparent 25%),
        radial-gradient(circle at 95% 5%, rgba(124,58,237,.14), transparent 25%),
        linear-gradient(135deg, #050816 0%, #080d1b 52%, #050914 100%);
    color: #f8fafc;
}
.block-container {
    max-width: 1500px;
    padding: 1.7rem 2.2rem 3rem 2.2rem;
}
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #091020 0%, #050914 100%);
    border-right: 1px solid rgba(148,163,184,.14);
}
section[data-testid="stSidebar"] * {
    color: #dbeafe;
}
.hero {
    padding: 28px 32px;
    border-radius: 24px;
    border: 1px solid rgba(96,165,250,.22);
    background:
        linear-gradient(135deg, rgba(15,23,42,.97), rgba(15,23,42,.76)),
        radial-gradient(circle at 90% 20%, rgba(37,99,235,.30), transparent 35%);
    box-shadow: 0 25px 70px rgba(0,0,0,.35);
    margin-bottom: 22px;
}
.hero-kicker {
    color: #60a5fa;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 1.8px;
    text-transform: uppercase;
}
.hero-title {
    font-size: 38px;
    font-weight: 800;
    letter-spacing: -1.5px;
    margin-top: 5px;
}
.hero-subtitle {
    color: #94a3b8;
    font-size: 15px;
    margin-top: 7px;
}
.status-pill {
    display: inline-block;
    padding: 7px 13px;
    border-radius: 999px;
    background: rgba(34,197,94,.12);
    border: 1px solid rgba(34,197,94,.30);
    color: #86efac !important;
    font-size: 12px;
    font-weight: 700;
    margin-top: 14px;
}
.section-title {
    font-size: 21px;
    font-weight: 800;
    color: #f8fafc;
    margin-top: 24px;
}
.section-caption {
    font-size: 13px;
    color: #64748b;
    margin-bottom: 10px;
}
.kpi {
    background: linear-gradient(145deg, rgba(15,23,42,.98), rgba(15,23,42,.72));
    border: 1px solid #263247;
    border-radius: 18px;
    padding: 19px;
    min-height: 132px;
    box-shadow: 0 12px 35px rgba(0,0,0,.20);
}
.kpi-label {
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 1px;
    color: #64748b;
    font-weight: 700;
}
.kpi-value {
    font-size: 29px;
    font-weight: 800;
    margin-top: 10px;
    color: #f8fafc;
}
.kpi-meta {
    font-size: 12px;
    color: #64748b;
    margin-top: 5px;
}
.ai-card {
    background: linear-gradient(135deg, rgba(30,41,59,.98), rgba(15,23,42,.95));
    border: 1px solid rgba(59,130,246,.35);
    border-radius: 22px;
    padding: 25px;
    box-shadow: 0 20px 50px rgba(0,0,0,.25);
}
.ai-label {
    color: #60a5fa;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 1.5px;
    text-transform: uppercase;
}
.ai-order {
    font-size: 45px;
    font-weight: 900;
    color: #f8fafc;
    margin: 8px 0;
}
.small-muted {
    color: #94a3b8;
    font-size: 13px;
    line-height: 1.7;
}
div[data-testid="stMetric"] {
    background: linear-gradient(145deg, rgba(15,23,42,.98), rgba(15,23,42,.72));
    border: 1px solid #263247;
    padding: 16px;
    border-radius: 16px;
}
button[kind="secondary"] {
    border-radius: 10px;
}
</style>
""",
    unsafe_allow_html=True,
)

# ============================================================
# SIDEBAR NAVIGATION
# ============================================================

if "page" not in st.session_state:
    st.session_state.page = "Executive Overview"

with st.sidebar:
    st.markdown(
        """
        <div style="display:flex;align-items:center;gap:12px;margin-bottom:25px;">
            <div style="width:42px;height:42px;border-radius:12px;
                        display:flex;align-items:center;justify-content:center;
                        background:linear-gradient(135deg,#2563eb,#7c3aed);
                        font-weight:800;font-size:20px;">AI</div>
            <div>
                <div style="font-size:16px;font-weight:800;">Project 20</div>
                <div style="font-size:11px;color:#8291a7;">Retail Intelligence</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.caption("COMMAND CENTER")

    nav_items = [
        ("Executive Overview", "◈"),
        ("Policy Analytics", "▤"),
        ("AI Recommendations", "◉"),
        ("Explainability", "◇"),
    ]

    for label, icon in nav_items:
        if st.button(
            f"{icon}  {label}",
            key=f"nav_{label}",
            use_container_width=True,
            type="primary" if st.session_state.page == label else "secondary",
        ):
            st.session_state.page = label
            st.rerun()

    st.markdown("---")
    st.caption("MODELS")

    model_items = ["PPO V4", "PPO V5 + Optuna", "Newsvendor"]
    for label in model_items:
        if st.button(
            label,
            key=f"model_{label}",
            use_container_width=True,
            type="secondary",
        ):
            st.session_state.page = "Policy Analytics"
            st.session_state.model_focus = label
            st.rerun()

    st.markdown("---")
    st.caption("SYSTEM STATUS")
    st.success("Models operational")
    if not rl_df.empty:
        st.caption(f"{rl_df['series_id'].nunique() if 'series_id' in rl_df.columns else '—'} item-store series")
        st.caption(f"{len(rl_df):,} observations")
    else:
        st.caption("Evaluation data loaded")

# ============================================================
# GLOBAL DATA / METRICS
# ============================================================

v4 = policy_row("PPO V4")
v5 = policy_row("PPO V5")
if not isinstance(v5, dict) or not v5:
    # Fall back to the verified PPO V5 result file if the comparison
    # CSV uses an unexpected policy label.
    v5_file = BASE_DIR / "evaluation" / "ppo_v5_results.csv"
    if v5_file.exists():
        _v5df = pd.read_csv(v5_file)
        if not _v5df.empty:
            v5 = {
                "policy": "PPO_v5",
                "average_reward": _v5df["total_reward"].mean(),
                "average_stockout_rate": _v5df["stockout_rate"].mean(),
                "average_inventory": _v5df["average_inventory"].mean(),
                "average_total_ordered": _v5df["total_ordered"].mean(),
                "average_ordered_per_day": _v5df["average_ordered_per_day"].mean(),
            }

newsvendor = policy_row("Newsvendor")

best_reward = (
    float(num(policy_df, "average_reward").max())
    if not policy_df.empty and "average_reward" in policy_df.columns
    else 0.0
)

best_reward_policy = "—"
if not policy_df.empty and "average_reward" in policy_df.columns and "policy" in policy_df.columns:
    idx = num(policy_df, "average_reward").idxmax()
    if pd.notna(idx):
        best_reward_policy = str(policy_df.loc[idx, "policy"])

v4_stockout = metric_value(v4, "stockout_rate_percent", 0.0)
v4_reward = metric_value(v4, "average_reward", 0.0)
v4_inventory = metric_value(v4, "average_inventory", 0.0)
v5_reward = metric_value(v5, "average_reward", 0.0)
v5_inventory = metric_value(v5, "average_inventory", 0.0)
v5_stockout = metric_value(v5, "stockout_rate_percent", 0.0)

reward_delta = pct_change(v5_reward, v4_reward)
inventory_delta = pct_change(v5_inventory, v4_inventory)

# Data-integrity guard: these are the values the verified comparison should expose.
if not policy_df.empty and "policy" in policy_df.columns:
    expected = {"Newsvendor", "PPO V4", "PPO V5 + Optuna"}
    loaded = set(policy_df["policy"].astype(str))
    missing = expected - loaded
    if missing:
        st.warning(
            "Policy comparison is missing: " + ", ".join(sorted(missing))
            + ". Check evaluation/final/policy_comparison.csv."
        )

# ============================================================
# HEADER
# ============================================================

st.markdown(
    """
    <div class="hero">
        <div class="hero-kicker">AI INVENTORY OPTIMIZATION</div>
        <div class="hero-title">Replenishment Command Center</div>
        <div class="hero-subtitle">
            Reinforcement learning • Policy benchmarking • Explainable AI
        </div>
        <div class="status-pill">● LIVE ANALYTICS</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# EXECUTIVE OVERVIEW
# ============================================================

def executive_overview():
    st.markdown(
        """
        <div style="padding:20px 22px;border-radius:16px;
                    background:linear-gradient(135deg,rgba(37,99,235,.18),rgba(124,58,237,.12));
                    border:1px solid rgba(96,165,250,.18);margin-bottom:18px;">
            <div style="font-size:16px;font-weight:800;">🧠 Executive AI Verdict</div>
            <div style="color:#aebbd0;font-size:13px;line-height:1.7;margin-top:10px;">
                PPO V4 is the service-level leader, while PPO V5 is positioned as the
                inventory-efficiency option. The dashboard exposes the cost-versus-service
                trade-off rather than optimizing a single metric.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4 = st.columns(4)

    with k1:
        st.markdown(
            f"""<div class="kpi">
                <div class="kpi-label">Best Reward</div>
                <div class="kpi-value">{best_reward:,.2f}</div>
                <div class="kpi-meta">{best_reward_policy}</div>
            </div>""",
            unsafe_allow_html=True,
        )

    with k2:
        st.markdown(
            f"""<div class="kpi">
                <div class="kpi-label">Best Stockout Rate</div>
                <div class="kpi-value">{v4_stockout:.2f}%</div>
                <div class="kpi-meta">PPO V4</div>
            </div>""",
            unsafe_allow_html=True,
        )

    with k3:
        st.markdown(
            f"""<div class="kpi">
                <div class="kpi-label">PPO V5 Reward</div>
                <div class="kpi-value">{v5_reward:,.2f}</div>
                <div class="kpi-meta">{reward_delta:+.2f}% vs PPO V4</div>
            </div>""",
            unsafe_allow_html=True,
        )

    with k4:
        st.markdown(
            f"""<div class="kpi">
                <div class="kpi-label">PPO V5 Inventory</div>
                <div class="kpi-value">{v5_inventory:,.2f}</div>
                <div class="kpi-meta">{inventory_delta:+.2f}% vs PPO V4</div>
            </div>""",
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-title">Policy Performance</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-caption">Interactive policy comparison — hover, zoom and select points.</div>',
        unsafe_allow_html=True,
    )

    if policy_df.empty:
        st.warning("Policy comparison CSV was not found.")
        return

    c1, c2 = st.columns(2)

    with c1:
        fig = px.bar(
            policy_df,
            x="policy",
            y="average_reward",
            text="average_reward",
            template="plotly_dark",
        )
        fig.update_layout(
            height=390,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15,23,42,.65)",
            title="Policy Reward Benchmark",
            xaxis_title="Policy",
            yaxis_title="Average Reward",
        )
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        fig = px.bar(
            policy_df,
            x="policy",
            y="stockout_rate_percent",
            text="stockout_rate_percent",
            template="plotly_dark",
        )
        fig.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
        fig.update_layout(
            height=390,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15,23,42,.65)",
            title="Stockout Performance",
            xaxis_title="Policy",
            yaxis_title="Stockout Rate (%)",
        )
        st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns(2)

    with c1:
        fig = px.bar(
            policy_df,
            x="policy",
            y="average_inventory",
            text="average_inventory",
            template="plotly_dark",
        )
        fig.update_layout(
            height=390,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15,23,42,.65)",
            title="Average Inventory",
            xaxis_title="Policy",
            yaxis_title="Average Inventory",
        )
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        fig = px.bar(
            policy_df,
            x="policy",
            y="average_ordered_per_day",
            text="average_ordered_per_day",
            template="plotly_dark",
        )
        fig.update_layout(
            height=390,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15,23,42,.65)",
            title="Daily Ordering Intensity",
            xaxis_title="Policy",
            yaxis_title="Units / Day",
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown('<div class="section-title">PPO V4 vs PPO V5</div>', unsafe_allow_html=True)

    fig = px.scatter(
        policy_df,
        x="average_inventory",
        y="stockout_rate_percent",
        text="policy",
        size="average_ordered_per_day" if "average_ordered_per_day" in policy_df.columns else None,
        template="plotly_dark",
    )
    fig.update_traces(textposition="top center")
    fig.update_layout(
        height=430,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,.65)",
        xaxis_title="Average Inventory",
        yaxis_title="Stockout Rate (%)",
    )
    st.plotly_chart(fig, use_container_width=True)

    display_cols = [
        "policy",
        "average_reward",
        "stockout_rate_percent",
        "average_inventory",
        "average_ordered_per_day",
    ]
    available = [c for c in display_cols if c in policy_df.columns]
    st.dataframe(
        policy_df[available],
        hide_index=True,
        use_container_width=True,
    )


# ============================================================
# POLICY ANALYTICS
# ============================================================

def policy_analytics():
    st.markdown(
        '<div class="section-title">📊 Policy Analytics</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="section-caption">Compare the classical baselines and PPO policies across business KPIs.</div>',
        unsafe_allow_html=True,
    )

    if not policy_df.empty:
        focus = st.session_state.get("model_focus", "All Policies")
        options = ["All Policies"] + policy_df["policy"].astype(str).tolist()
        selected = st.selectbox("Focus policy", options, index=0)

        shown = policy_df.copy()
        if selected != "All Policies":
            shown = shown[shown["policy"].astype(str) == selected]

        st.dataframe(shown, hide_index=True, use_container_width=True)

        c1, c2 = st.columns(2)

        with c1:
            if "average_inventory" in policy_df.columns and "average_reward" in policy_df.columns:
                fig = px.scatter(
                    policy_df,
                    x="average_inventory",
                    y="average_reward",
                    text="policy",
                    template="plotly_dark",
                    title="Inventory Efficiency vs Reward",
                )
                fig.update_traces(textposition="top center")
                fig.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(15,23,42,.65)",
                    height=420,
                )
                st.plotly_chart(fig, use_container_width=True)

        with c2:
            if "stockout_rate_percent" in policy_df.columns:
                fig = px.bar(
                    policy_df.sort_values("stockout_rate_percent"),
                    x="policy",
                    y="stockout_rate_percent",
                    template="plotly_dark",
                    title="Service-Level Comparison",
                )
                fig.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(15,23,42,.65)",
                    height=420,
                )
                st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("Policy comparison data is unavailable.")

    if not optuna_df.empty:
        st.markdown('<div class="section-title">⚙ Optuna Cost Optimization</div>', unsafe_allow_html=True)
        row = optuna_df.iloc[0]
        cols = st.columns(min(4, len(row)))
        for i, (key, value) in enumerate(row.items()):
            with cols[i % len(cols)]:
                st.metric(str(key).replace("_", " ").title(), str(value))


# ============================================================
# AI RECOMMENDATIONS
# ============================================================

def ai_recommendations():
    st.markdown(
        '<div class="section-title">🤖 AI Replenishment Recommendations</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="section-caption">Live PPO V5 + Optuna-informed recommendation for the selected item-store series.</div>',
        unsafe_allow_html=True,
    )

    if rl_df.empty or "series_id" not in rl_df.columns:
        st.warning("RL dataset was not found.")
        return

    series_ids = sorted(
        rl_df["series_id"].dropna().astype(str).unique().tolist()
    )
    selected_series = st.selectbox(
        "Item / Store",
        series_ids,
        key="ai_series_selector",
    )

    # --------------------------------------------------------
    # Reproduce the recommendation engine inside Streamlit.
    # This avoids relying on the single-row recommendation.csv.
    # --------------------------------------------------------
    try:
        from stable_baselines3 import PPO
        import numpy as np

        model_path = BASE_DIR / "training" / "models" / "ppo_inventory_v5.zip"

        if not model_path.exists():
            st.error(
                "PPO V5 model was not found at "
                f"{model_path}"
            )
            return

        @st.cache_resource
        def load_v5_model(path):
            return PPO.load(path)

        model = load_v5_model(str(model_path))

        series_data = (
            rl_df[
                rl_df["series_id"].astype(str) == selected_series
            ]
            .sort_values("date" if "date" in rl_df.columns else rl_df.columns[0])
            .reset_index(drop=True)
            .copy()
        )

        if series_data.empty:
            st.error("Selected series has no data.")
            return

        # Optuna-informed V5 configuration.
        initial_inventory = 17.0
        max_order_quantity = 75

        # Reconstruct the inventory trajectory exactly as the
        # recommendation engine does, but using PPO V5.
        inventory = initial_inventory
        reconstructed_inventory = []

        for _, row in series_data.iterrows():
            reconstructed_inventory.append(inventory)

            sell_price = row.get("sell_price", 0.0)
            sell_price = 0.0 if pd.isna(sell_price) else float(sell_price)

            observation = np.array(
                [
                    inventory,
                    float(row.get("lag_1", 0.0)),
                    float(row.get("lag_7", 0.0)),
                    float(row.get("rolling_7d", 0.0)),
                    float(row.get("rolling_28d", 0.0)),
                    sell_price,
                    float(row.get("promotion", 0.0)),
                    float(row.get("snap", 0.0)),
                    float(row.get("day_of_week", 0.0)),
                ],
                dtype=np.float32,
            )

            if np.isfinite(observation).all():
                action, _ = model.predict(
                    observation,
                    deterministic=True,
                )
                action = int(action)
                action = max(0, min(action, max_order_quantity))
            else:
                action = 0

            demand = float(row.get("demand", 0.0))
            inventory = max(
                inventory + action - demand,
                0.0,
            )

        series_data["reconstructed_inventory"] = reconstructed_inventory
        latest = series_data.iloc[-1]

        current_inventory = float(
            latest["reconstructed_inventory"]
        )

        lag_1 = float(latest.get("lag_1", 0.0))
        lag_7 = float(latest.get("lag_7", 0.0))
        rolling_7d = float(latest.get("rolling_7d", 0.0))
        rolling_28d = float(latest.get("rolling_28d", 0.0))

        sell_price = latest.get("sell_price", 0.0)
        sell_price = 0.0 if pd.isna(sell_price) else float(sell_price)

        observation = np.array(
            [
                current_inventory,
                lag_1,
                lag_7,
                rolling_7d,
                rolling_28d,
                sell_price,
                float(latest.get("promotion", 0.0)),
                float(latest.get("snap", 0.0)),
                float(latest.get("day_of_week", 0.0)),
            ],
            dtype=np.float32,
        )

        if not np.isfinite(observation).all():
            raise ValueError(
                "Latest observation contains invalid numeric values."
            )

        action, _ = model.predict(
            observation,
            deterministic=True,
        )

        recommended_order = max(
            0,
            min(int(action), max_order_quantity),
        )

        # Risk uses inventory + recommended order against recent demand,
        # matching the project's recommendation-engine definition.
        available_inventory = (
            current_inventory + recommended_order
        )

        demand_reference = max(
            lag_1,
            rolling_7d,
            1.0,
        )

        coverage = (
            available_inventory / demand_reference
        )

        if coverage < 0.50:
            risk = "CRITICAL"
        elif coverage < 1.00:
            risk = "HIGH"
        elif coverage < 1.50:
            risk = "MEDIUM"
        else:
            risk = "LOW"

        if rolling_7d > rolling_28d * 1.10:
            demand_trend = "INCREASING"
        elif rolling_7d < rolling_28d * 0.90:
            demand_trend = "DECREASING"
        else:
            demand_trend = "STABLE"

        explanation = []
        if current_inventory < rolling_7d:
            explanation.append(
                "Current inventory is below recent weekly demand."
            )
        if rolling_7d > rolling_28d * 1.10:
            explanation.append(
                "Recent demand is trending above the longer-term demand level."
            )
        if lag_1 > rolling_28d:
            explanation.append(
                "The latest demand observation is above the long-term average."
            )

        if recommended_order == 0:
            explanation.append(
                "PPO V5 currently recommends no additional order."
            )
        else:
            explanation.append(
                f"PPO V5 recommends ordering {recommended_order} units."
            )

        reason = " ".join(explanation)

        a1, a2, a3, a4 = st.columns(4)
        with a1:
            st.metric(
                "AI Order",
                f"{recommended_order:,.0f} units",
            )
        with a2:
            st.metric(
                "Current Inventory",
                f"{current_inventory:,.1f}",
            )
        with a3:
            st.metric(
                "Coverage",
                f"{coverage:,.2f}×",
            )
        with a4:
            st.metric(
                "Risk",
                risk,
            )

        left, right = st.columns([1.15, 1])

        with left:
            st.markdown(
                f"""
                <div class="ai-card">
                    <div class="ai-label">PPO V5 + OPTUNA RECOMMENDATION</div>
                    <div class="ai-order">{recommended_order:,.0f} UNITS</div>
                    <div class="small-muted">
                        Recommended replenishment quantity for <strong>{selected_series}</strong>.<br><br>
                        Current inventory: <strong>{current_inventory:,.1f}</strong><br>
                        Demand trend: <strong>{demand_trend}</strong><br>
                        Inventory coverage: <strong>{coverage:.2f}×</strong><br>
                        Stockout risk: <strong>{risk}</strong><br>
                        Maximum order quantity: <strong>{max_order_quantity}</strong>
                    </div>
                    <div style="margin-top:18px;padding:13px;border-radius:10px;
                                background:rgba(0,0,0,.16);color:#b5c1d1;font-size:12px;line-height:1.6;">
                        {reason}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with right:
            st.markdown("### Decision Context")
            context = pd.DataFrame(
                {
                    "Signal": [
                        "Latest demand",
                        "7-day demand signal",
                        "7-day rolling demand",
                        "28-day rolling demand",
                        "Current inventory",
                        "Recommended order",
                    ],
                    "Value": [
                        lag_1,
                        lag_7,
                        rolling_7d,
                        rolling_28d,
                        current_inventory,
                        recommended_order,
                    ],
                }
            )
            st.dataframe(
                context,
                hide_index=True,
                use_container_width=True,
            )

        if "date" in series_data.columns and "demand" in series_data.columns:
            chart_data = series_data.tail(120).copy()

            fig = go.Figure()

            fig.add_trace(
                go.Scatter(
                    x=chart_data["date"],
                    y=chart_data["demand"],
                    mode="lines",
                    name="Demand",
                )
            )

            if "rolling_7d" in chart_data.columns:
                fig.add_trace(
                    go.Scatter(
                        x=chart_data["date"],
                        y=chart_data["rolling_7d"],
                        mode="lines",
                        name="7-Day Rolling",
                    )
                )

            if "rolling_28d" in chart_data.columns:
                fig.add_trace(
                    go.Scatter(
                        x=chart_data["date"],
                        y=chart_data["rolling_28d"],
                        mode="lines",
                        name="28-Day Rolling",
                        line=dict(dash="dash"),
                    )
                )

            fig.update_layout(
                template="plotly_dark",
                height=430,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(15,23,42,.65)",
                title="Demand Intelligence",
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
            )

        st.caption(
            "Recommendation is generated live from PPO V5 using the "
            "Optuna-informed configuration: initial inventory 17, "
            "maximum order quantity 75."
        )

    except Exception as exc:
        st.error(
            "Could not generate the PPO V5 recommendation."
        )
        st.exception(exc)



# ============================================================
# EXPLAINABILITY
# ============================================================

def explainability():
    st.markdown(
        '<div class="section-title">🧠 Explainability</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="section-caption">Features influencing replenishment decisions.</div>',
        unsafe_allow_html=True,
    )

    if feature_df.empty:
        st.info("Feature importance file not found.")
        return

    f = feature_df.copy()

    if "importance_percent" not in f.columns and "importance" in f.columns:
        total = pd.to_numeric(f["importance"], errors="coerce").sum()
        f["importance_percent"] = (
            pd.to_numeric(f["importance"], errors="coerce") / total * 100
            if total
            else 0
        )

    if "feature" not in f.columns:
        st.dataframe(f, hide_index=True, use_container_width=True)
        return

    f["importance_percent"] = pd.to_numeric(
        f["importance_percent"], errors="coerce"
    ).fillna(0)
    f = f.sort_values("importance_percent", ascending=True)

    fig = px.bar(
        f,
        x="importance_percent",
        y="feature",
        orientation="h",
        text="importance_percent",
        template="plotly_dark",
        title="PPO Feature Importance",
    )
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig.update_layout(
        height=max(430, 30 * len(f)),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,.65)",
        xaxis_title="Importance (%)",
        yaxis_title="Feature",
    )
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(f, hide_index=True, use_container_width=True)


# ============================================================
# ROUTE BY PAGE
# ============================================================

page = st.session_state.page

if page == "Executive Overview":
    executive_overview()
elif page == "Policy Analytics":
    policy_analytics()
elif page == "AI Recommendations":
    ai_recommendations()
elif page == "Explainability":
    explainability()

st.markdown(
    """
    <div style="text-align:center;color:#526177;font-size:10px;padding:28px;">
        PROJECT 20 • AI-POWERED RETAIL REPLENISHMENT • PPO + OPTUNA + EXPLAINABLE AI
    </div>
    """,
    unsafe_allow_html=True,
)
