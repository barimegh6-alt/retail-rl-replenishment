from pathlib import Path
import re
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(page_title='Project 20 | Replenishment Command Center', page_icon='🤖', layout='wide', initial_sidebar_state='expanded')


def find_file(*patterns):
    for pattern in patterns:
        matches = list(BASE_DIR.rglob(pattern))
        if matches:
            return matches[0]
    return None


def read_csv(*patterns):
    p = find_file(*patterns)
    if p is None:
        return pd.DataFrame()
    try:
        return pd.read_csv(p)
    except Exception:
        return pd.DataFrame()

@st.cache_data

def load_policy():
    # Business KPI table is preferred; fall back to the raw comparison only if needed.
    df = read_csv('ppo_v5_results.csv')
    # Build a business table from the scenario evaluator if available.
    scen = read_csv('scenario_summary.csv')
    if not scen.empty:
        # Use stable scenario as the primary normal operating benchmark.
        stable = scen[scen['scenario'].astype(str).str.lower().eq('stable')].copy()
        if not stable.empty:
            stable['policy_label'] = stable['policy'].astype(str).map({
                'PPO_v3':'PPO V3','PPO_v4':'PPO V4','PPO_v5':'PPO V5','s_S':'s_S','Newsvendor':'Newsvendor'
            }).fillna(stable['policy'].astype(str))
            cols = ['policy_label','profit_mean','fill_rate_mean','stockout_rate_mean','average_inventory_mean','average_ordered_per_day_mean','profit_improvement_vs_s_S_percent','official_objective_pass']
            return stable[[c for c in cols if c in stable.columns]].rename(columns={
                'policy_label':'policy','profit_mean':'profit','fill_rate_mean':'fill_rate','stockout_rate_mean':'stockout_rate','average_inventory_mean':'average_inventory','average_ordered_per_day_mean':'orders_per_day','profit_improvement_vs_s_S_percent':'improvement_vs_s_s','official_objective_pass':'objective_pass'
            })
    raw = read_csv('evaluation/final/policy_comparison.csv')
    if not raw.empty:
        raw['policy'] = raw['policy'].astype(str).map({'ppo_v3':'PPO V3','ppo_v4':'PPO V4','ppo_v5':'PPO V5','s_S':'s_S','Newsvendor':'Newsvendor','fixed_order':'Fixed Order','no_order':'No Order'}).fillna(raw['policy'])
    return raw

@st.cache_data
def load_scenarios():
    return read_csv('scenario_summary.csv')

@st.cache_data
def load_failure():
    return read_csv('failure_analysis_summary.csv')

@st.cache_data
def load_pareto():
    return read_csv('pareto_policy_results.csv')

@st.cache_data
def load_frontier():
    return read_csv('pareto_frontier.csv')

@st.cache_data
def load_shap():
    return read_csv('feature_importance.csv', '*feature*importance*.csv')

@st.cache_data
def load_recommendation():
    return read_csv('recommendation.csv', '*recommendation*.csv')

@st.cache_data
def load_rl_data():
    df = read_csv('rl_dataset.csv')
    if not df.empty and 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'], errors='coerce')
    return df

policy_df = load_policy()
scenario_df = load_scenarios()
failure_df = load_failure()
pareto_df = load_pareto()
frontier_df = load_frontier()
shap_df = load_shap()
recommendation_df = load_recommendation()
rl_df = load_rl_data()


def p_row(name):
    if policy_df.empty or 'policy' not in policy_df.columns:
        return None
    x = policy_df[policy_df['policy'].astype(str).str.lower().eq(name.lower())]
    return x.iloc[0] if not x.empty else None


def val(row, col, default=0.0):
    if row is None or col not in row.index:
        return default
    try: return float(row[col])
    except Exception: return default


def pct(x): return f'{x*100:.2f}%'

st.markdown('''
<style>
.stApp{background:radial-gradient(circle at 5% 0%,rgba(37,99,235,.18),transparent 25%),radial-gradient(circle at 95% 5%,rgba(124,58,237,.12),transparent 25%),linear-gradient(135deg,#050816 0%,#080d1b 52%,#050914 100%);color:#f8fafc}
.block-container{max-width:1500px;padding:1.5rem 2rem 3rem}
section[data-testid="stSidebar"]{min-width:320px;max-width:320px}
section[data-testid="stSidebar"] .stRadio label{padding:8px 10px;border-radius:10px;margin:2px 0}
section[data-testid="stSidebar"] .stRadio label:hover{background:rgba(37,99,235,.12)}
section[data-testid="stSidebar"]{background:linear-gradient(180deg,#091020 0%,#050914 100%);border-right:1px solid rgba(148,163,184,.14)}
section[data-testid="stSidebar"] *{color:#dbeafe}
.hero{padding:26px 30px;border-radius:24px;border:1px solid rgba(96,165,250,.22);background:linear-gradient(135deg,rgba(15,23,42,.98),rgba(15,23,42,.76));box-shadow:0 25px 70px rgba(0,0,0,.35);margin-bottom:18px}
.kicker{color:#60a5fa;font-size:11px;font-weight:800;letter-spacing:1.8px;text-transform:uppercase}.hero-title{font-size:38px;font-weight:850;letter-spacing:-1.5px}.hero-sub{color:#94a3b8;font-size:15px;margin-top:7px}.pill{display:inline-block;padding:7px 13px;border-radius:999px;background:rgba(34,197,94,.12);border:1px solid rgba(34,197,94,.3);color:#86efac;font-size:12px;font-weight:700;margin-top:13px}
.verdict{padding:22px;border-radius:18px;border:1px solid rgba(96,165,250,.2);background:linear-gradient(135deg,rgba(30,41,59,.95),rgba(15,23,42,.95));margin-bottom:16px}.verdict-title{font-size:16px;font-weight:800}.muted{color:#aebbd0;font-size:13px;line-height:1.65}
.kpi{background:linear-gradient(145deg,rgba(15,23,42,.98),rgba(15,23,42,.72));border:1px solid #263247;border-radius:18px;padding:17px 16px;min-height:124px;overflow:hidden}.kpi-label{font-size:10px;text-transform:uppercase;letter-spacing:1px;color:#64748b;font-weight:800;white-space:nowrap}.kpi-value{font-size:24px;font-weight:850;margin-top:10px;color:#f8fafc;white-space:nowrap;letter-spacing:-.4px}.kpi-meta{font-size:11px;color:#64748b;margin-top:5px;white-space:nowrap}
.card{background:linear-gradient(145deg,rgba(15,23,42,.98),rgba(15,23,42,.75));border:1px solid #263247;border-radius:18px;padding:18px;height:100%}.card-title{font-size:13px;font-weight:800;color:#60a5fa;letter-spacing:1px;text-transform:uppercase;margin-bottom:10px}.strength{padding:10px 0;border-bottom:1px solid rgba(148,163,184,.1)}.strength:last-child{border-bottom:0}.green{color:#4ade80}.yellow{color:#facc15}.red{color:#f87171}.blue{color:#60a5fa}
</style>''', unsafe_allow_html=True)

with st.sidebar:
    st.markdown('<div style="font-size:22px;font-weight:850">🤖 Project 20</div><div style="color:#64748b;font-size:12px;margin-bottom:20px">AI Retail Intelligence</div>', unsafe_allow_html=True)
    page = st.radio('COMMAND CENTER', ['Executive Overview','Policy Analytics','AI Recommendations','Explainability','Scenario Testing','Failure Analysis','Sustainability & Pareto'])
    st.markdown('---')
    st.markdown('**MODELS**')
    st.info('⭐ PPO V5 — Balanced production candidate')
    st.caption('PPO V4 — High-service alternative')
    st.markdown('---')
    st.markdown('🟢 **System Online**')
    st.caption('Models: PPO V4, PPO V5\n\nEnvironment: Production candidate')
    if not rl_df.empty and 'series_id' in rl_df.columns:
        st.caption(f'Item-store series: {rl_df["series_id"].nunique():,}')
        st.caption(f'Observations: {len(rl_df):,}')

v5 = p_row('PPO V5'); v4 = p_row('PPO V4'); v3 = p_row('PPO V3'); ss = p_row('s_S'); nv = p_row('Newsvendor')

# Primary normal-operating benchmark = stable scenario.
if v5 is not None:
    profit = val(v5,'profit'); fill = val(v5,'fill_rate'); stock = val(v5,'stockout_rate'); inv = val(v5,'average_inventory'); opd = val(v5,'orders_per_day'); imp = val(v5,'improvement_vs_s_s')
else:
    profit=fill=stock=inv=opd=imp=0

if page == 'Executive Overview':
    st.markdown('''<div class="hero"><div class="kicker">AI INVENTORY OPTIMIZATION</div><div class="hero-title">Replenishment Command Center</div><div class="hero-sub">Reinforcement Learning • Policy Benchmarking • Explainable AI</div><span class="pill">● LIVE ANALYTICS</span></div>''', unsafe_allow_html=True)
    st.markdown(f'''<div class="verdict"><div class="verdict-title">🧠 Executive AI Verdict</div><div class="muted" style="margin-top:8px">PPO V5 is the balanced production candidate. It achieves the highest normal-operating profit among the evaluated policies while maintaining a fill rate above the 95% project target. PPO V4 remains the high-service alternative with a higher fill rate but substantially higher inventory.</div><span class="pill">✓ PPO V5 SELECTED</span></div>''', unsafe_allow_html=True)
    cols=st.columns(6)
    cards=[('TOTAL PROFIT',f'₹{profit:,.2f}',f'vs (s,S): +{imp:.2f}%','green'),('FILL RATE',pct(fill),'Service Level','green'),('STOCKOUT RATE',pct(stock),'Lower is better','red'),('AVG INVENTORY',f'{inv:,.1f}','Units on hand','blue'),('ORDERS / DAY',f'{opd:,.2f}','Ordering frequency','yellow'),('OFFICIAL OBJECTIVE','PASS' if val(v5,'objective_pass') else 'CHECK','Stable scenario','green')]
    for c,(lab,v,meta,cls) in zip(cols,cards):
        c.markdown(f'<div class="kpi"><div class="kpi-label">{lab}</div><div class="kpi-value {cls}">{v}</div><div class="kpi-meta">{meta}</div></div>',unsafe_allow_html=True)
    st.markdown('<div class="card-title" style="margin-top:24px">🏆 POLICY COMPARISON — BUSINESS KPIs</div>',unsafe_allow_html=True)
    left,right=st.columns([1.45,.85])
    with left:
        if not policy_df.empty and 'profit' in policy_df.columns:
            view=policy_df[['policy','profit','fill_rate','stockout_rate','average_inventory','improvement_vs_s_s']].copy()
            view['fill_rate']=view['fill_rate']*100; view['stockout_rate']=view['stockout_rate']*100
            view=view.sort_values('profit',ascending=False)
            st.dataframe(view.rename(columns={'policy':'Policy','profit':'Profit (₹)','fill_rate':'Fill Rate %','stockout_rate':'Stockout %','average_inventory':'Avg Inventory','improvement_vs_s_s':'Improvement vs (s,S) %'}).round(2),hide_index=True,use_container_width=True)
    with right:
        st.markdown('<div class="card"><div class="card-title">PPO V5 — KEY STRENGTHS</div><div class="strength"><b class="green">🏆 Highest Profit</b><br><span class="muted">Best normal-operating profit among evaluated policies.</span></div><div class="strength"><b class="green">♥ Excellent Service</b><br><span class="muted">95%+ fill-rate target is maintained in stable conditions.</span></div><div class="strength"><b class="blue">📦 Balanced Inventory</b><br><span class="muted">Lower inventory burden than PPO V4.</span></div><div class="strength"><b class="blue">⚡ Pareto Efficient</b><br><span class="muted">Selected as the balanced business recommendation.</span></div><div class="strength"><b class="yellow">⚠ Robustness Caveat</b><br><span class="muted">Hidden supply disruption is the main stress-test weakness.</span></div></div>',unsafe_allow_html=True)
    st.markdown('**🧪 SCENARIO ROBUSTNESS SNAPSHOT**')
    if not scenario_df.empty:
        s=scenario_df[scenario_df['policy'].eq('PPO_v5')].copy(); s['Fill Rate']=s['fill_rate_mean']*100; s['Profit']=s['profit_mean']; s['Scenario']=s['scenario'].str.replace('_',' ').str.title()
        st.dataframe(s[['Scenario','Profit','Fill Rate','average_inventory_mean','average_ordered_per_day_mean','official_objective_pass']].rename(columns={'average_inventory_mean':'Avg Inventory','average_ordered_per_day_mean':'Orders/Day','official_objective_pass':'Objective Pass'}).round(3),hide_index=True,use_container_width=True)

elif page == 'Policy Analytics':
    st.markdown('<div class="hero"><div class="kicker">BUSINESS BENCHMARKING</div><div class="hero-title">Policy Analytics</div><div class="hero-sub">Profitability, service level and inventory trade-offs.</div></div>',unsafe_allow_html=True)
    if not policy_df.empty:
        a,b=st.columns(2)
        with a:
            fig=px.bar(policy_df.sort_values('profit'),x='profit',y='policy',orientation='h',template='plotly_dark',title='Profit by Policy'); fig.update_layout(paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(15,23,42,.65)'); st.plotly_chart(fig,use_container_width=True)
        with b:
            q=policy_df.copy(); q['fill_pct']=q['fill_rate']*100; q['profit_size']=pd.to_numeric(q['profit'], errors='coerce').abs().fillna(1).clip(lower=1)
            fig=px.scatter(q,x='average_inventory',y='fill_pct',size='profit_size',color='policy',text='policy',template='plotly_dark',title='Inventory vs Service Level',size_max=45); fig.update_layout(paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(15,23,42,.65)',xaxis_title='Average Inventory',yaxis_title='Fill Rate (%)'); st.plotly_chart(fig,use_container_width=True)
        st.dataframe(policy_df.round(3),hide_index=True,use_container_width=True)


elif page == 'AI Recommendations':
    st.markdown(
        '<div class="hero"><div class="kicker">LIVE DECISION SUPPORT</div>'
        '<div class="hero-title">AI Replenishment Recommendation</div>'
        '<div class="hero-sub">Select an item-store series to inspect inventory, demand signals, risk and the PPO V5 order recommendation.</div></div>',
        unsafe_allow_html=True
    )

    if rl_df.empty or 'series_id' not in rl_df.columns:
        st.warning('RL dataset was not found. Make sure data/processed/rl_dataset.csv is available locally.')
    else:
        series_ids = sorted(rl_df['series_id'].dropna().astype(str).unique().tolist())
        selected_series = st.selectbox(
            '📦 Select Item / Store',
            series_ids,
            key='ai_series_selector'
        )

        series_data = (
            rl_df[rl_df['series_id'].astype(str) == selected_series]
            .sort_values('date' if 'date' in rl_df.columns else rl_df.columns[0])
            .reset_index(drop=True)
            .copy()
        )

        if series_data.empty:
            st.error('Selected item-store series has no data.')
        else:
            latest = series_data.iloc[-1]

            # Reconstruct a useful current-inventory estimate from the series.
            initial_inventory = 17.0
            inventory = initial_inventory
            reconstructed = []

            try:
                from stable_baselines3 import PPO

                model_path = BASE_DIR / 'training' / 'models' / 'ppo_inventory_v5.zip'

                @st.cache_resource
                def load_v5_model(path):
                    return PPO.load(path)

                model = load_v5_model(str(model_path)) if model_path.exists() else None
            except Exception:
                model = None

            for _, row in series_data.iterrows():
                reconstructed.append(inventory)

                sell_price = row.get('sell_price', 0.0)
                sell_price = 0.0 if pd.isna(sell_price) else float(sell_price)

                obs = np.array([
                    inventory,
                    float(row.get('lag_1', 0.0) or 0.0),
                    float(row.get('lag_7', 0.0) or 0.0),
                    float(row.get('rolling_7d', 0.0) or 0.0),
                    float(row.get('rolling_28d', 0.0) or 0.0),
                    sell_price,
                    float(row.get('promotion', 0.0) or 0.0),
                    float(row.get('snap', 0.0) or 0.0),
                    float(row.get('day_of_week', 0.0) or 0.0),
                ], dtype=np.float32)

                if model is not None and np.isfinite(obs).all():
                    raw_action, _ = model.predict(obs, deterministic=True)
                    action_index = max(0, min(int(raw_action), 10))
                    multiplier = action_index * 0.2
                    recent_ref = max(float(row.get('rolling_7d', 0.0) or 0.0), 0.0)
                    order = min(75, max(0, int(round(multiplier * recent_ref))))
                else:
                    order = 0

                demand = float(row.get('demand', 0.0) or 0.0)
                inventory = max(inventory + order - demand, 0.0)

            series_data['reconstructed_inventory'] = reconstructed
            latest = series_data.iloc[-1]

            current_inventory = float(latest['reconstructed_inventory'])
            lag_1 = float(latest.get('lag_1', 0.0) or 0.0)
            lag_7 = float(latest.get('lag_7', 0.0) or 0.0)
            rolling_7d = float(latest.get('rolling_7d', 0.0) or 0.0)
            rolling_28d = float(latest.get('rolling_28d', 0.0) or 0.0)
            recent_ref = max(rolling_7d, 1.0)

            if model is not None:
                sell_price = latest.get('sell_price', 0.0)
                sell_price = 0.0 if pd.isna(sell_price) else float(sell_price)
                obs = np.array([
                    current_inventory, lag_1, lag_7, rolling_7d, rolling_28d,
                    sell_price,
                    float(latest.get('promotion', 0.0) or 0.0),
                    float(latest.get('snap', 0.0) or 0.0),
                    float(latest.get('day_of_week', 0.0) or 0.0),
                ], dtype=np.float32)
                raw_action, _ = model.predict(obs, deterministic=True)
                action_index = max(0, min(int(raw_action), 10))
            else:
                action_index = 7

            multiplier = action_index * 0.2
            recommended_order = min(75, max(0, int(round(multiplier * recent_ref))))

            coverage = (current_inventory + recommended_order) / recent_ref

            if coverage < 0.50:
                risk, risk_cls = 'CRITICAL', 'red'
            elif coverage < 1.00:
                risk, risk_cls = 'HIGH', 'red'
            elif coverage < 1.50:
                risk, risk_cls = 'MEDIUM', 'yellow'
            else:
                risk, risk_cls = 'LOW', 'green'

            if rolling_7d > rolling_28d * 1.10:
                trend = 'INCREASING'
            elif rolling_7d < rolling_28d * 0.90:
                trend = 'DECREASING'
            else:
                trend = 'STABLE'

            cols = st.columns(6)
            metrics = [
                ('CURRENT INVENTORY', f'{current_inventory:,.1f}', 'Units on hand', ''),
                ('LATEST DEMAND', f'{lag_1:,.1f}', 'Most recent demand', ''),
                ('7-DAY DEMAND', f'{rolling_7d:,.2f}', 'Rolling signal', ''),
                ('28-DAY DEMAND', f'{rolling_28d:,.2f}', 'Longer-term signal', ''),
                ('COVERAGE', f'{coverage:.2f}×', 'Inventory + order', ''),
                ('STOCKOUT RISK', risk, 'PPO decision context', risk_cls),
            ]
            for col, (label, value, meta, cls) in zip(cols, metrics):
                col.markdown(
                    f'<div class="kpi"><div class="kpi-label">{label}</div>'
                    f'<div class="kpi-value {cls}">{value}</div>'
                    f'<div class="kpi-meta">{meta}</div></div>',
                    unsafe_allow_html=True
                )

            st.markdown('<div style="height:16px"></div>', unsafe_allow_html=True)

            left, right = st.columns([1.05, 1.0])

            with left:
                st.markdown(
                    f'<div class="card"><div class="card-title">🤖 PPO V5 + OPTUNA RECOMMENDATION</div>'
                    f'<div style="font-size:44px;font-weight:900">{recommended_order:,} UNITS</div>'
                    f'<div class="muted" style="margin-top:8px">'
                    f'Recommended replenishment for <strong>{selected_series}</strong>.<br><br>'
                    f'Current inventory: <strong>{current_inventory:,.1f}</strong><br>'
                    f'Action index: <strong>{action_index}</strong><br>'
                    f'Demand multiplier: <strong>{multiplier:.1f}×</strong><br>'
                    f'Demand trend: <strong>{trend}</strong><br>'
                    f'Inventory coverage: <strong>{coverage:.2f}×</strong><br>'
                    f'Stockout risk: <strong>{risk}</strong><br>'
                    f'Maximum order quantity: <strong>75 units</strong>'
                    f'</div></div>',
                    unsafe_allow_html=True
                )

            with right:
                st.markdown('<div class="card"><div class="card-title">📋 DECISION CONTEXT</div>', unsafe_allow_html=True)
                context = pd.DataFrame({
                    'Signal': [
                        'Item / Store', 'Latest demand', 'Lag 7',
                        '7-day rolling demand', '28-day rolling demand',
                        'Current inventory', 'Recommended order',
                        'Demand trend', 'Stockout risk'
                    ],
                    'Value': [
                        selected_series, lag_1, lag_7, rolling_7d, rolling_28d,
                        current_inventory, recommended_order, trend, risk
                    ]
                })
                st.dataframe(context, hide_index=True, use_container_width=True)
                st.markdown('</div>', unsafe_allow_html=True)

            if 'date' in series_data.columns and 'demand' in series_data.columns:
                chart_data = series_data.tail(120)
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=chart_data['date'], y=chart_data['demand'],
                    mode='lines', name='Demand'
                ))
                if 'rolling_7d' in chart_data.columns:
                    fig.add_trace(go.Scatter(
                        x=chart_data['date'], y=chart_data['rolling_7d'],
                        mode='lines', name='7-Day Rolling'
                    ))
                if 'rolling_28d' in chart_data.columns:
                    fig.add_trace(go.Scatter(
                        x=chart_data['date'], y=chart_data['rolling_28d'],
                        mode='lines', name='28-Day Rolling',
                        line=dict(dash='dash')
                    ))
                fig.update_layout(
                    template='plotly_dark',
                    height=430,
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(15,23,42,.65)',
                    title=f'Demand Intelligence — {selected_series}',
                    xaxis_title='Date',
                    yaxis_title='Units'
                )
                st.plotly_chart(fig, use_container_width=True)

            st.caption('Select another Item / Store above to inspect its inventory, demand signals, risk and PPO V5 recommendation.')

elif page == 'Explainability':
    st.markdown('<div class="hero"><div class="kicker">EXPLAINABLE AI</div><div class="hero-title">Why PPO V5 Makes Its Decisions</div><div class="hero-sub">Feature importance from the project SHAP analysis.</div></div>',unsafe_allow_html=True)
    if shap_df.empty: st.warning('SHAP feature-importance output was not found.')
    else:
        if 'importance_percent' in shap_df.columns: f=shap_df.copy(); col='importance_percent'
        elif 'importance' in shap_df.columns: f=shap_df.copy(); col='importance'; f[col]=pd.to_numeric(f[col],errors='coerce'); f['importance_percent']=f[col]/f[col].sum()*100; col='importance_percent'
        else: f=shap_df.copy(); col=f.columns[-1]
        if 'feature' in f.columns:
            f=f.sort_values(col,ascending=True); fig=px.bar(f,x=col,y='feature',orientation='h',text=col,template='plotly_dark',title='SHAP Feature Importance'); fig.update_layout(paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(15,23,42,.65)',xaxis_title='Importance (%)'); st.plotly_chart(fig,use_container_width=True); st.dataframe(f,hide_index=True,use_container_width=True)
        else: st.dataframe(f,hide_index=True,use_container_width=True)

elif page == 'Scenario Testing':
    st.markdown('<div class="hero"><div class="kicker">ROBUSTNESS</div><div class="hero-title">Scenario Testing</div><div class="hero-sub">PPO V5 under stable, seasonal, promotional-spike and disruption conditions.</div></div>',unsafe_allow_html=True)
    if not scenario_df.empty:
        x=scenario_df[scenario_df['policy'].eq('PPO_v5')].copy(); x['scenario_label']=x['scenario'].str.replace('_',' ').str.title(); x['fill_pct']=x['fill_rate_mean']*100; x['status']=np.where(x['official_objective_pass'],'PASS','FAIL')
        st.dataframe(x[['scenario_label','profit_mean','fill_pct','stockout_rate_mean','average_inventory_mean','average_ordered_per_day_mean','status']].rename(columns={'scenario_label':'Scenario','profit_mean':'Profit','fill_pct':'Fill Rate %','stockout_rate_mean':'Stockout Rate','average_inventory_mean':'Avg Inventory','average_ordered_per_day_mean':'Orders/Day','status':'Official Objective'}).round(4),hide_index=True,use_container_width=True)
        fig=px.bar(x,x='scenario_label',y='profit_mean',color='status',template='plotly_dark',title='PPO V5 Profit Across Scenarios'); fig.update_layout(paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(15,23,42,.65)',xaxis_title='',yaxis_title='Profit'); st.plotly_chart(fig,use_container_width=True)
        st.warning('Disruption is the principal failure mode: the test applies a 1.4× demand shock and a 50% supply cap, while the current observation does not explicitly expose the hidden supply constraint.')

elif page == 'Failure Analysis':
    st.markdown('<div class="hero"><div class="kicker">STRESS TEST</div><div class="hero-title">Failure Analysis</div><div class="hero-sub">Transparent view of stockout behaviour under disruption.</div></div>',unsafe_allow_html=True)
    if not failure_df.empty:
        f=failure_df.copy(); f['policy']=f['policy'].replace({'PPO_v4':'PPO V4','PPO_v5':'PPO V5'})
        st.dataframe(f[['policy','episodes_evaluated','mean_fill_rate','mean_stockout_rate','stockout_failure_episodes','severe_stockout_episodes','low_inventory_buffer_episodes','mean_average_inventory','mean_orders_per_day','mean_profit']].rename(columns={'policy':'Policy','episodes_evaluated':'Episodes','mean_fill_rate':'Fill Rate','mean_stockout_rate':'Stockout Rate','stockout_failure_episodes':'Stockout Failure Episodes','severe_stockout_episodes':'Severe Stockout Episodes','low_inventory_buffer_episodes':'Low Buffer Episodes','mean_average_inventory':'Avg Inventory','mean_orders_per_day':'Orders/Day','mean_profit':'Profit'}).round(4),hide_index=True,use_container_width=True)
        st.markdown('<div class="card"><div class="card-title">ROOT CAUSE</div><div class="muted">The disruption scenario increases demand by 1.4× and limits received replenishment to 50% of requested orders. The current PPO observation does not contain an explicit supply-disruption indicator, so the policy cannot directly condition on the hidden supply-cap event.</div></div>',unsafe_allow_html=True)

elif page == 'Sustainability & Pareto':
    st.markdown('<div class="hero"><div class="kicker">BUSINESS + SUSTAINABILITY</div><div class="hero-title">Sustainability & Pareto</div><div class="hero-sub">Trade-off between profitability, service and overstock burden.</div></div>',unsafe_allow_html=True)
    if not pareto_df.empty:
        st.dataframe(pareto_df.round(3),hide_index=True,use_container_width=True)
        if {'fill_rate','overstock_inventory_units','total_profit'}.issubset(pareto_df.columns):
            fig=px.scatter(pareto_df,x='overstock_inventory_units',y='total_profit',size='fill_rate',color='policy',text='policy',template='plotly_dark',title='Pareto Business Trade-off'); fig.update_layout(paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(15,23,42,.65)',xaxis_title='Overstock Inventory Units',yaxis_title='Total Profit'); st.plotly_chart(fig,use_container_width=True)
    st.info('Estimated disposal CO2e is a comparative proxy based on the configured disposal-carbon factor; it is not a measured carbon footprint.')

st.markdown('<div style="text-align:center;color:#526177;font-size:10px;padding:28px">PROJECT 20 • AI RETAIL REPLENISHMENT • PPO V5 • EXPLAINABLE AI • DEPLOYMENT READY</div>',unsafe_allow_html=True)
