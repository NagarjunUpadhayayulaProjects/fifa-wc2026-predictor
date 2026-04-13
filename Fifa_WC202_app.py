"""
FIFA World Cup 2026 — Match Predictor & Tournament Simulator
Complete Streamlit Deployment App
========================================
Run: streamlit run fifa_wc2026_app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import random
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from collections import defaultdict

# ══════════════════════════════════════════════════════════════
# PAGE CONFIGURATION
# ══════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="FIFA WC 2026 Predictor",
    page_icon="🏆",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ══════════════════════════════════════════════════════════════
# CUSTOM CSS
# ══════════════════════════════════════════════════════════════
st.markdown("""
<style>
    .header-box {
        background: linear-gradient(135deg, #1a5e38, #2d8a52);
        padding: 1.5rem 2rem;
        border-radius: 12px;
        color: white;
        margin-bottom: 1.5rem;
        text-align: center;
    }
    .metric-card {
        background: #f0f7f3;
        border: 1px solid #1a5e38;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
    }
    .predict-box {
        background: #f9f9f9;
        border-left: 4px solid #1a5e38;
        padding: 1rem 1.5rem;
        border-radius: 0 8px 8px 0;
        margin: 0.5rem 0;
    }
    .winner-box {
        background: linear-gradient(135deg, #c8a832, #e6c040);
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
        color: white;
        font-size: 1.2rem;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════
# LOAD DATA & MODEL
# ══════════════════════════════════════════════════════════════
@st.cache_resource
def load_model():
    return joblib.load('wc2026_model.pkl')

@st.cache_data
def load_all_data():
    teams   = pd.read_csv('teams.csv')
    matches = pd.read_csv('matches.csv')
    cities  = pd.read_csv('host_cities.csv')
    stages  = pd.read_csv('tournament_stages.csv')
    wc_data = pd.read_csv('wcmatches.csv')
    results = pd.read_csv('results.csv')
    rank_raw= pd.read_csv('fifa_ranking-2024-06-20.csv')
    return teams, matches, cities, stages, wc_data, results, rank_raw

@st.cache_data
def prepare_teams(teams, rank_raw):
    rank_raw = rank_raw.copy()
    rank_raw['rank_date'] = pd.to_datetime(rank_raw['rank_date'])
    latest_date = rank_raw['rank_date'].max()
    latest_rank = rank_raw[rank_raw['rank_date']==latest_date][
        ['rank','country_full']].rename(
        columns={'rank':'fifa_rank','country_full':'team_name'})
    name_map = {
        'Korea Republic': 'South Korea',
        'Curacao':        'Curaçao',
        'Cape Verde':     'Cabo Verde',
        "Cote d'Ivoire":  "Côte d'Ivoire"
    }
    latest_rank['team_name'] = latest_rank['team_name'].replace(name_map)
    teams = teams.merge(latest_rank, on='team_name', how='left')
    teams.loc[teams['team_name']=='South Korea','fifa_rank'] = 22.0
    teams.loc[teams['team_name']=='Curaçao','fifa_rank']    = 87.0
    teams['fifa_rank'] = teams['fifa_rank'].fillna(50.0)
    return teams

@st.cache_data
def build_team_matches(results):
    results = results.copy()
    results['date'] = pd.to_datetime(results['date'])
    results = results.dropna(subset=['home_score','away_score'])
    results_sorted = results.sort_values('date').reset_index(drop=True)
    team_matches = defaultdict(list)
    for _, row in results_sorted.iterrows():
        h, a = row['home_team'], row['away_team']
        team_matches[h].append({
            'date':           row['date'],
            'goals_scored':   row['home_score'],
            'goals_conceded': row['away_score'],
            'won':    1 if row['home_score'] > row['away_score'] else 0,
            'drew':   1 if row['home_score'] == row['away_score'] else 0,
            'points': 3 if row['home_score'] > row['away_score'] else
                     (1 if row['home_score'] == row['away_score'] else 0)
        })
        team_matches[a].append({
            'date':           row['date'],
            'goals_scored':   row['away_score'],
            'goals_conceded': row['home_score'],
            'won':    1 if row['away_score'] > row['home_score'] else 0,
            'drew':   1 if row['home_score'] == row['away_score'] else 0,
            'points': 3 if row['away_score'] > row['home_score'] else
                     (1 if row['home_score'] == row['away_score'] else 0)
        })
    for team in team_matches:
        team_matches[team].sort(key=lambda x: x['date'])
    return dict(team_matches)

@st.cache_data
def build_wc_appearances(wc_data):
    wc_appearances = {}
    for team in wc_data['home_team'].unique():
        wc_appearances[team] = int(
            wc_data[wc_data['home_team']==team]['year'].nunique())
    for team in wc_data['away_team'].unique():
        wc_appearances[team] = max(
            wc_appearances.get(team, 0),
            int(wc_data[wc_data['away_team']==team]['year'].nunique()))
    return wc_appearances

# ══════════════════════════════════════════════════════════════
# FEATURE HELPERS
# ══════════════════════════════════════════════════════════════
FEATURES = [
    'home_rank', 'away_rank', 'ranking_diff', 'strength_diff',
    'h2h_win_rate', 'neutral',
    'home_form_pts', 'home_form_gf', 'home_form_ga', 'home_form_wr',
    'away_form_pts', 'away_form_gf', 'away_form_ga', 'away_form_wr',
    'form_pts_diff', 'form_gf_diff', 'form_ga_diff'
]

NOW = pd.Timestamp('2026-06-01')

def get_form(team, team_matches, before_date=NOW, n=5):
    history = [m for m in team_matches.get(team, [])
               if m['date'] < before_date]
    recent = history[-n:] if len(history) >= n else history
    if not recent:
        return {'form_pts':1.5,'form_gf':1.2,'form_ga':1.2,'form_wr':0.33}
    return {
        'form_pts': round(np.mean([m['points']         for m in recent]), 3),
        'form_gf':  round(np.mean([m['goals_scored']   for m in recent]), 3),
        'form_ga':  round(np.mean([m['goals_conceded'] for m in recent]), 3),
        'form_wr':  round(np.mean([m['won']            for m in recent]), 3)
    }

def get_h2h(home, away, wc_data):
    mask = (
        ((wc_data['home_team']==home) & (wc_data['away_team']==away)) |
        ((wc_data['home_team']==away) & (wc_data['away_team']==home))
    )
    past = wc_data[mask]
    if len(past) == 0: return 0.5
    hw = (((past['home_team']==home) & (past['outcome']=='H')).sum() +
          ((past['away_team']==home) & (past['outcome']=='A')).sum())
    return round(hw / len(past), 3)

def predict_match(home_team, away_team, teams, wc_data, team_matches,
                  model, neutral=1):
    h = teams[teams['team_name'] == home_team]
    a = teams[teams['team_name'] == away_team]
    if h.empty or a.empty: return None

    hr  = float(h['fifa_rank'].values[0])
    ar  = float(a['fifa_rank'].values[0])
    if hr <= 0: hr = 100
    if ar <= 0: ar = 100

    h2h = get_h2h(home_team, away_team, wc_data)
    hf  = get_form(home_team, team_matches)
    af  = get_form(away_team, team_matches)

    values = [
        hr, ar, hr-ar, (1/hr)-(1/ar),
        h2h, neutral,
        hf['form_pts'], hf['form_gf'], hf['form_ga'], hf['form_wr'],
        af['form_pts'], af['form_gf'], af['form_ga'], af['form_wr'],
        hf['form_pts']-af['form_pts'],
        hf['form_gf'] -af['form_gf'],
        hf['form_ga'] -af['form_ga'],
    ]
    feat  = pd.DataFrame([values], columns=FEATURES)
    probs = model.predict_proba(feat)[0]
    return dict(zip(model.classes_, probs))

# ══════════════════════════════════════════════════════════════
# LOAD EVERYTHING
# ══════════════════════════════════════════════════════════════
try:
    model = load_model()
    teams_raw, matches, cities, stages, wc_data, results, rank_raw = load_all_data()
    teams        = prepare_teams(teams_raw, rank_raw)
    team_matches = build_team_matches(results)
    wc_appearances = build_wc_appearances(wc_data)
    confirmed    = teams[teams['is_placeholder']==False].copy()
    conf_list    = sorted(confirmed['team_name'].tolist())
    data_loaded  = True
except Exception as e:
    data_loaded = False
    st.error(f"Error loading data: {e}")
    st.stop()

# ══════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("### 🏆 FIFA WC 2026")
    st.markdown("**ML Match Predictor**")
    st.divider()
    st.markdown("**Model Info**")
    st.markdown("- Algorithm: Gradient Boosting")
    st.markdown("- Training: 10,630 matches")
    st.markdown("- Features: 17")
    st.markdown("- Calibrated probabilities: ✓")
    st.markdown("- WC 2022 validated: ✓")
    st.divider()
    st.markdown("**Data Sources**")
    st.markdown("- FIFA Rankings Jun 2024")
    st.markdown("- WC History 1930–2022")
    st.markdown("- Intl Results 1993–2024")
    st.divider()
    st.markdown("**Tournament Dates**")
    st.markdown("🗓️ Jun 11 – Jul 19, 2026")
    st.markdown("🌎 USA · Canada · Mexico")
    st.markdown("🏟️ 16 Host Cities")

# ══════════════════════════════════════════════════════════════
# HEADER
# ══════════════════════════════════════════════════════════════
st.markdown("""
<div class="header-box">
    <h1 style="margin:0; font-size:2rem;">🏆 FIFA World Cup 2026</h1>
    <p style="margin:6px 0 0; opacity:0.9; font-size:1rem;">
        ML-Powered Match Predictor & Tournament Simulator
        &nbsp;·&nbsp; 48 Teams &nbsp;·&nbsp; 104 Matches &nbsp;·&nbsp; 16 Cities
    </p>
</div>
""", unsafe_allow_html=True)

# ── Top stats row
c1, c2, c3, c4 = st.columns(4)
c1.metric("Training Matches", "10,630")
c2.metric("Model Accuracy", "57–61%")
c3.metric("WC 2022 Accuracy", "45.3%")
c4.metric("Features", "17")

st.divider()

# ══════════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════════
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "⚽ Match Predictor",
    "🏆 Tournament Simulation",
    "📊 Group Stage Predictions",
    "🗺️ Tournament Info",
    "📈 Model Performance"
])

# ══════════════════════════════════════════════════════════════
# TAB 1 — MATCH PREDICTOR
# ══════════════════════════════════════════════════════════════
with tab1:
    st.subheader("Predict Any Match Outcome")
    st.caption("Uses Gradient Boosting trained on 10,630 real competitive matches (1993–2024)")

    col1, col2, col3 = st.columns(3)
    with col1:
        home = st.selectbox("🟢 Home Team", conf_list,
                            index=conf_list.index('France') if 'France' in conf_list else 0)
    with col2:
        away_opts = [t for t in conf_list if t != home]
        default_away = away_opts.index('Argentina') if 'Argentina' in away_opts else 0
        away = st.selectbox("🔴 Away Team", away_opts, index=default_away)
    with col3:
        venue = st.selectbox("🏟️ Venue", cities['city_name'].tolist())
        neutral = st.checkbox("Neutral Venue", value=True)

    if st.button("🔮 Predict Match Outcome", type="primary",
                 use_container_width=True):
        with st.spinner("Predicting..."):
            result = predict_match(home, away, teams, wc_data,
                                   team_matches, model, int(neutral))

        if result:
            hw = result.get('home_win', 0)
            dr = result.get('draw', 0)
            aw = result.get('away_win', 0)
            predicted = max(result, key=result.get)

            st.divider()

            # Metric cards
            m1, m2, m3 = st.columns(3)
            m1.metric(f"🟢 {home} Win", f"{hw*100:.1f}%",
                      delta="Favoured ✓" if hw == max(hw,dr,aw) else None)
            m2.metric("🟡 Draw", f"{dr*100:.1f}%",
                      delta="Favoured ✓" if dr == max(hw,dr,aw) else None)
            m3.metric(f"🔴 {away} Win", f"{aw*100:.1f}%",
                      delta="Favoured ✓" if aw == max(hw,dr,aw) else None)

            # Predicted outcome
            label = predicted.replace('home_win', f'{home} Win')\
                             .replace('away_win', f'{away} Win')\
                             .replace('draw', 'Draw')\
                             .replace('_', ' ').title()
            st.success(f"**Predicted Outcome: {label}**")

            # Probability bar chart
            fig, ax = plt.subplots(figsize=(9, 2.5))
            labels = [f'{home} Win', 'Draw', f'{away} Win']
            values = [hw*100, dr*100, aw*100]
            bar_colors = ['#1a5e38', '#c8a832', '#c0392b']
            bars = ax.barh(labels, values, color=bar_colors, height=0.5)
            for bar, val in zip(bars, values):
                ax.text(bar.get_width()+0.5,
                        bar.get_y()+bar.get_height()/2,
                        f'{val:.1f}%', va='center', fontweight='bold')
            ax.set_xlim(0, 105)
            ax.set_xlabel('Probability (%)')
            ax.set_title(f'{home} vs {away} — Outcome Probabilities',
                         fontweight='bold')
            ax.spines[['top','right','left']].set_visible(False)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

            # Match details
            hr = float(teams[teams['team_name']==home]['fifa_rank'].values[0])
            ar = float(teams[teams['team_name']==away]['fifa_rank'].values[0])
            h2h = get_h2h(home, away, wc_data)
            hf  = get_form(home, team_matches)
            af  = get_form(away, team_matches)

            st.divider()
            d1, d2, d3 = st.columns(3)
            with d1:
                st.markdown("**Match Details**")
                st.markdown(f"- {home} FIFA Rank: **#{int(hr)}**")
                st.markdown(f"- {away} FIFA Rank: **#{int(ar)}**")
                st.markdown(f"- Venue: **{venue}**")
            with d2:
                st.markdown("**Historical H2H**")
                st.markdown(f"- {home} WC win rate: **{h2h*100:.0f}%**")
                wc_exp_h = wc_appearances.get(home, 0)
                wc_exp_a = wc_appearances.get(away, 0)
                st.markdown(f"- {home} WC appearances: **{wc_exp_h}**")
                st.markdown(f"- {away} WC appearances: **{wc_exp_a}**")
            with d3:
                st.markdown("**Recent Form (last 5)**")
                st.markdown(f"- {home}: {hf['form_pts']:.1f} pts/game, "
                            f"{hf['form_gf']:.1f} goals scored")
                st.markdown(f"- {away}: {af['form_pts']:.1f} pts/game, "
                            f"{af['form_gf']:.1f} goals scored")

# ══════════════════════════════════════════════════════════════
# TAB 2 — TOURNAMENT SIMULATION
# ══════════════════════════════════════════════════════════════
with tab2:
    st.subheader("Tournament Winner Simulation")
    st.caption("Monte Carlo simulation using ML-predicted match probabilities")

    col1, col2 = st.columns([1, 2])
    with col1:
        n_sim = st.slider("Number of Simulations",
                          min_value=500, max_value=5000,
                          value=2000, step=500)
        st.markdown(f"Will simulate **{n_sim:,}** complete tournaments")
        st.info("More simulations = more stable results but takes longer.")

    if st.button("▶️ Run Tournament Simulation",
                 type="primary", use_container_width=True):

        with st.spinner(f"Simulating {n_sim:,} tournaments... (takes ~30–60 secs)"):

            # Pre-compute group match probs
            home_t = teams[['id','team_name']].rename(
                columns={'id':'home_team_id','team_name':'home_team'})
            away_t = teams[['id','team_name']].rename(
                columns={'id':'away_team_id','team_name':'away_team'})
            df_gs = (matches[matches['stage_id']==1]
                     .merge(home_t, on='home_team_id')
                     .merge(away_t, on='away_team_id'))

            match_probs = {}
            for _, row in df_gs.iterrows():
                key = (row['home_team'], row['away_team'])
                match_probs[key] = predict_match(
                    row['home_team'], row['away_team'],
                    teams, wc_data, team_matches, model)

            team_rank_dict = dict(zip(teams['team_name'], teams['fifa_rank']))
            win_counts = {}

            for _ in range(n_sim):
                pts = {t: 0 for t in conf_list}
                gd  = {t: 0 for t in conf_list}

                for (h, a), res in match_probs.items():
                    if not res: continue
                    outcome = random.choices(
                        ['home_win','draw','away_win'],
                        weights=[res['home_win'],res['draw'],res['away_win']])[0]
                    if outcome == 'home_win':
                        pts[h] = pts.get(h,0)+3; gd[h] = gd.get(h,0)+1
                    elif outcome == 'away_win':
                        pts[a] = pts.get(a,0)+3; gd[a] = gd.get(a,0)+1
                    else:
                        pts[h] = pts.get(h,0)+1; pts[a] = pts.get(a,0)+1

                bracket = sorted(conf_list,
                    key=lambda t:(pts.get(t,0), gd.get(t,0)),
                    reverse=True)[:16]

                while len(bracket) > 1:
                    nr = []
                    for i in range(0, len(bracket), 2):
                        if i+1 < len(bracket):
                            t1, t2 = bracket[i], bracket[i+1]
                            r1 = team_rank_dict.get(t1, 50)
                            r2 = team_rank_dict.get(t2, 50)
                            p1 = (1/r1)/((1/r1)+(1/r2))
                            nr.append(random.choices([t1,t2],
                                      weights=[p1,1-p1])[0])
                    bracket = nr
                if bracket:
                    win_counts[bracket[0]] = win_counts.get(bracket[0],0)+1

            win_probs = {t: c/n_sim for t,c in
                         sorted(win_counts.items(), key=lambda x:-x[1])}

        # Display results
        top15 = list(win_probs.items())[:15]
        col1, col2 = st.columns([1, 2])

        with col1:
            st.subheader("🏆 Top 15 Predicted Winners")
            for i, (team, prob) in enumerate(top15, 1):
                medal = "🥇" if i==1 else "🥈" if i==2 else "🥉" if i==3 else f"{i}."
                st.markdown(f"{medal} **{team}** — {prob*100:.2f}%")

        with col2:
            fig, ax = plt.subplots(figsize=(9, 7))
            teams_list  = [t[0] for t in top15]
            probs_list  = [t[1]*100 for t in top15]
            bar_colors  = ['#c8a832' if i==0 else '#1a5e38' if i<3
                           else '#5a9c72' if i<6 else '#a8d5b5'
                           for i in range(len(top15))]
            bars = ax.barh(teams_list[::-1], probs_list[::-1],
                           color=bar_colors[::-1])
            for bar, p in zip(bars, probs_list[::-1]):
                ax.text(bar.get_width()+0.2,
                        bar.get_y()+bar.get_height()/2,
                        f'{p:.1f}%', va='center',
                        fontsize=9, fontweight='bold')
            ax.set_xlabel('Win Probability (%)')
            ax.set_title(f'Tournament Win Probabilities\n({n_sim:,} simulations)',
                         fontweight='bold')
            ax.spines[['top','right']].set_visible(False)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

        # Save to CSV
        pd.DataFrame(top15, columns=['team','win_probability']).to_csv(
            'tournament_predictions.csv', index=False)
        st.success("✓ Results saved to tournament_predictions.csv")

# ══════════════════════════════════════════════════════════════
# TAB 3 — GROUP STAGE PREDICTIONS
# ══════════════════════════════════════════════════════════════
with tab3:
    st.subheader("All 72 Group Stage Match Predictions")
    st.caption("ML predictions for all confirmed group stage matchups")

    home_t2 = teams[['id','team_name']].rename(
        columns={'id':'home_team_id','team_name':'home_team'})
    away_t2 = teams[['id','team_name']].rename(
        columns={'id':'away_team_id','team_name':'away_team'})
    df_gs2 = (matches[matches['stage_id']==1]
              .merge(home_t2, on='home_team_id')
              .merge(away_t2, on='away_team_id'))

    # Group filter
    group_opts = ['All Groups'] + sorted(df_gs2['match_label'].unique().tolist())
    group_filter = st.selectbox("Filter by Group", group_opts)

    with st.spinner("Generating predictions..."):
        all_preds = []
        for _, row in df_gs2.iterrows():
            res = predict_match(row['home_team'], row['away_team'],
                                teams, wc_data, team_matches, model)
            if res:
                all_preds.append({
                    'Group':      row['match_label'],
                    'Match':      f"{row['home_team']} vs {row['away_team']}",
                    'Home Win %': round(res.get('home_win',0)*100, 1),
                    'Draw %':     round(res.get('draw',0)*100, 1),
                    'Away Win %': round(res.get('away_win',0)*100, 1),
                    'Predicted':  max(res, key=res.get).replace('_',' ').title()
                })
        df_all = pd.DataFrame(all_preds)

    if group_filter != 'All Groups':
        df_show = df_all[df_all['Group'] == group_filter]
    else:
        df_show = df_all

    st.dataframe(df_show, use_container_width=True, hide_index=True)

    # Summary
    c1, c2, c3 = st.columns(3)
    hw_count = len(df_all[df_all['Predicted']=='Home Win'])
    dr_count = len(df_all[df_all['Predicted']=='Draw'])
    aw_count = len(df_all[df_all['Predicted']=='Away Win'])
    c1.metric("🟢 Home Wins Predicted", hw_count)
    c2.metric("🟡 Draws Predicted",     dr_count)
    c3.metric("🔴 Away Wins Predicted", aw_count)

    # Download button
    csv = df_all.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="⬇️ Download All Predictions (CSV)",
        data=csv,
        file_name='group_stage_predictions.csv',
        mime='text/csv'
    )

# ══════════════════════════════════════════════════════════════
# TAB 4 — TOURNAMENT INFO
# ══════════════════════════════════════════════════════════════
with tab4:
    st.subheader("FIFA World Cup 2026 — Tournament Overview")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Host Cities**")
        city_matches = matches.merge(
            cities[['id','city_name','country']].rename(columns={'id':'city_id'}),
            on='city_id')
        city_counts = city_matches.groupby(
            ['city_name','country']).size().reset_index(name='matches')
        city_counts = city_counts.sort_values('matches', ascending=False)
        st.dataframe(city_counts, use_container_width=True, hide_index=True)

    with col2:
        st.markdown("**Matches per Stage**")
        stage_counts = matches.merge(
            stages[['id','stage_name']].rename(columns={'id':'stage_id'}),
            on='stage_id')
        sc = stage_counts.groupby('stage_name').size().reset_index(name='matches')
        stage_order = ['Group Stage','Round of 32','Round of 16',
                       'Quarterfinals','Semifinals','Third Place Playoff','Final']
        sc['order'] = sc['stage_name'].map(
            {s:i for i,s in enumerate(stage_order)})
        sc = sc.sort_values('order').drop('order', axis=1)
        st.dataframe(sc, use_container_width=True, hide_index=True)

    st.divider()
    st.markdown("**All 42 Confirmed Teams by Group**")

    conf_teams = teams[teams['is_placeholder']==False].copy()
    groups = sorted(conf_teams['group_letter'].unique())
    cols = st.columns(4)
    for i, grp in enumerate(groups):
        grp_teams = conf_teams[conf_teams['group_letter']==grp]\
                    .sort_values('fifa_rank')
        with cols[i % 4]:
            st.markdown(f"**Group {grp}**")
            for _, row in grp_teams.iterrows():
                st.markdown(f"- {row['team_name']} *(#{int(row['fifa_rank'])})*")

# ══════════════════════════════════════════════════════════════
# TAB 5 — MODEL PERFORMANCE
# ══════════════════════════════════════════════════════════════
with tab5:
    st.subheader("Model Performance & Training Details")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Training Matches",  "10,630")
    c2.metric("Temporal Accuracy", "57–61%")
    c3.metric("WC 2022 Accuracy",  "45.3%")
    c4.metric("Draw Recall",       "28%")

    st.divider()
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Training Data Sources**")
        sources = pd.DataFrame({
            'Source': ['FIFA World Cup','WC Qualification',
                       'Copa América','UEFA Euro',
                       'Nations League','Confed Cup'],
            'Matches': [964,8771,869,3212,658,140],
            'Period':  ['1930–2022','1993–2024','1993–2024',
                        '1993–2024','2018–2024','1997–2022']
        })
        st.dataframe(sources, use_container_width=True, hide_index=True)

    with col2:
        st.markdown("**Model Improvements Applied**")
        fixes = pd.DataFrame({
            'Fix': ['20→17 features','Temporal split',
                    'Sample weights','Calibration','WC 2022 validated'],
            'Impact': ['Form + goals added',
                       'No data leakage',
                       'Better draw recall',
                       'Realistic probs',
                       'Real accuracy: 45.3%']
        })
        st.dataframe(fixes, use_container_width=True, hide_index=True)

    st.divider()
    st.markdown("**Feature Importance**")
    feat_imp = {
        'ranking_diff':   0.310, 'strength_diff':  0.131,
        'form_ga_diff':   0.059, 'home_rank':       0.051,
        'away_rank':      0.049, 'form_gf_diff':    0.032,
        'h2h_win_rate':   0.032, 'home_form_gf':    0.029,
        'away_form_ga':   0.028, 'home_form_ga':    0.028,
        'away_form_gf':   0.023, 'away_form_pts':   0.020,
        'home_form_pts':  0.018, 'neutral':         0.018,
        'away_form_wr':   0.009, 'home_form_wr':    0.006,
        'form_pts_diff':  0.027,
    }
    fi_df = pd.DataFrame(list(feat_imp.items()),
                         columns=['Feature','Importance'])\
              .sort_values('Importance', ascending=False)

    fig, ax = plt.subplots(figsize=(10, 5))
    bar_c = ['#c8a832' if v>0.15 else '#1a5e38' if v>0.05
              else '#5a9c72' if v>0.02 else '#a8d5b5'
              for v in fi_df['Importance'].values]
    ax.bar(fi_df['Feature'], fi_df['Importance'],
           color=bar_c, edgecolor='white')
    ax.set_title('Feature Importance — Gradient Boosting (17 features)',
                 fontweight='bold')
    ax.set_ylabel('Importance Score')
    ax.tick_params(axis='x', rotation=40)
    ax.spines[['top','right']].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.info(
        "**Key insight:** `ranking_diff` is the strongest predictor at 31%. "
        "Form features (goals conceded/scored) together contribute ~18%. "
        "H2H win rate contributes 3.2% — healthy, down from 69% in the basic model."
    )

    st.divider()
    st.markdown("**What Still Limits Accuracy**")
    col1, col2 = st.columns(2)
    with col1:
        st.error("❌ No player-level data (injuries, suspensions)")
        st.error("❌ Draws remain hard — 28% recall")
        st.error("❌ No tactical or in-game data")
    with col2:
        st.success("✅ 45% on 64 real WC 2022 matches (random = 33%)")
        st.success("✅ Calibrated — no more 97% extreme predictions")
        st.success("✅ Temporal split — no data leakage")