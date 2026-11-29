from pathlib import Path
import pickle

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DATA_DIR = Path(__file__).parent / "data"
DATA_PATH = DATA_DIR / "2025_preds_data.parquet"                   # viz/viz.ipynb
CLUSTER_DATA_PATH = DATA_DIR / "2025_preds_cluster_data.parquet"   # viz/viz_cluster.ipynb
MODEL_PATH = DATA_DIR / "final_model.pkl"                          # Final Model/xgb.ipynb

MIN_PITCHES = 20   # zones with fewer pitches than this are left blank
MAX_RATE = 0.30    # top of the color scale

# Where to draw the 5x5 grid
COL_W = 17 / 3
ZONE_BOTTOM = 19.4
ZONE_TOP = 38.5
ROW_H = (ZONE_TOP - ZONE_BOTTOM) / 3

BLUE = ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
RED = "#d03b3b"
GRAY = "#e1e0d9"

ALL = "All"

# Location choices on the New Prediction page -> the model's location flag (None = no flag)
HEIGHTS = {"Above the zone": "High", "Within the zone": None, "Below the zone": "Low"}
SIDES = {"Off the inside of the plate": "Inside", "Over the plate": None,
         "Off the outside of the plate": "Outside"}

# Model choices on the Historical Data page -> column holding that model's score
STANDARD_MODEL = "Standard model (XGBoost)"
MODELS = {
    STANDARD_MODEL: "score_base",
    "Umpire track record model (XGBoost + K-Means umpire clusters)": "score_cluster",
}


def require_file(path, notebook):
    if not path.exists():
        st.error(f"Missing `{path.name}` in `App/data/`. Run `{notebook}` to create it.")
        st.stop()


# Data and model loading

@st.cache_data
def load_history():
    keys = ["game_pk", "at_bat_number", "pitch_number"]
    columns = ["cell", "stand", "p_throws", "player_name", "hp_official_name",
               "inning_topbot", "count", "pitch_cat", "home_team", "inning",
               "outs_when_up", "wrong_call", "pred_prob", *keys]
    df = pd.read_parquet(DATA_PATH, columns=columns).rename(columns={"pred_prob": "score_base"})
    clustered = pd.read_parquet(CLUSTER_DATA_PATH, columns=[*keys, "pred_prob"])
    if len(clustered) != len(df) or not (clustered[keys].to_numpy() == df[keys].to_numpy()).all():
        raise ValueError(f"{DATA_PATH.name} and {CLUSTER_DATA_PATH.name} do not hold the same "
                         "pitches in the same order. Re-run viz/viz.ipynb and viz/viz_cluster.ipynb.")
    df["score_cluster"] = clustered["pred_prob"].to_numpy(dtype="float64")
    df = df.drop(columns=keys)

    # Split into a column (-2 to 2) and a row (1 to 5).
    cell = df["cell"].astype(int)
    df["zone_col"] = cell % 5 - 2
    df["zone_row"] = cell // 5 + 1

    # Cells are measured from the batters side. Flip lefties so every pitch is on the catchers view.
    df.loc[df["stand"] == "L", "zone_col"] = -df["zone_col"]

    df = df.rename(columns={
        "stand": "batter_hand",
        "p_throws": "pitcher_hand",
        "player_name": "pitcher",
        "hp_official_name": "umpire",
        "pitch_cat": "pitch_type",
        "outs_when_up": "outs",
    })
    df["home_away"] = df["inning_topbot"].map({"Bot": "Home", "Top": "Away"})
    df["pitch_type"] = df["pitch_type"].astype("object").fillna("Unknown")
    return df


@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as f:
        bundle = pickle.load(f)
    bundle["model"].set_params(xgb__device="cpu")
    return bundle


@st.cache_data
def load_model_inputs():
    columns = ["release_speed", "release_spin_rate", "pitch_cat", "balls", "strikes",
               "inning", "outs_when_up", "stand", "p_throws", "n_thruorder_pitcher",
               "sz_top", "sz_bot", "pitch_number", "pitcher_days_since_prev_game",
               "hp_official_name", "High", "Low", "Inside", "Outside", "called_strike",
               "count", "wrong_call"]
    return pd.read_parquet(DATA_PATH, columns=columns)


# Zone summaries and charts

def zone_name(col, row, batter_hand):

    if col == 0:
        side = "Center"
    elif (col < 0) == (batter_hand == "R"):
        side = "Inside"
    else:
        side = "Outside"

    if row >= 4:
        height = "High"
    elif row == 3:
        height = "Middle"
    else:
        height = "Low"

    in_zone = abs(col) <= 1 and 2 <= row <= 4
    if in_zone:
        number = (4 - row) * 3 + (col + 1) + 1   # zones 1-9
        return str(number), f"Zone {number} - {height} {side}"
    return f"{height}<br>{side}", f"Off zone - {height} {side}"


def summarize(df, batter_hand, score_col):

    grouped = df.groupby(["zone_col", "zone_row"])
    zones = pd.DataFrame({
        "n_pitches": grouped.size(),
        "wrong_rate": grouped["wrong_call"].mean(),
        "model_score": grouped[score_col].mean(),
    })

    # Make sure all 25 zones are there
    all_zones = pd.MultiIndex.from_product([range(-2, 3), range(1, 6)],
                                           names=["zone_col", "zone_row"])
    zones = zones.reindex(all_zones).reset_index()
    zones["n_pitches"] = zones["n_pitches"].fillna(0).astype(int)
    zones["enough_data"] = zones["n_pitches"] >= MIN_PITCHES

    names = [zone_name(c, r, batter_hand) for c, r in zip(zones["zone_col"], zones["zone_row"])]
    zones["short_name"] = [n[0] for n in names]
    zones["long_name"] = [n[1] for n in names]
    return zones


def make_chart(zones, show_challenge, threshold_pct):

    xs = [c * COL_W for c in range(-2, 3)]
    ys = [ZONE_BOTTOM + (r - 2) * ROW_H + ROW_H / 2 for r in range(1, 6)]

    z = []
    hover = []
    labels = []
    for row in range(1, 6):
        z_row = []
        hover_row = []
        for col in range(-2, 3):
            zone = zones[(zones["zone_col"] == col) & (zones["zone_row"] == row)].iloc[0]
            x = col * COL_W
            y = ys[row - 1]

            if not zone["enough_data"]:
                z_row.append(None)
                hover_row.append([zone["long_name"], zone["n_pitches"], "Too few pitches", 0])
                labels.append(dict(x=x, y=y, text=f"{zone['n_pitches']} pitches",
                                   showarrow=False, font=dict(size=10, color="#8a8983")))
                continue

            rate = zone["wrong_rate"]
            challenge = round(rate * 100) >= threshold_pct
            decision = "Challenge" if challenge else "Hold"
            hover_row.append([zone["long_name"], zone["n_pitches"], decision, zone["model_score"]])

            if show_challenge:
                z_row.append(1 if challenge else 0)
                text = f"{decision}<br>{rate:.0%}"
                text_color = "white" if challenge else "black"
            else:
                z_row.append(rate)
                text = f"<b>{zone['short_name']}</b><br>{rate:.0%}"
                text_color = "white" if rate > MAX_RATE / 2 else "black"
            labels.append(dict(x=x, y=y, text=text, showarrow=False,
                               font=dict(size=11, color=text_color)))
        z.append(z_row)
        hover.append(hover_row)

    if show_challenge:
        heatmap = go.Heatmap(
            x=xs, y=ys, z=z, zmin=0, zmax=1, xgap=2, ygap=2,
            colorscale=[[0, GRAY], [0.5, GRAY], [0.5, RED], [1, RED]],
            showscale=False, customdata=hover, hoverongaps=False,
            hovertemplate=("%{customdata[0]}<br>Recommendation: %{customdata[2]}"
                           "<br>Pitches: %{customdata[1]:,}<extra></extra>"),
        )
    else:
        heatmap = go.Heatmap(
            x=xs, y=ys, z=z, zmin=0, zmax=MAX_RATE, xgap=2, ygap=2,
            colorscale=BLUE, customdata=hover, hoverongaps=False,
            colorbar=dict(title="Chance<br>wrong", tickformat=".0%", thickness=12),
            hovertemplate=("%{customdata[0]}<br>Chance the call is wrong: %{z:.1%}"
                           "<br>Model score: %{customdata[3]:.1%}"
                           "<br>Pitches: %{customdata[1]:,}<extra></extra>"),
        )

    fig = go.Figure(heatmap)

    # Draw the outline of the strike zone
    fig.add_shape(type="rect", x0=-8.5, x1=8.5, y0=ZONE_BOTTOM, y1=ZONE_TOP,
                  line=dict(color="#5f5e5a", width=3))
    fig.update_layout(
        annotations=labels,
        height=600,
        margin=dict(l=10, r=10, t=10, b=10),
        xaxis=dict(range=[-20, 20], showticklabels=False, showgrid=False, zeroline=False),
        yaxis=dict(range=[11, 47], showticklabels=False, showgrid=False, zeroline=False,
                   scaleanchor="x", scaleratio=1),
    )
    return fig


def make_table(zones):
    zones = zones.sort_values(["enough_data", "wrong_rate"], ascending=False)
    return pd.DataFrame({
        "Location": zones["long_name"],
        "Chance call is wrong": (zones["wrong_rate"] * 100).round(1),
        "Model score": (zones["model_score"] * 100).round(1),
        "Pitches": zones["n_pitches"],
        "Recommendation": zones["recommendation"],
    })


# Historical Data page

def choices(df, column):
    return [ALL] + sorted(df[column].dropna().unique())


def render_hist():
    require_file(DATA_PATH, "viz/viz.ipynb")
    require_file(CLUSTER_DATA_PATH, "viz/viz_cluster.ipynb")
    df = load_history()

    # Sidebar: model choice, then filters (the same filters for every model)
    with st.sidebar:
        model_name = st.radio(
            "Model", list(MODELS),
            help="The umpire track record model adds each umpire's past miss rate, call volume "
                 "and K-Means umpire group. Switching changes the Model score only; the maps show "
                 "the actual share of wrong calls, which is the same for every model.")
        score_col = MODELS[model_name]

        st.header("Batter")
        batter_hand = st.radio("Bats", ["R", "L"], horizontal=True)
        filters = {"home_away": st.selectbox("Batting at", choices(df, "home_away"))}

        st.header("Pitcher")
        filters["pitcher_hand"] = st.selectbox("Throws", choices(df, "pitcher_hand"))
        filters["pitcher"] = st.selectbox("Pitcher", choices(df, "pitcher"))
        filters["pitch_type"] = st.selectbox("Pitch type", choices(df, "pitch_type"))

        st.header("Game situation")
        filters["umpire"] = st.selectbox("Home plate umpire", choices(df, "umpire"))
        filters["home_team"] = st.selectbox("Ballpark (home team)", choices(df, "home_team"))
        filters["count"] = st.selectbox("Count (balls-strikes)", choices(df, "count"))
        filters["inning"] = st.selectbox("Inning", choices(df, "inning"))
        filters["outs"] = st.selectbox("Outs", choices(df, "outs"))

        st.header("Challenge rule")
        threshold_pct = st.slider("Challenge when the chance the call is wrong is at least",
                                  min_value=1, max_value=40, value=10, format="%d%%")

    # Apply the filters
    filtered = df[df["batter_hand"] == batter_hand]
    for column, value in filters.items():
        if value != ALL:
            filtered = filtered[filtered[column] == value]

    if filtered.empty:
        st.warning("No data for this combination of filters. Try loosening one of them.")
        st.stop()

    zones = summarize(filtered, batter_hand, score_col)
    zones["challenge"] = zones["enough_data"] & ((zones["wrong_rate"] * 100).round() >= threshold_pct)
    zones["recommendation"] = zones["challenge"].map({True: "Challenge", False: "Hold"})
    zones.loc[~zones["enough_data"], "recommendation"] = "Too few pitches"

    reliable = zones[zones["enough_data"]]
    if reliable.empty:
        st.warning(f"Every zone has fewer than {MIN_PITCHES} pitches. Try loosening a filter.")
        st.stop()

    # Headline numbers
    best = reliable.sort_values("wrong_rate", ascending=False).iloc[0]
    col1, col2, col3 = st.columns(3)
    col1.metric("Zones worth a challenge", f"{zones['challenge'].sum()} of 25")
    col2.metric("Best spot to challenge", best["long_name"],
                f"{best['wrong_rate']:.0%} chance the call is wrong", delta_color="off")
    col3.metric("Pitches behind this view", f"{zones['n_pitches'].sum():,}")

    # The two charts
    st.caption("Viewed from behind the catcher. Inside/outside are relative to the batter. "
               f"The dark outline is the strike zone. Zones with fewer than {MIN_PITCHES} pitches are left blank.")
    left, right = st.columns(2)
    with left:
        st.subheader("Chance the call is wrong")
        st.plotly_chart(make_chart(zones, False, threshold_pct), width="stretch")
    with right:
        st.subheader(f"Challenge map (at {threshold_pct}% or higher)")
        st.plotly_chart(make_chart(zones, True, threshold_pct), width="stretch")

    # Tables
    st.subheader("Best challenge spots")
    table_settings = {
        "Chance call is wrong": st.column_config.ProgressColumn(
            format="%.0f%%", min_value=0, max_value=MAX_RATE * 100),
        "Model score": st.column_config.NumberColumn(
            format="%.0f%%",
            help="Average model prediction. It runs well above the real miss rate, "
                 "so use it to compare zones, not as a true probability."),
    }
    st.dataframe(make_table(reliable).head(5), hide_index=True, width="stretch",
                 column_config=table_settings)
    with st.expander("See all 25 zones"):
        st.dataframe(make_table(zones), hide_index=True, width="stretch",
                     column_config=table_settings)

    st.caption(f"Data: {len(df):,} called pitches from the 2025 season. Model score: {model_name}.")


# New Prediction page

def render_predict():
    require_file(MODEL_PATH, "Final Model/xgb.ipynb")
    try:
        bundle = load_model()
    except ModuleNotFoundError as e:
        st.error(f"Can't load the model: Python package `{e.name}` is not installed in this "
                 "environment. The model was saved with xgboost 3.0.5, so run "
                 "`pip install xgboost==3.0.5` (and any other missing package) and restart the app.")
        st.stop()
    ref = load_model_inputs()

    def slider(label, column, step, cast=float):
        return st.slider(label, cast(ref[column].min()), cast(ref[column].max()),
                         cast(ref[column].median()), step=cast(step))

    def options(column):
        return sorted(ref[column].dropna().unique())

    with st.sidebar, st.form("predict_form"):
        st.header("Batter and pitcher")
        stand = st.radio("Batter side", options("stand"), horizontal=True)
        p_throws = st.radio("Pitcher side", options("p_throws"), horizontal=True)
        sz_top = slider("Strike zone top (ft)", "sz_top", 0.1)
        sz_bot = slider("Strike zone bottom (ft)", "sz_bot", 0.1)

        st.header("Pitch")
        pitch_cat = st.selectbox("Pitch category", options("pitch_cat"))
        speed = slider("Pitch speed (mph)", "release_speed", 0.1)
        spin = slider("Spin rate (rpm)", "release_spin_rate", 1.0)
        height = st.radio("Height", list(HEIGHTS), index=1)
        side = st.radio("Side (relative to batter)", list(SIDES), index=1)
        called_strike = st.radio("Umpire's call", [1, 0], horizontal=True,
                                 format_func=lambda v: "Strike" if v else "Ball")

        st.header("Game situation")
        umpire = st.selectbox("Home plate umpire", options("hp_official_name"))
        balls = st.selectbox("Balls", options("balls"))
        strikes = st.selectbox("Strikes", options("strikes"))
        inning = st.selectbox("Inning", options("inning"))
        outs = st.selectbox("Outs", options("outs_when_up"))
        pitch_number = slider("Pitch number in at-bat", "pitch_number", 1, int)
        n_thruorder = st.selectbox("Times through the order", options("n_thruorder_pitcher"))
        days_rest = slider("Pitcher days since previous game", "pitcher_days_since_prev_game", 1, int)

        st.header("Challenge rule")
        cutoff = st.slider("Challenge when the model score is at least", 80.0, 100.0,
                           round(bundle["threshold"] * 100, 1), step=0.1, format="%.1f%%",
                           help=f"Starts at the cut-off chosen during training ({bundle['threshold']:.1%}).")

        submitted = st.form_submit_button("Predict")

    st.subheader("Predict a single pitch")
    if not submitted:
        st.info("Describe the pitch in the sidebar and press Predict.")
        return

    count = f"{balls}-{strikes}"
    flags = {flag: flag in (HEIGHTS[height], SIDES[side]) for flag in ["High", "Low", "Inside", "Outside"]}
    pitch = {
        **flags,
        "release_speed": speed,
        "release_spin_rate": spin,
        "pitch_cat": pitch_cat,
        "balls": balls,
        "strikes": strikes,
        "count": count,
        "inning": inning,
        "outs_when_up": outs,
        "stand": stand,
        "p_throws": p_throws,
        "n_thruorder_pitcher": n_thruorder,
        "sz_top": sz_top,
        "sz_bot": sz_bot,
        "called_strike": called_strike,
        "pitch_number": pitch_number,
        "pitcher_days_since_prev_game": days_rest,
        "hp_official_id": bundle["ump_map"][umpire],
    }

    # Features the form does not ask for come from the bundle's defaults.
    row = {**bundle["defaults"], **pitch}
    X = pd.DataFrame([row])[list(bundle["dtypes"])].astype(bundle["dtypes"])
    score = float(bundle["model"].predict_proba(X)[0, 1])
    threshold = cutoff / 100

    # Sentence Summary
    where = " and ".join(label.lower() for label, flag in [(height, HEIGHTS[height]), (side, SIDES[side])]
                         if flag) or "in the strike zone"
    call = "strike" if called_strike else "ball"
    st.markdown(f"**{speed:.1f} mph {pitch_cat.lower()}**, {where}, called a **{call}** "
                f"on a **{count}** count by **{umpire}**.")

    # Verdict
    # Red = Challenge, green = Hold (red matches the Challenge color on the Historical Data maps)
    verdict, color = ("Challenge", "red") if score >= threshold else ("Hold", "green")
    left, right = st.columns(2)
    with left, st.container(border=True):
        st.caption("Recommendation")
        st.markdown(f"## :{color}[{verdict}]")
    with right, st.container(border=True):
        st.metric("Model score", f"{score:.1%}",
                  delta=f"{score - threshold:+.1%} vs. cut-off", delta_color="inverse",
                  help=f"Challenge when the score is at least {threshold:.1%} (set under Challenge "
                       "rule in the sidebar). The model over-weights wrong calls, so the score "
                       "runs well above the real miss rate.")

    # Historical Results for predicted pitch
    similar = ref[(ref[list(flags)] == pd.Series(flags)).all(axis=1)
                  & (ref["called_strike"] == called_strike) & (ref["count"] == count)]
    with st.container(border=True):
        st.markdown("**In 2025**: same location, call and count")
        if similar.empty:
            st.write("No pitches like this in the 2025 data.")
        else:
            n = len(similar)
            rate = similar["wrong_call"].mean()
            margin = 1.96 * (rate * (1 - rate) / n) ** 0.5   # 95% margin of error
            a, b = st.columns(2)
            a.metric("Similar pitches", f"{n:,}")
            b.metric("Umpires got it wrong", f"{rate:.1%} ± {margin:.1%}")
            st.caption("± is the 95% margin of error. The more similar pitches there are, "
                       "the smaller the margin and the more you can trust this rate.")
            if n < MIN_PITCHES:
                st.warning(f"Too few similar pitches ({n}) to trust this rate. The prediction "
                           f"above still applies, but the 2025 rate needs at least {MIN_PITCHES} pitches.")

    st.caption(f"Model: {STANDARD_MODEL}.")


# Page

st.set_page_config(page_title="ABS Challenge Planner", layout="wide")
st.title("ABS Challenge Planner")

page = st.radio("Page", ["Historical Data", "New Prediction"],
                horizontal=True, label_visibility="collapsed")
st.caption("Where is the umpire most likely to miss? Pick a situation to see which pitch "
           "locations are worth a challenge.")

if page == "Historical Data":
    render_hist()
else:
    render_predict()
