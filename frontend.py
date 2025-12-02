# app.py
"""
Cricbuzz Live Streamlit App
- Latest 10 matches dropdown (from Cricbuzz recent)
- 3 Tabs: Animation | Analytics | Scorecard
- Analytics: Manhattan, Worm, Partnerships, Batting Impact, Bowling Impact,
  MVP predictor, Best Over Finder, Win Predictor, Team Comparison, Heatmap
- Primary: live Cricbuzz API. Demo JSON is fallback only.
- Uses RapidAPI headers (hard-coded key & host) — replace if needed.
"""

import streamlit as st
import requests
import json
import time
import math
import random
from typing import List, Dict, Any, Optional
from io import BytesIO
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import seaborn as sns

st.set_page_config(page_title="Cricbuzz — Game + Analytics", layout="wide")

# -------------------------
# CONFIG (hard-coded RapidAPI credentials)
# -------------------------
CRICBUZZ_KEY = "7a5d8fbee5mshdccff0eadf31a2ap11f119jsnbe7d636d72ae"
CRICBUZZ_HOST = "cricbuzz-cricket.p.rapidapi.com"

HEADERS = {
    "x-rapidapi-key": CRICBUZZ_KEY,
    "x-rapidapi-host": CRICBUZZ_HOST
}

# -------------------------
# DEMO fallback (only used if live fetch fails)
# -------------------------
DEMO_SCORECARD = {
    "scorecard": [
        {
            "inningsid": 1,
            "batsman": [
                {"name": "Lorcan Tucker", "runs": 84, "balls": 56, "fours": 9, "sixes": 3, "strkrate": "150"},
                {"name": "Balbirnie", "runs": 10, "balls": 5, "fours": 2, "sixes": 0, "strkrate": "200"},
                {"name": "Stirling", "runs": 5, "balls": 5, "fours": 1, "sixes": 0, "strkrate": "100"}
            ],
            "bowler": [
                {"name": "Nisarg Patel", "overs": "4", "wickets": 2, "runs": 29, "economy": "7.2"},
                {"name": "Netravalkar", "overs": "3.5", "wickets": 3, "runs": 33, "economy": "8.6"},
                {"name": "Vatsal Vaghela", "overs": "3", "wickets": 2, "runs": 16, "economy": "5.3"}
            ],
            "partnership": {"partnership": [
                {"bat1name": "Tucker", "bat2name": "Balbirnie", "totalruns": 39, "totalballs": 25},
                {"bat1name": "Tucker", "bat2name": "Campher", "totalruns": 24, "totalballs": 22}
            ]},
            "fow": {"fow": [{"batsmanname": "Stirling", "overnbr": 0.6, "runs": 6, "ballnbr": 6}]},
            "score": 150, "wickets": 10, "overs": "18.5", "runrate": 7.96, "batteamname": "Ireland"
        }
    ],
    "status": "Ireland won by 9 runs",
    "ismatchcomplete": True
}

# -------------------------
# UTIL: robust recent matches extraction (hybrid)
# -------------------------
@st.cache_data(ttl=60 * 5)
def fetch_recent_matches(limit: int = 10) -> List[Dict[str, Any]]:
    """
    Fetch recent matches (hybrid parsing).
    Returns list of {"id": str(matchId), "label": str}.
    """
    url = f"https://{CRICBUZZ_HOST}/matches/v1/recent"
    try:
        r = requests.get(url, headers=HEADERS, timeout=12)
        r.raise_for_status()
        data = r.json()
    except Exception as e:
        st.sidebar.error(f"Could not fetch recent matches: {e}")
        return []

    matches = []

    # Format A: typeMatches -> seriesMatches -> seriesAdWrapper -> matches -> matchInfo
    type_matches = data.get("typeMatches") or []
    for t in type_matches:
        series_matches = t.get("seriesMatches") or []
        for s in series_matches:
            wrapper = s.get("seriesAdWrapper") or {}
            mlist = wrapper.get("matches") or []
            for m in mlist:
                info = m.get("matchInfo") or {}
                mid = info.get("matchId")
                if mid:
                    team1 = (info.get("team1") or {}).get("teamName", "")
                    team2 = (info.get("team2") or {}).get("teamName", "")
                    desc = info.get("matchDesc") or info.get("matchType") or ""
                    label = f"{desc} — {team1} vs {team2}".strip()
                    matches.append({"id": str(mid), "label": label})

    # Format B: matches -> [{matchInfo: {...}}]
    if "matches" in data and not matches:
        mlist = data.get("matches") or []
        for m in mlist:
            info = m.get("matchInfo") or {}
            mid = info.get("matchId")
            if mid:
                team1 = (info.get("team1") or {}).get("teamName", "")
                team2 = (info.get("team2") or {}).get("teamName", "")
                desc = info.get("matchDesc") or info.get("matchType") or ""
                label = f"{desc} — {team1} vs {team2}".strip()
                matches.append({"id": str(mid), "label": label})

    # Format C: some mirrors return flat list
    if isinstance(data, list) and not matches:
        for item in data[:limit]:
            mid = None
            if isinstance(item, dict):
                # try common keys
                for k in ("match_id", "id", "matchId", "unique_id"):
                    if k in item:
                        mid = item[k]; break
            if mid:
                matches.append({"id": str(mid), "label": str(item.get("name") or f"Match {mid}")})

    # clean duplicates & trim
    seen = set()
    uniq = []
    for m in matches:
        if m["id"] not in seen:
            uniq.append(m)
            seen.add(m["id"])
    return uniq[:limit]


# -------------------------
# UTIL: fetch hscard
# -------------------------
@st.cache_data(ttl=30)
def fetch_hscard(match_id: str) -> Optional[Dict[str, Any]]:
    url = f"https://{CRICBUZZ_HOST}/mcenter/v1/{match_id}/hscard"
    try:
        r = requests.get(url, headers=HEADERS, timeout=15)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        st.error(f"Failed to fetch hscard for {match_id}: {e}")
        return None


# -------------------------
# UTIL: fetch overs (per-ball data) if available
# -------------------------
@st.cache_data(ttl=30)
def fetch_overs(match_id: str) -> Optional[Dict[str, Any]]:
    # This endpoint sometimes exists — attempt it, but fall back gracefully if 404/empty
    url = f"https://{CRICBUZZ_HOST}/mcenter/v1/{match_id}/overs"
    try:
        r = requests.get(url, headers=HEADERS, timeout=15)
        if r.status_code == 200:
            try:
                return r.json()
            except ValueError:
                return None
        else:
            return None
    except Exception:
        return None


# -------------------------
# PARSERS: batsmen / bowlers / partnerships
# -------------------------
def parse_batsmen(inn: Dict[str, Any]) -> List[Dict[str, Any]]:
    bats = inn.get("batsman", []) if inn else []
    out = []
    for b in bats:
        try:
            out.append({
                "name": b.get("name", ""),
                "runs": int(b.get("runs") or 0),
                "balls": int(b.get("balls") or 0),
                "fours": int(b.get("fours") or 0),
                "sixes": int(b.get("sixes") or 0),
                "sr": float(str(b.get("strkrate") or 0))
            })
        except Exception:
            continue
    return out

def parse_bowlers(inn: Dict[str, Any]) -> List[Dict[str, Any]]:
    bowl = inn.get("bowler", []) if inn else []
    out = []
    for b in bowl:
        try:
            out.append({
                "name": b.get("name", ""),
                "overs": str(b.get("overs") or "0"),
                "wickets": int(b.get("wickets") or 0),
                "runs": int(b.get("runs") or 0),
                "economy": float(str(b.get("economy") or 0))
            })
        except Exception:
            continue
    return out

def parse_partnerships(inn: Dict[str, Any]) -> List[Dict[str, Any]]:
    parts = inn.get("partnership", {}).get("partnership", []) if inn else []
    out = []
    for p in parts:
        out.append({
            "bat1": p.get("bat1name"),
            "bat2": p.get("bat2name"),
            "runs": int(p.get("totalruns") or 0),
            "balls": int(p.get("totalballs") or 0)
        })
    return out

# -------------------------
# ANALYTICS: helper calculators
# -------------------------
def batting_impact(batsmen: List[Dict[str, Any]]) -> pd.DataFrame:
    """
    Compute a simple batting impact score:
    impact = runs * (sr/100) + 4*fours + 6*sixes
    """
    rows = []
    for b in batsmen:
        runs = b.get("runs", 0)
        sr = b.get("sr", 0) or 0
        fours = b.get("fours", 0)
        sixes = b.get("sixes", 0)
        impact = runs * (sr/100.0) + 4*fours + 6*sixes
        rows.append({"name": b.get("name"), "runs": runs, "sr": sr, "impact": impact})
    df = pd.DataFrame(rows).sort_values("impact", ascending=False).reset_index(drop=True)
    return df

def bowling_impact(bowlers: List[Dict[str, Any]]) -> pd.DataFrame:
    """
    Simple bowling impact: wickets * 20 - runs_conceded
    (Tunable)
    """
    rows = []
    for b in bowlers:
        wickets = b.get("wickets", 0)
        runs = b.get("runs", 0)
        econ = b.get("economy", 0)
        impact = wickets * 20 - runs - (econ - 6) * 2
        rows.append({"name": b.get("name"), "wickets": wickets, "runs": runs, "econ": econ, "impact": impact})
    df = pd.DataFrame(rows).sort_values("impact", ascending=False).reset_index(drop=True)
    return df

def compute_mvp(bat_df: pd.DataFrame, bowl_df: pd.DataFrame) -> Dict[str, Any]:
    # Combine top batting impact and top bowling impact; pick player with highest normalized score
    combined = {}
    for _, r in bat_df.iterrows():
        combined[r["name"]] = combined.get(r["name"], 0) + r["impact"]
    for _, r in bowl_df.iterrows():
        combined[r["name"]] = combined.get(r["name"], 0) + r["impact"]
    if not combined:
        return {"player": None, "score": 0}
    player, score = max(combined.items(), key=lambda x: x[1])
    return {"player": player, "score": score}

def best_over_from_overs(overs_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    If overs_data contains ball-by-ball, compute runs per over and return best over.
    Expected structure varies; we attempt common keys.
    """
    # Try common shapes: overs_data may have "data" or "innings" etc.
    # We'll try to find lists of overs with per-ball runs.
    over_runs = []
    # search recursively for lists of overs
    def collect_overs(obj):
        collected = []
        if isinstance(obj, dict):
            for k, v in obj.items():
                collected += collect_overs(v)
        elif isinstance(obj, list):
            # check if items look like overs
            if obj and isinstance(obj[0], dict) and "over" in obj[0] and "balls" in obj[0]:
                # expected shape
                for ov in obj:
                    balls = ov.get("balls", [])
                    total = 0
                    for ball in balls:
                        total += int(ball.get("runs", {}).get("score", 0) if isinstance(ball.get("runs"), dict) else (ball.get("runs") or 0))
                    collected.append(total)
            else:
                # try deeper
                for item in obj:
                    collected += collect_overs(item)
        return collected

    over_runs = collect_overs(overs_data)
    if over_runs:
        best_idx = int(np.argmax(over_runs))
        return {"over_index": best_idx+1, "runs": over_runs[best_idx], "over_runs": over_runs}
    else:
        return {"over_index": None, "runs": None, "over_runs": []}

def approximate_overs_from_hscard(scorecard: Dict[str, Any]) -> List[int]:
    """
    Approximate runs per over based on total runs and overs count.
    We distribute runs across overs uniformly with random small noise,
    since hscard often lacks ball-by-ball data.
    """
    innings = scorecard.get("scorecard", [])
    if not innings:
        return []
    inn = innings[0]
    total_runs = int(inn.get("score") or 0)
    overs_str = inn.get("overs") or "0"
    try:
        overs_float = float(overs_str)
    except:
        # try to derive from balls if present
        balls = inn.get("ballnbr") or 120
        overs_float = balls/6.0
    overs = int(math.ceil(overs_float))
    # distribute runs over overs
    base = total_runs // max(1, overs)
    remainder = total_runs - base * overs
    runs = [base + (1 if i < remainder else 0) for i in range(overs)]
    # add small noise
    for i in range(len(runs)):
        noise = random.choice([-2, -1, 0, 1, 2])
        runs[i] = max(0, runs[i] + noise)
    return runs

def worm_df_from_overs(over_runs_a: List[int], over_runs_b: Optional[List[int]] = None):
    # cumulative runs per over
    cum_a = np.cumsum(over_runs_a)
    if over_runs_b:
        cum_b = np.cumsum(over_runs_b)
    else:
        cum_b = None
    return cum_a, cum_b

def manhattan_from_overs(over_runs: List[int]):
    # returns per-over runs for Manhattan
    return over_runs

# Win predictor (simple heuristic)
def win_probability(score: int, target: int, balls_left: int, wickets_left: int) -> float:
    """
    Returns probability (0..1) that batting side will win.
    Simple model: compute required run rate vs current run rate and wickets factor.
    """
    req = max(0, target - score)
    if balls_left <= 0:
        return 1.0 if score >= target else 0.0
    rrr = req / (balls_left / 6.0)
    # heuristic: if rrr <= 6 -> high chance; else lower with wickets impact
    base = max(0.0, 1.0 - (rrr - 4.0) * 0.08)  # tuned
    wk_factor = 1.0 - (max(0, 10 - wickets_left) * 0.03)  # fewer wickets left reduces chance
    prob = max(0.0, min(1.0, base * wk_factor))
    return prob

# -------------------------
# PLOT HELPERS
# -------------------------
def plot_manhattan(over_runs: List[int], title="Manhattan (Runs per Over)"):
    fig, ax = plt.subplots(figsize=(10,3))
    ax.bar(range(1, len(over_runs)+1), over_runs)
    ax.set_xlabel("Over")
    ax.set_ylabel("Runs")
    ax.set_title(title)
    return fig

def plot_worm(cum_a: np.ndarray, cum_b: Optional[np.ndarray]=None, labels=("Team A","Team B")):
    fig, ax = plt.subplots(figsize=(10,3))
    ax.plot(range(1, len(cum_a)+1), cum_a, label=labels[0], marker='o')
    if cum_b is not None:
        ax.plot(range(1, len(cum_b)+1), cum_b, label=labels[1], marker='o')
    ax.set_xlabel("Over")
    ax.set_ylabel("Cumulative Runs")
    ax.set_title("Worm (Cumulative Runs over Overs)")
    ax.legend()
    return fig

def plot_partnerships(parts: List[Dict[str, Any]]):
    if not parts:
        fig, ax = plt.subplots(figsize=(8,3))
        ax.text(0.5, 0.5, "No partnerships data", ha='center')
        return fig
    df = pd.DataFrame(parts)
    fig, ax = plt.subplots(figsize=(10,3))
    ax.barh(df["bat1"] + " & " + df["bat2"], df["runs"])
    ax.set_xlabel("Runs")
    ax.set_title("Partnerships (runs)")
    return fig

def plot_heatmap(over_runs_matrix: np.ndarray, title="Heatmap (runs per over / segment)"):
    fig, ax = plt.subplots(figsize=(8,4))
    sns.heatmap(over_runs_matrix, annot=True, fmt="d", cmap="YlOrRd", ax=ax)
    ax.set_title(title)
    return fig

# -------------------------
# Minimalist animation (scoreboard frames)
# -------------------------
FRAME_W, FRAME_H = 900, 220
def make_scoreboard_frame(over:int, ball_in_over:int, total_balls:int,
                          batting_team:str, score:int, wickets:int, target:int,
                          striker:str, non_striker:str, last_event:str):
    img = Image.new("RGB", (FRAME_W, FRAME_H), color=(14, 20, 30))
    draw = ImageDraw.Draw(img)
    try:
        title_font = ImageFont.truetype("DejaVuSans-Bold.ttf", 22)
        big_font = ImageFont.truetype("DejaVuSans.ttf", 42)
        mid_font = ImageFont.truetype("DejaVuSans.ttf", 18)
        small_font = ImageFont.truetype("DejaVuSans.ttf", 14)
    except Exception:
        title_font = ImageFont.load_default()
        big_font = ImageFont.load_default()
        mid_font = ImageFont.load_default()
        small_font = ImageFont.load_default()
    draw.text((12, 8), f"{batting_team} — T20 Chase Simulator", fill=(230,230,230), font=title_font)
    draw.text((12, 48), f"{score}/{wickets}", fill=(250,250,250), font=big_font)
    draw.text((12, 100), f"Target: {target}", fill=(200,200,200), font=mid_font)
    overs_text = f"Overs: {over}.{ball_in_over}  •  Balls: {total_balls}"
    draw.text((420, 56), overs_text, fill=(200,200,200), font=mid_font)
    req = max(0, target - score)
    balls_left = max(0, 120 - total_balls)
    draw.text((420, 88), f"Req: {req} in {balls_left} balls", fill=(230,200,150), font=mid_font)
    draw.text((12, 140), f"Striker: {striker}", fill=(170,255,170), font=small_font)
    draw.text((220, 140), f"Non-striker: {non_striker}", fill=(170,255,170), font=small_font)
    draw.text((12, 168), f"Last: {last_event}", fill=(200,200,180), font=small_font)
    percent = min(1.0, score / target) if target>0 else 1.0
    bx, by, bw, bh = 420, 150, 450, 20
    draw.rectangle([bx, by, bx+bw, by+bh], fill=(40,40,40))
    draw.rectangle([bx, by, bx+int(bw*percent), by+bh], fill=(60,160,80))
    return img

# -------------------------
# Streamlit UI: Sidebar (match selection)
# -------------------------
st.title("🏏 Cricbuzz — Live (RapidAPI) Game & Analytics")

with st.sidebar:
    st.header("Data / Settings")
    use_live = st.checkbox("Use live Cricbuzz data (hscard & recent)", value=True)
    st.write("Primary: live API. Demo JSON only used if live fetch fails.")
    if st.button("Refresh matches"):
        fetch_recent_matches.clear()
        fetch_hscard.clear()
        fetch_overs.clear()
    speed = st.slider("Animation delay (sec per ball)", 0.01, 0.5, 0.12, step=0.01)

# fetch recent matches
match_choices = []
if use_live:
    recent = fetch_recent_matches(limit=12)
    if recent:
        match_choices = recent
    else:
        st.sidebar.warning("Could not fetch recent matches — demo will be used.")
        match_choices = [{"id":"40381","label":"USA vs IRE — demo"}]
else:
    match_choices = [{"id":"40381","label":"USA vs IRE — demo"}]

labels = [f"{m['label']} ({m['id']})" for m in match_choices]
selected = st.sidebar.selectbox("Select match (latest 10):", labels)
selected_idx = labels.index(selected)
selected_match_id = match_choices[selected_idx]["id"]

# -------------------------
# Fetch data (hscard, overs if possible)
# -------------------------
scorecard_json = None
overs_json = None
if use_live:
    with st.spinner("Loading hscard..."):
        scorecard_json = fetch_hscard(selected_match_id)
    # attempt overs (optional)
    with st.spinner("Checking for overs/ball-by-ball data..."):
        overs_json = fetch_overs(selected_match_id)
else:
    scorecard_json = None
    overs_json = None

# fallback to demo only if hscard missing
if not scorecard_json:
    st.warning("Live hscard not available — using demo fallback.")
    scorecard_json = DEMO_SCORECARD
    overs_json = None

# parse main innings (we focus on innings[0] for T20)
innings = scorecard_json.get("scorecard", []) if isinstance(scorecard_json, dict) else []
main_inn = innings[0] if innings else {}
batsmen = parse_batsmen(main_inn)
bowlers = parse_bowlers(main_inn)
partnerships = parse_partnerships(main_inn)
team_name = main_inn.get("batteamname") or "Batting Team"

# Determine target (like earlier: target = score + 1)
try:
    if main_inn.get("score"):
        target_value = int(main_inn.get("score")) + 1
    else:
        target_value = 160
except Exception:
    target_value = 160

# Prepare over runs: prefer overs_json, else approximate
if overs_json:
    # Try to extract per-over runs as list
    # overs_json structure is variable; try multiple paths
    over_runs = []
    try:
        # Case: overs_json may have innings list with overs list
        if isinstance(overs_json, dict):
            # look for keys containing "overs" or "data"
            if "data" in overs_json and isinstance(overs_json["data"], list):
                # try first innings
                first = overs_json["data"][0] if overs_json["data"] else {}
                # find overs list
                for k in ("overs", "ovrs", "oversList"):
                    if k in first and isinstance(first[k], list):
                        for ov in first[k]:
                            # ov may have 'runs' or balls list
                            if "runs" in ov:
                                over_runs.append(int(ov.get("runs") or 0))
                            elif "balls" in ov:
                                br = 0
                                for ball in ov.get("balls", []):
                                    br += int(ball.get("runs", {}).get("score", 0) if isinstance(ball.get("runs"), dict) else (ball.get("runs") or 0))
                                over_runs.append(br)
                        break
            # fallback: search recursively for arrays of overs
            if not over_runs:
                # naive: search for lists where items have key 'over' and 'balls'
                def find_overs(obj):
                    found = []
                    if isinstance(obj, dict):
                        for v in obj.values():
                            found += find_overs(v)
                    elif isinstance(obj, list):
                        for item in obj:
                            if isinstance(item, dict) and ("over" in item or "balls" in item or "overNbr" in item):
                                # treat this list as over-list; attempt to compute runs
                                for ov in obj:
                                    br = 0
                                    balls = ov.get("balls") or []
                                    for ball in balls:
                                        br += int(ball.get("runs", {}).get("score", 0) if isinstance(ball.get("runs"), dict) else (ball.get("runs") or 0))
                                    found.append(br)
                                return found
                            else:
                                for it in item if isinstance(item, list) else []:
                                    pass
                    return found
                over_runs = find_overs(overs_json)
    except Exception:
        over_runs = []
    if not over_runs:
        over_runs = approximate_overs_from_hscard(scorecard_json)
else:
    over_runs = approximate_overs_from_hscard(scorecard_json)

# For bipartite worm comparison we will only have one innings typically in hscard sample.
# If overs for opponent exist (from other innings), we can build both. For now, set other=None
over_runs_a = over_runs
over_runs_b = None

# -------------------------
# Tabs: Animation | Analytics | Scorecard
# -------------------------
tab1, tab2, tab3 = st.tabs(["Animation", "Analytics", "Scorecard"])

# -------------------------
# TAB 1: Animation (Minimalist scoreboard + optional simple ball animation)
# -------------------------
with tab1:
    st.header("Game Animation (Minimalist Scoreboard)")
    st.write("This is a lightweight animated scoreboard suitable for Streamlit.")
    start_sim = st.button("Run example animation (demo)")
    placeholder = st.empty()
    if start_sim:
        # Simulate a short 12-ball mini over with scoreboard updates
        score = 0
        wickets = 0
        striker = batsmen[0]["name"] if batsmen else "B1"
        non_striker = batsmen[1]["name"] if len(batsmen)>1 else "B2"
        last_event = "Start"
        ball_no = 0
        for i in range(24):  # 4 overs demo
            ball_no += 1
            # simple random event
            r = random.random()
            if r < 0.07:
                # wicket
                wickets += 1
                last_event = f"WICKET! {striker}"
                striker = f"Sub{wickets+1}"
            elif r < 0.18:
                runs = 4
                score += runs
                last_event = f"FOUR! ({runs})"
            elif r < 0.23:
                runs = 6
                score += runs
                last_event = f"SIX! ({runs})"
            else:
                runs = random.choice([0,0,1,1,2])
                score += runs
                last_event = f"{runs} run(s)"
                if runs % 2 == 1:
                    striker, non_striker = non_striker, striker
            over = (ball_no - 1)//6
            ball_in_over = ((ball_no - 1) % 6) + 1
            frame = make_scoreboard_frame(over, ball_in_over, ball_no, team_name, score, wickets, target_value, striker, non_striker, last_event)
            placeholder.image(frame, width="stretch")
            time.sleep(speed)
        st.success("Demo animation finished.")

# -------------------------
# TAB 2: Analytics (All requested graphs & metrics)
# -------------------------
with tab2:
    st.header("Analytics Dashboard")
    st.write("Manhattan | Worm | Partnerships | Batting Impact | Bowling Impact | MVP | Best Over | Win Predictor | Team Compare | Heatmap")

    # 1) Manhattan graph
    st.subheader("Manhattan: Runs per Over")
    fig_man = plot_manhattan(over_runs_a, title="Manhattan (Runs per Over)")
    st.pyplot(fig_man)

    # 2) Worm graph (cumulative)
    st.subheader("Worm Chart (Cumulative Runs over Overs)")
    cum_a, cum_b = worm_df_from_overs(over_runs_a, over_runs_b)
    fig_worm = plot_worm(cum_a, cum_b, labels=(team_name, "Opponent"))
    st.pyplot(fig_worm)

    # 3) Partnerships visual
    st.subheader("Partnerships")
    fig_part = plot_partnerships(partnerships)
    st.pyplot(fig_part)

    # 4) Batting Impact
    st.subheader("Batting Impact (custom metric)")
    bat_df = batting_impact(batsmen)
    if not bat_df.empty:
        st.table(bat_df.head(10))
        fig_bat, ax = plt.subplots(figsize=(8,2.5))
        ax.bar(bat_df["name"], bat_df["impact"])
        ax.set_title("Batting Impact")
        plt.xticks(rotation=45, ha="right")
        st.pyplot(fig_bat)
    else:
        st.info("No batting data")

    # 5) Bowling Impact
    st.subheader("Bowling Impact (custom metric)")
    bowl_df = bowling_impact(bowlers)
    if not bowl_df.empty:
        st.table(bowl_df.head(10))
        fig_bowl, ax2 = plt.subplots(figsize=(8,2.5))
        ax2.bar(bowl_df["name"], bowl_df["impact"])
        ax2.set_title("Bowling Impact")
        plt.xticks(rotation=45, ha="right")
        st.pyplot(fig_bowl)
    else:
        st.info("No bowling data")

    # 6) MVP Predictor
    st.subheader("Predicted MVP (simple aggregation)")
    mvp = compute_mvp(bat_df, bowl_df)
    if mvp.get("player"):
        st.markdown(f"**MVP (predicted):** {mvp['player']}  — score {mvp['score']:.1f}")
    else:
        st.info("Insufficient data for MVP")

    # 7) Best Over Finder
    st.subheader("Best Over Finder")
    best = best_over_from_overs(overs_json) if overs_json else {"over_index": None, "runs": None, "over_runs": over_runs_a}
    if best.get("over_index"):
        st.write(f"Best over: Over {best['over_index']} — {best['runs']} runs")
    else:
        # fallback compute from approximate over_runs_a
        if over_runs_a:
            idx = int(np.argmax(over_runs_a)) + 1
            st.write(f"Best over (approx): Over {idx} — {over_runs_a[idx-1]} runs")
        else:
            st.info("No over data available")

    # 8) Win Predictor
    st.subheader("Win Predictor (heuristic)")
    # assume batting team is chasing to target_value; compute balls left as 120 - sum overs*6
    balls_bowled = sum([len(over_runs_a)]) * 0  # placeholder, we'll compute properly
    # compute balls bowled if overs known
    balls_bowled = 0
    for ov in over_runs_a:
        # assume full overs completed until last
        balls_bowled += 6
    balls_bowled = min(120, balls_bowled)
    balls_left = max(0, 120 - balls_bowled)
    # rough current score = sum of over_runs_a
    current_score = int(np.sum(over_runs_a)) if over_runs_a else int(main_inn.get("score") or 0)
    wickets_left = max(0, 10 - int(main_inn.get("wickets") or 0))
    prob = win_probability(current_score, target_value, balls_left, wickets_left)
    st.write(f"Estimated win probability for batting side: **{prob*100:.1f}%**")
    st.progress(min(100, int(prob*100)))

    # 9) Team Comparison (simple aggregated metrics)
    st.subheader("Team Comparison (simple metrics)")
    # compute team-level metrics from batsmen & bowlers
    total_runs = sum([b.get("runs",0) for b in batsmen])
    avg_sr = np.mean([b.get("sr",0) for b in batsmen]) if batsmen else 0
    avg_econ = np.mean([b.get("economy",0) for b in bowlers]) if bowlers else 0
    dot_balls_pct = None  # absent from hscard; skip
    st.write(f"- Team: {team_name}")
    st.write(f"- Total runs (approx): {total_runs}")
    st.write(f"- Avg strike rate (batsmen): {avg_sr:.1f}")
    st.write(f"- Avg economy (bowlers): {avg_econ:.2f}")

    # 10) Heatmap (runs per over matrix)
    st.subheader("Heatmap (runs per over segments)")
    # Build matrix: for simplicity, build 4 rows (5-over chunks) or pad
    arr = np.array(over_runs_a)
    n = len(arr)
    if n == 0:
        st.info("No over data to construct heatmap")
    else:
        rows = 4
        cols = math.ceil(n/rows)
        mat = np.zeros((rows, cols), dtype=int)
        for i in range(n):
            r = i % rows
            c = i // rows
            mat[r, c] = int(arr[i])
        fig_heat = plot_heatmap(mat, title="Runs heatmap (rows = chunks of overs)")
        st.pyplot(fig_heat)

# -------------------------
# TAB 3: Scorecard & Raw JSON
# -------------------------
with tab3:
    st.header("Scorecard & Raw JSON")
    st.write("Match ID:", selected_match_id)
    st.write("Match status:", scorecard_json.get("status", "N/A"))
    if st.button("Show raw JSON"):
        st.json(scorecard_json)

    st.markdown("### Innings summary")
    if innings:
        for inn in innings:
            st.subheader(f"Innings {inn.get('inningsid')} — {inn.get('batteamname','')}")
            bats = parse_batsmen(inn)
            bowl = parse_bowlers(inn)
            if bats:
                st.table([{ "Name":b["name"], "Runs":b["runs"], "Balls":b["balls"], "4s":b["fours"], "6s":b["sixes"], "SR":b["sr"] } for b in bats])
            if bowl:
                st.table([{ "Name":bb["name"], "Overs":bb["overs"], "W":bb["wickets"], "Runs":bb["runs"], "Econ":bb["economy"] } for bb in bowl])
            # FOW
            fows = inn.get("fow", {}).get("fow", [])
            if fows:
                st.write("Fall of wickets:")
                for f in fows:
                    st.write(f"- Over {f.get('overnbr')}: {f.get('batsmanname')} — {f.get('runs')}")
            parts = inn.get("partnership", {}).get("partnership", [])
            if parts:
                st.write("Partnerships:")
                for p in parts:
                    st.write(f"- {p.get('bat1name')} + {p.get('bat2name')} : {p.get('totalruns')}")
    else:
        st.info("No innings available (demo fallback).")

st.caption("Live primary data: Cricbuzz RapidAPI (hscard & recent). Demo JSON used only when live fetch fails.")
