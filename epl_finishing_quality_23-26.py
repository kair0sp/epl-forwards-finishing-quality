import asyncio
import aiohttp
import understat
import pandas as pd
import plotly.graph_objects as go
import math
import os
from collections import defaultdict


# --- CONFIGURATION ---

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_FILE = os.path.join(OUTPUT_DIR, "epl_forwards_cache_23-26.csv")
PLOT_FILE = os.path.join(OUTPUT_DIR, "epl_finishing_quality_23-26.html")

SEASONS = [2023, 2024, 2025]
LEAGUE = "EPL"
MIN_SHOTS = 90
MIN_MINUTES = 2700
MAX_DISTANCE_YARDS = 18

# controls how aggressively small samples are pulled towards the mean
# higher value = more shrinkage. value indicates the number of shots needed 
# before their own data starts dominating over the league average
PRIOR_STRENGTH = 50

# pitch dimensions in yards
PITCH_LENGTH = 115
PITCH_WIDTH = 74

# players to exclude manually
MANUAL_EXCLUSIONS = [
    "Morgan Gibbs-White",
    "Luis Díaz",
    "Darwin Núñez",
    "Rasmus Højlund",
    "Nicolas Jackson",
]

# players whose names always display as labels on the chart
LABEL_PLAYERS = [
    "Erling Haaland",
    "Dominic Calvert-Lewin",
    "Gabriel Jesus",
    "Bukayo Saka",
    "Marcus Rashford",
    "Leandro Trossard",
    "Chris Wood",
    "Jean-Philippe Mateta",
    "Alexander Isak",
    "Yoane Wissa",
    "Mohamed Salah",
    "Dango Ouattara",
    "Brennan Johnson",
    "Bryan Mbeumo",
    "Matheus Cunha",
    "Jarrod Bowen",
    "Cody Gakpo",
    "Raúl Jiménez",
    "Richarlison",
    "Rodrigo Muniz",
    "João Pedro",
    "Alejandro Garnacho",
    "Ismaila Sarr",
    "Danny Welbeck",
    "Ollie Watkins",
    "Jørgen Strand Larsen",
    "Kevin Schade",
    "Antoine Semenyo",
    "Beto",
]


# --- HELPER FUNCTIONS ---

def calculate_distance(x, y):
    dx = (float(x) - 1.0) * PITCH_LENGTH
    dy = (float(y) - 0.5) * PITCH_WIDTH
    return math.sqrt(dx**2 + dy**2)


# shrinks each players finishing differential per shot towards the mean, weighted by sample size
def apply_bayesian_shrinkage(df, prior_strength):
    prior_mean = df["finishing_diff_per_shot"].mean()

    df["shrunk_finishing_diff"] = (
        (df["finishing_diff_per_shot"] * df["box_shots"] + prior_mean * prior_strength)
        / (df["box_shots"] + prior_strength)
    )

    return df


# --- DATA FETCHING ---

async def fetch_data():
    async with aiohttp.ClientSession() as session:
        u = understat.Understat(session)

        print("Fetching player lists for all seasons...")
        player_minutes = defaultdict(float)
        player_seasons = defaultdict(set)
        player_info = {}

        for season in SEASONS:
            season_players = await u.get_league_players(LEAGUE, season)
            for p in season_players:
                if "F" not in p["position"].split():
                    continue
                if p["player_name"] in MANUAL_EXCLUSIONS:
                    continue
                pid = p["id"]
                player_minutes[pid] += float(p["time"])
                player_seasons[pid].add(season)
                player_info[pid] = {
                    "player_name": p["player_name"],
                    "position": p["position"],
                    "team_title": p["team_title"],
                }

        # filter to players with sufficient minutes AND at least 2 seasons
        eligible_ids = [
            pid for pid, mins in player_minutes.items()
            if mins >= MIN_MINUTES
            and len(player_seasons[pid]) >= 2
        ]

        print(f"Found {len(eligible_ids)} forwards meeting thresholds. Fetching shot data concurrently...")

        shot_results = await asyncio.gather(*[
            u.get_player_shots(pid) for pid in eligible_ids
        ])

        player_records = []

        for pid, shots in zip(eligible_ids, shot_results):
            info = player_info[pid]

            season_shots = [
                s for s in shots
                if int(s["season"]) in SEASONS
                and s["situation"] != "Penalty"
            ]

            box_shots = [
                s for s in season_shots
                if calculate_distance(s["X"], s["Y"]) <= MAX_DISTANCE_YARDS
            ]

            if len(box_shots) < MIN_SHOTS:
                continue

            total_box_shots = len(box_shots)
            goals = sum(1 for s in box_shots if s["result"] == "Goal")
            npxg = sum(float(s["xG"]) for s in box_shots)

            goals_per_shot = goals / total_box_shots
            npxg_per_shot = npxg / total_box_shots
            finishing_diff_per_shot = goals_per_shot - npxg_per_shot

            total_minutes = player_minutes[pid]
            nineties = total_minutes / 90
            shots_per_90 = total_box_shots / nineties if nineties > 0 else 0

            headed_shots = sum(1 for s in box_shots if s["shotType"] == "Head")
            avg_shot_distance = sum(calculate_distance(s["X"], s["Y"]) for s in box_shots) / total_box_shots
            headed_goals = sum(1 for s in box_shots if s["result"] == "Goal" and s["shotType"] == "Head")
            header_pct = (headed_shots / total_box_shots * 100) if total_box_shots > 0 else 0

            player_records.append({
                "player": info["player_name"],
                "position": info["position"],
                "team": info["team_title"],
                "minutes": total_minutes,
                "seasons_played": len(player_seasons[pid]),
                "box_shots": total_box_shots,
                "np_goals": goals,
                "npxG": npxg,
                "npxG_per_shot": npxg_per_shot,
                "goals_per_shot": goals_per_shot,
                "finishing_diff_per_shot": finishing_diff_per_shot,
                "shots_per_90": shots_per_90,
                "headed_shots": headed_shots,
                "headed_goals": headed_goals,
                "header_pct": header_pct,
                "avg_shot_distance": avg_shot_distance,
            })

        return pd.DataFrame(player_records)


# --- PLOTTING ---

def plot(df):
    min_size = 8
    max_size = 30
    goals = df["np_goals"]
    sizes = min_size + (goals - goals.min()) / (goals.max() - goals.min() + 1e-9) * (max_size - min_size)

    labelled = df[df["player"].isin(LABEL_PLAYERS)]
    unlabelled = df[~df["player"].isin(LABEL_PLAYERS)]

    fig = go.Figure()

    # unlabelled players
    fig.add_trace(go.Scatter(
        x=unlabelled["npxG_per_shot"],
        y=unlabelled["shrunk_finishing_diff"],
        mode="markers",
        marker=dict(
            size=sizes[~df["player"].isin(LABEL_PLAYERS)],
            color=unlabelled["shots_per_90"],
            colorscale="RdBu_r",
            cmin=df["shots_per_90"].quantile(0.1),
            cmax=df["shots_per_90"].quantile(0.9),
            showscale=True,
            colorbar=dict(title="Shots per 90"),
            line=dict(color="black", width=0.5),
        ),
        customdata=unlabelled[["player", "team", "box_shots", "np_goals", "npxG_per_shot", "shots_per_90", "finishing_diff_per_shot", "shrunk_finishing_diff", "header_pct", "headed_goals", "avg_shot_distance"]],
        hovertemplate=(
            "<b>%{customdata[0]}</b> (%{customdata[1]})<br>"
            "Box Shots: %{customdata[2]}<br>"
            "NP Goals: %{customdata[3]}<br>"
            "npxG/Shot: %{customdata[4]:.3f}<br>"
            "Finishing Diff/Shot (raw): %{customdata[6]:.3f}<br>"
            "Finishing Diff/Shot (shrunk): %{customdata[7]:.3f}<br>"
            "Shots/90: %{customdata[5]:.2f}<br>"
            "Headers: %{customdata[8]:.1f}% of shots | %{customdata[9]} headed goals<br>"
            "Avg Shot Distance: %{customdata[10]:.1f} yards<extra></extra>"
        ),
        name="",
        showlegend=False,
    ))

    # labelled players — markers only, names added via annotations below
    if not labelled.empty:
        fig.add_trace(go.Scatter(
            x=labelled["npxG_per_shot"],
            y=labelled["shrunk_finishing_diff"],
            mode="markers",
            marker=dict(
                size=sizes[df["player"].isin(LABEL_PLAYERS)],
                color=labelled["shots_per_90"],
                colorscale="RdBu_r",
                cmin=df["shots_per_90"].quantile(0.1),
                cmax=df["shots_per_90"].quantile(0.9),
                showscale=False,
                line=dict(color="black", width=0.5),
            ),
            customdata=labelled[["player", "team", "box_shots", "np_goals", "npxG_per_shot", "shots_per_90", "finishing_diff_per_shot", "shrunk_finishing_diff", "header_pct", "headed_goals", "avg_shot_distance"]],
            hovertemplate=(
                "<b>%{customdata[0]}</b> (%{customdata[1]})<br>"
                "Box Shots: %{customdata[2]}<br>"
                "NP Goals: %{customdata[3]}<br>"
                "npxG/Shot: %{customdata[4]:.3f}<br>"
                "Finishing Diff/Shot (raw): %{customdata[6]:.3f}<br>"
                "Finishing Diff/Shot (shrunk): %{customdata[7]:.3f}<br>"
                "Shots/90: %{customdata[5]:.2f}<br>"
                "Headers: %{customdata[8]:.1f}% of shots | %{customdata[9]} headed goals<br>"
                "Avg Shot Distance: %{customdata[10]:.1f} yards<extra></extra>"
            ),
            name="",
            showlegend=False,
        ))

        # add player name annotations with controlled positioning
        for _, row in labelled.iterrows():
            fig.add_annotation(
                x=row["npxG_per_shot"],
                y=row["shrunk_finishing_diff"],
                text=row["player"],
                showarrow=False,
                xanchor="left",
                yanchor="bottom",
                xshift=7,
                yshift=4,
                font=dict(size=10),
            )

    # mean reference lines use shrunk values
    mean_x = df["npxG_per_shot"].mean()
    mean_y = df["shrunk_finishing_diff"].mean()
    fig.add_vline(x=mean_x, line_dash="dash", line_color="black", line_width=1)
    fig.add_hline(y=mean_y, line_dash="dash", line_color="black", line_width=1)

    x_pad, y_pad = 0.01, 0.01
    x_min = df["npxG_per_shot"].min() - x_pad
    x_max = df["npxG_per_shot"].max() + x_pad
    y_min = df["shrunk_finishing_diff"].min() - y_pad
    y_max = df["shrunk_finishing_diff"].max() + y_pad

    fig.add_annotation(x=x_min, y=y_max, text="Clinical &amp; Lower quality shots",
                       showarrow=False, xanchor="left", yanchor="top", font=dict(size=9, color="grey"))
    fig.add_annotation(x=x_max, y=y_max, text="Clinical &amp; Higher quality shots",
                       showarrow=False, xanchor="right", yanchor="top", font=dict(size=9, color="grey"))
    fig.add_annotation(x=x_min, y=y_min, text="Wasteful &amp; Lower quality shots",
                       showarrow=False, xanchor="left", yanchor="bottom", font=dict(size=9, color="grey"))
    fig.add_annotation(x=x_max, y=y_min, text="Wasteful &amp; Higher quality shots",
                       showarrow=False, xanchor="right", yanchor="bottom", font=dict(size=9, color="grey"))

    fig.update_layout(
        title=dict(
            text=(
                "EPL Forwards 2023/24 – 2025/26 — Finishing Quality (Shots Inside 18 Yards)<br>"
                "<sup>Min 90 box shots | Min 2,700 minutes | Min 2 seasons | Penalties excluded | "
                "Colour = Shots per 90 | Size = NP Goals | Y axis shrunk towards mean</sup>"
            ),
            x=0.5,
            xanchor="center",
        ),
        xaxis=dict(
            title="npxG per Shot (Shot Quality)",
            range=[x_min, x_max],
            showgrid=True,
            gridcolor="rgba(0,0,0,0.1)",
        ),
        yaxis=dict(
            title="Finishing Differential per Shot (Bayesian shrunk)",
            range=[y_min, y_max],
            showgrid=True,
            gridcolor="rgba(0,0,0,0.1)",
        ),
        plot_bgcolor="white",
        width=1100,
        height=750,
    )

    fig.write_html(PLOT_FILE)
    fig.write_image(PLOT_FILE.replace(".html", ".png"))
    print(f"Plot saved to {PLOT_FILE}")

    print("\nPlayer Summary (sorted by shrunk finishing differential):")
    print(df[["player", "team", "box_shots", "np_goals", "npxG_per_shot",
              "finishing_diff_per_shot", "shrunk_finishing_diff", "shots_per_90"]]
          .sort_values("shrunk_finishing_diff", ascending=False)
          .to_string(index=False))


# --- MAIN ---

if __name__ == "__main__":
    if os.path.exists(CACHE_FILE):
        print(f"Loading from cache ({CACHE_FILE})...")
        df = pd.read_csv(CACHE_FILE)
    else:
        df = asyncio.run(fetch_data())
        if not df.empty:
            df.to_csv(CACHE_FILE, index=False)
            print(f"Data saved to cache ({CACHE_FILE}).")

    if df.empty:
        print("No players met the filtering criteria.")
    else:
        df = apply_bayesian_shrinkage(df, PRIOR_STRENGTH)
        print(f"\n{len(df)} players passed all filters.")
        plot(df)