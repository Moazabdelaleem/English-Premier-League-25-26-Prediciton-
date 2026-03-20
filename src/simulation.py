"""
simulation.py
-------------
Monte Carlo season simulator for EPL 2025/26.

Approach:
    1. Seed with REAL standings from Gameweek 15 (December 2025).
    2. Derive each team's win probability from their points-per-game (PPG) rate.
       Win prob = min(PPG / 3.0, 0.65)  — capped at 65% to keep outcomes realistic.
    3. For each simulation (N=500), randomly generate remaining 23-match outcomes
       using draw prob = 0.25 (historical EPL average) and the derived win/loss probs.
    4. Aggregate final points to record: championship, top-4, and relegation counts.

Why Monte Carlo?
    A single-point prediction ("Arsenal will win the title") ignores variance.
    A Monte Carlo distribution tells stakeholders:
        - "There's an 87% chance Arsenal wins the title AND a 99% chance they're in top 4"
    which is far more useful for broadcasters planning coverage or clubs managing finances.

Design Decisions:
    - Win probability is bounded at 0.65 (even the strongest teams can lose on any given day).
    - Draw probability is fixed at 0.25 (consistent with long-run EPL averages).
    - Loss probability = 1 - win_prob - draw_prob.
    - 500 simulations is sufficient for stable probability estimates (<2% standard error).
"""

import random
import pandas as pd


# Number of Monte Carlo iterations — higher = more stable estimates, but slower
N_SIMULATIONS = 500

# Remaining matches per team as of Gameweek 15 (38 - 15 = 23)
REMAINING_MATCHES = 23

# Fixed draw probability (historical EPL average ~25%)
DRAW_PROB = 0.25


def build_current_standings() -> dict[str, int]:
    """
    Real EPL standings as of December 2025 (Gameweek 15).
    Returns a dict mapping team name → current points.

    Hardcoded for reproducibility — in a production system this would be
    fetched from an API (e.g., football-data.org).
    """
    return {
        "Arsenal":                  33,
        "Liverpool":                28,
        "Manchester City":          25,
        "Crystal Palace":           25,
        "Sunderland":               24,
        "Aston Villa":              22,
        "Brighton & Hove Albion":   20,
        "Chelsea":                  20,
        "Manchester United":        20,
        "Newcastle United":         19,
        "Everton":                  17,
        "Bournemouth":              16,
        "Tottenham Hotspur":        15,
        "Fulham":                   14,
        "Leeds United":             13,
        "Brentford":                10,
        "West Ham United":          10,
        "Nottingham Forest":        10,
        "Burnley":                   9,
        "Wolverhampton Wanderers":   0,
    }


def compute_win_probs(current_standings: dict[str, int]) -> dict[str, float]:
    """
    Derive win probability per team from their current PPG rate.

    Formula: win_prob = min(PPG / 3.0, 0.65)
    - PPG = points / games_played (GW15, so 15 games)
    - Dividing by 3.0 converts PPG to a [0,1] win-probability estimate
    - Capped at 0.65 to ensure realistic maximum (even top teams lose ~35% of games)

    Parameters
    ----------
    current_standings : dict
        {team_name: current_points}

    Returns
    -------
    dict
        {team_name: win_probability}
    """
    games_played = 15
    win_probs = {}
    for team, pts in current_standings.items():
        ppg = pts / games_played
        win_probs[team] = min(ppg / 3.0, 0.65)  # cap at 65%
    return win_probs


def simulate_remaining_season(
    current_standings: dict[str, int],
    win_probs: dict[str, float],
) -> dict[str, int]:
    """
    Simulate remaining 23 matches for each team independently.

    Note: This is a simplified model — it simulates each team's matches
    independently rather than as head-to-head pairs, so the sum of points
    won by all teams will be slightly inconsistent. For our probabilistic
    purpose (estimating championship/relegation odds), this approximation
    is acceptable and computationally efficient.

    Returns
    -------
    dict
        {team_name: final_total_points}
    """
    final_pts = {}
    for team, pts in current_standings.items():
        win_p = win_probs[team]
        # Loss probability = complement of win and draw
        loss_p = max(0, 1.0 - win_p - DRAW_PROB)
        total = pts
        for _ in range(REMAINING_MATCHES):
            roll = random.random()
            if roll < win_p:
                total += 3    # Win = 3 points
            elif roll < win_p + DRAW_PROB:
                total += 1    # Draw = 1 point
            # else Loss = 0 points
        final_pts[team] = total
    return final_pts


def run_simulation(current_standings: dict[str, int], n: int = N_SIMULATIONS) -> dict:
    """
    Run n Monte Carlo simulations and collect:
        - championship_wins: how many times each team finished 1st
        - top4_finishes: how many times each team finished in top 4
        - relegations: how many times each team finished in bottom 3
        - points_sum: cumulative points for computing expected final points

    Parameters
    ----------
    current_standings : dict
    n : int
        Number of simulations.

    Returns
    -------
    dict containing championship_wins, top4_finishes, relegations, points_sum
    """
    teams = list(current_standings.keys())
    championship_wins = {t: 0 for t in teams}
    top4_finishes = {t: 0 for t in teams}
    relegations = {t: 0 for t in teams}
    points_sum = {t: 0 for t in teams}

    win_probs = compute_win_probs(current_standings)

    for _ in range(n):
        sim = simulate_remaining_season(current_standings, win_probs)

        # Sort teams by final points (descending) to determine final table
        final_table = sorted(sim.items(), key=lambda x: -x[1])

        for i, (team, pts) in enumerate(final_table, start=1):
            points_sum[team] += pts
            if i == 1:
                championship_wins[team] += 1
            if i <= 4:
                top4_finishes[team] += 1
            if i >= len(teams) - 2:  # bottom 3 teams
                relegations[team] += 1

    return {
        "championship_wins": championship_wins,
        "top4_finishes": top4_finishes,
        "relegations": relegations,
        "points_sum": points_sum,
    }


def print_final_table(results: dict, n: int = N_SIMULATIONS) -> pd.DataFrame:
    """
    Print and return the predicted final table with probability columns.
    """
    avg_pts = {t: results["points_sum"][t] / n for t in results["points_sum"]}
    title_prob = {t: results["championship_wins"][t] / n * 100 for t in avg_pts}
    top4_prob = {t: results["top4_finishes"][t] / n * 100 for t in avg_pts}
    rel_prob = {t: results["relegations"][t] / n * 100 for t in avg_pts}

    final_table = sorted(avg_pts.items(), key=lambda x: -x[1])

    print("=" * 70)
    print("PREDICTED EPL 2025-26 FINAL TABLE")
    print("=" * 70)
    print(f"{'Pos':>3} {'Team':20} {'Exp Pts':>8} {'Title%':>7} {'Top4%':>7} {'Rel%':>6}")
    print("-" * 70)

    rows = []
    for i, (team, pts) in enumerate(final_table, 1):
        zone = ""
        if i <= 4:
            zone = "UCL"
        elif i <= 6:
            zone = "UEL"
        elif i >= len(final_table) - 2:
            zone = "REL"
        print(
            f"{i:3}. {team:20} {pts:7.0f} {title_prob[team]:7.1f}% "
            f"{top4_prob[team]:7.1f}% {rel_prob[team]:6.1f}%  {zone}"
        )
        rows.append({
            "Position": i,
            "Team": team,
            "Expected_Points": round(pts),
            "Title_Pct": round(title_prob[team], 1),
            "Top4_Pct": round(top4_prob[team], 1),
            "Relegation_Pct": round(rel_prob[team], 1),
        })

    return pd.DataFrame(rows)


if __name__ == "__main__":
    random.seed(42)  # Reproducibility
    standings = build_current_standings()
    results = run_simulation(standings)
    df_table = print_final_table(results)
    df_table.to_csv("../outputs/predicted_table_2025_26.csv", index=False)
    print("\nSaved to outputs/predicted_table_2025_26.csv")
