"""
features.py
-----------
Feature engineering for the EPL match outcome predictor.

All features are computed using only data that would be available *before*
a match kicks off (enforced via pandas .shift(1) to exclude the current row).
This prevents data leakage — a common pitfall in sports prediction models.

Features produced:
    Rolling window stats (last 5 matches):
        Home_Goals_Roll, Home_Conceded_Roll, Home_Form
        Away_Goals_Roll, Away_Conceded_Roll, Away_Form

    Season-long averages (expanding window):
        Home_Goals_Season, Away_Goals_Season

    Differential features (attack/defence matchup signals):
        Attack_Diff, Defense_Diff, Form_Diff, GD_Diff
"""

import pandas as pd
import numpy as np


WINDOW = 5  # Rolling window size: last 5 matches per team


def add_rolling_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute rolling statistics for each team in each match.

    We group by team and use .shift(1) so that the feature for match N
    is computed from matches 1 through N-1. This strictly respects the
    temporal boundary — the model never sees the outcome it's predicting.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned match-level dataframe with columns:
        [Date, HomeTeam, AwayTeam, FTHG, FTAG, FTR, Season]

    Returns
    -------
    pd.DataFrame
        Input df with 8 new rolling/season feature columns appended.
    """
    df = df.sort_values("Date").reset_index(drop=True)

    # --- Home team features ---

    # Points earned in each match for the home team (3 for win, 1 for draw, 0 for loss)
    df["home_pts"] = df["FTR"].map({"H": 3, "D": 1, "A": 0})

    # Rolling averages over last WINDOW matches — shift(1) prevents look-ahead
    df["Home_Goals_Roll"] = (
        df.groupby("HomeTeam")["FTHG"]
        .transform(lambda x: x.shift(1).rolling(WINDOW, min_periods=1).mean())
    )
    df["Home_Conceded_Roll"] = (
        df.groupby("HomeTeam")["FTAG"]
        .transform(lambda x: x.shift(1).rolling(WINDOW, min_periods=1).mean())
    )
    df["Home_Form"] = (
        df.groupby("HomeTeam")["home_pts"]
        .transform(lambda x: x.shift(1).rolling(WINDOW, min_periods=1).mean())
    )

    # Season-long expanding average (uses all games up to but not including current)
    df["Home_Goals_Season"] = (
        df.groupby(["HomeTeam", "Season"])["FTHG"]
        .transform(lambda x: x.shift(1).expanding().mean())
    )

    # --- Away team features (mirror of home) ---

    df["away_pts"] = df["FTR"].map({"H": 0, "D": 1, "A": 3})

    df["Away_Goals_Roll"] = (
        df.groupby("AwayTeam")["FTAG"]
        .transform(lambda x: x.shift(1).rolling(WINDOW, min_periods=1).mean())
    )
    df["Away_Conceded_Roll"] = (
        df.groupby("AwayTeam")["FTHG"]
        .transform(lambda x: x.shift(1).rolling(WINDOW, min_periods=1).mean())
    )
    df["Away_Form"] = (
        df.groupby("AwayTeam")["away_pts"]
        .transform(lambda x: x.shift(1).rolling(WINDOW, min_periods=1).mean())
    )
    df["Away_Goals_Season"] = (
        df.groupby(["AwayTeam", "Season"])["FTAG"]
        .transform(lambda x: x.shift(1).expanding().mean())
    )

    return df


def add_differential_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute matchup differential features.

    Differentials capture the *relative* advantage of the home team over the
    away team. A positive Attack_Diff means the home team's recent attack
    outperforms the away team's recent defence.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame already containing rolling stats from add_rolling_stats().

    Returns
    -------
    pd.DataFrame
        Input df with 4 differential feature columns appended.
    """
    # How much better is the home attack vs. the away defence?
    df["Attack_Diff"] = df["Home_Goals_Roll"] - df["Away_Conceded_Roll"]

    # How much better is the away attack vs. the home defence?
    df["Defense_Diff"] = df["Away_Goals_Roll"] - df["Home_Conceded_Roll"]

    # Recent form gap: positive means home team has been winning more
    df["Form_Diff"] = df["Home_Form"] - df["Away_Form"]

    # Goal difference trend (requires computing per-team GD first)
    # Home GD = goals scored - goals conceded, shifted to pre-match
    df["home_gd"] = df["FTHG"] - df["FTAG"]
    df["away_gd"] = df["FTAG"] - df["FTHG"]

    df["Home_GD_Roll"] = (
        df.groupby("HomeTeam")["home_gd"]
        .transform(lambda x: x.shift(1).rolling(WINDOW, min_periods=1).mean())
    )
    df["Away_GD_Roll"] = (
        df.groupby("AwayTeam")["away_gd"]
        .transform(lambda x: x.shift(1).rolling(WINDOW, min_periods=1).mean())
    )
    df["GD_Diff"] = df["Home_GD_Roll"] - df["Away_GD_Roll"]

    return df


def encode_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode the FTR target column as integers.

    Encoding:
        0 = Away Win (A)
        1 = Draw    (D)
        2 = Home Win (H)

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with 'FTR' column (H/D/A strings).

    Returns
    -------
    pd.DataFrame
        Input df with new 'Target' integer column.
    """
    df["Target"] = df["FTR"].map({"A": 0, "D": 1, "H": 2})
    return df


# ── Complete feature list (must match model training order) ──────────────────

FEATURE_COLS = [
    "Home_Goals_Roll",
    "Home_Conceded_Roll",
    "Home_Form",
    "Away_Goals_Roll",
    "Away_Conceded_Roll",
    "Away_Form",
    "Home_Goals_Season",
    "Away_Goals_Season",
    "Attack_Diff",
    "Defense_Diff",
    "Form_Diff",
    "GD_Diff",
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Full pipeline: rolling stats → differential features → target encoding.
    Drops rows with NaN features (arise from early-season insufficient history).

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned match-level dataframe.

    Returns
    -------
    pd.DataFrame
        Feature-complete, NaN-free dataframe ready for modelling.
    """
    df = add_rolling_stats(df)
    df = add_differential_features(df)
    df = encode_target(df)

    # Drop rows where rolling windows couldn't produce valid features
    df = df.dropna(subset=FEATURE_COLS + ["Target"])

    # Sanity check: no infinite values (can arise from division-based features)
    assert not np.isinf(df[FEATURE_COLS].values).any(), "Inf values detected in features!"

    return df
