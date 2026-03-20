# data/

## epl_all_seasons.csv

**Source:** [football-data.co.uk](https://www.football-data.co.uk)

**Coverage:** EPL seasons 2015/16 — 2025/26 (~4,000 matches, 154 columns)

**Key columns used:**

| Column | Description |
|--------|-------------|
| `Date` | Match date |
| `HomeTeam` | Home club name |
| `AwayTeam` | Away club name |
| `FTHG` | Full-Time Home Goals |
| `FTAG` | Full-Time Away Goals |
| `FTR` | Full-Time Result: H (Home win), D (Draw), A (Away win) |

The remaining ~148 columns include booking stats, betting odds, shot counts, etc.
These are dropped during preprocessing as they would not be available before kick-off
(or are correlated with the result, causing leakage).
