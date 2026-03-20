# ⚽ EPL 2025/26 Season Predictor

A machine learning pipeline that predicts English Premier League (EPL) match outcomes and simulates the 2025/26 final standings — built with a deliberate business-first framing.

---

## 📋 Table of Contents

1. [The Business Problem](#the-business-problem)
2. [Project Overview](#project-overview)
3. [Repository Structure](#repository-structure)
4. [Dataset](#dataset)
5. [Methodology](#methodology)
6. [Model Choices & Rationale](#model-choices--rationale)
7. [Key Findings](#key-findings)
8. [Predicted 2025/26 Table](#predicted-202526-table)
9. [Limitations](#limitations)
10. [What I'd Do Differently](#what-id-do-differently)
11. [Setup & Usage](#setup--usage)
12. [Team](#team)

---

## 🏢 The Business Problem

> *The hardest part of this project was not building the model. It was deciding what question it should answer — and for whom.*

Football prediction models are everywhere. But a raw accuracy score means very little without knowing who will use the output and what decision it informs.

We framed this project around three real stakeholder groups:

| Stakeholder | Core Question | What They Need |
|---|---|---|
| **Broadcasters & Rights Holders** | Which teams will fight for the title? Which matches are worth expensive broadcast slots? | Season-level probability distributions, not just match-level predictions |
| **Club Analysts & Management** | How likely are we to qualify for Europe? Are we at risk of relegation? | Confidence intervals around final table positions |
| **Sports Betting & Fantasy Platforms** | What's the expected outcome distribution for a given fixture? | Per-match win/draw/loss probabilities |

This framing drove every technical decision that followed: the choice of features, the output format, and ultimately why we built a Monte Carlo simulation on top of a match-outcome classifier rather than stopping at raw accuracy.

---

## 📌 Project Overview

- **Problem Type:** Multi-class Classification (Home Win / Draw / Away Win) + Season Simulation
- **Dataset:** ~4,000 EPL matches from 11 seasons (2015/16 – 2025/26)
- **Best Model:** Logistic Regression (~54% accuracy on holdout set)
- **Season Prediction Method:** Monte Carlo simulation (500 iterations) seeded with real December 2025 standings
- **Language/Tools:** Python, scikit-learn, XGBoost, pandas, matplotlib, seaborn

The model significantly exceeds both the random baseline (33.3%) and the naive "always predict home win" baseline (~45%).

---

## 📁 Repository Structure

```
epl-predictor/
│
├── data/
│   └── epl_all_seasons.csv        # Raw match data, 2015–2026 (source: football-data.co.uk)
│
├── notebooks/
│   └── EPL_Predictor.ipynb        # Full end-to-end ML pipeline with outputs
│
├── src/
│   ├── features.py                # Feature engineering logic (rolling stats, form, differentials)
│   ├── models.py                  # Model training and evaluation utilities
│   └── simulation.py              # Monte Carlo season simulator
│
├── models/                        # Saved model artifacts (future: joblib exports)
├── outputs/                       # Charts, predictions, final table exports
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 📊 Dataset

- **Source:** [football-data.co.uk](https://www.football-data.co.uk) — a widely-used, freely available dataset for EPL research
- **Coverage:** Seasons 2015/16 through 2025/26 (11 seasons, ~4,000 matches)
- **Key Columns Used:**
  - `HomeTeam`, `AwayTeam` — Competing clubs
  - `FTHG`, `FTAG` — Full-Time Home/Away Goals
  - `FTR` — Full-Time Result (`H` = Home Win, `D` = Draw, `A` = Away Win) — **our target variable**
- **Preprocessing:** Dropped booking/odds columns (154 raw columns → 6 core columns), handled 75 rows with missing values, sorted chronologically

**Class distribution:**
| Outcome | Count | % |
|---|---|---|
| Home Win | 1,743 | 44.4% |
| Draw | 896 | 22.8% |
| Away Win | 1,286 | 32.8% |

Home advantage is real and measurable — home teams score ~20% more goals on average.

---

## 🔬 Methodology

### Feature Engineering (12 Features, No Data Leakage)

The core engineering challenge: we can only use information available *before* the match kicks off. All features use `.shift(1)` to ensure we never include the current match's own result.

| Feature | Description |
|---|---|
| `Home_Goals_Roll` | Home team's avg goals scored (last 5 matches) |
| `Home_Conceded_Roll` | Home team's avg goals conceded (last 5 matches) |
| `Home_Form` | Home team's avg points per game (last 5 matches) |
| `Away_Goals_Roll` | Away team's avg goals scored (last 5 matches) |
| `Away_Conceded_Roll` | Away team's avg goals conceded (last 5 matches) |
| `Away_Form` | Away team's avg points per game (last 5 matches) |
| `Home_Goals_Season` | Home team's season-long goals avg (expanding window) |
| `Away_Goals_Season` | Away team's season-long goals avg (expanding window) |
| `Attack_Diff` | `Home_Goals_Roll - Away_Conceded_Roll` |
| `Defense_Diff` | `Away_Goals_Roll - Home_Conceded_Roll` |
| `Form_Diff` | `Home_Form - Away_Form` |
| `GD_Diff` | Goal difference trend (home GD minus away GD) |

### Train/Test Split

We use a **temporal split** (80/20, chronological order) rather than random shuffling — critical for time-series data to prevent future data from leaking into training.

- **Train:** ~2,980 matches (up to ~2024)
- **Test:** ~745 matches (most recent season segment)

Features are normalized using `StandardScaler` (fit on train, applied to test).

### Monte Carlo Season Simulation

After training, we used the model's predicted win probabilities (derived from each team's points-per-game rate) to simulate the remaining 23 matches per team in the 2025/26 season — 500 times. This gives us:

- Expected final points per team
- Championship probability (% of simulations won)
- Top-4 probability (Champions League qualification)
- Relegation probability (bottom 3)

This answers the broadcasters' and clubs' questions directly, not just "who wins this match."

---

## 🤖 Model Choices & Rationale

We trained 5 classifiers with hyperparameter search (GridSearchCV, 5-fold CV):

| Model | Test Accuracy | Notes |
|---|---|---|
| **Logistic Regression** | **53.8%** ✅ | Best performer. Interpretable coefficients; handles class imbalance via `class_weight='balanced'` |
| XGBoost | 53.6% | Near-identical accuracy; used for feature importance analysis |
| Ensemble (Voting) | 52.8% | Combined LR + RF + XGB; no gain over best single model |
| Random Forest | 51.4% | Good but prone to overfitting on tabular data without tuning |
| Decision Tree | 44.0% | Worst; high variance, no ensemble averaging |

**Why Logistic Regression won:**

Football prediction is inherently noisy. With 12 engineered features, a linear boundary captures the dominant signal (recent form, goal difference) without overfitting to noise. More complex models (trees, boosting) offer marginal gains but sacrifice interpretability — a non-starter for stakeholders who need to explain predictions.

The interpretability-accuracy tradeoff was a deliberate choice: we prioritized a model that can be explained to a club's board over one that squeezes out an extra percentage point.

---

## 💡 Key Findings

1. **Home advantage is quantifiable and significant:** ~45% of matches are home wins, worth encoding as a structural prior
2. **Goal difference trends dominate:** `GD_Diff` is the top XGBoost feature (14.5% importance), capturing momentum better than raw form
3. **Season-long averages matter:** `Home_Goals_Season` (20.8% importance) captures team quality that 5-match windows miss
4. **Draws are fundamentally hard to predict:** F1-score on draws is just 0.03 (vs. 0.55 for home wins and 0.65 for away wins) — a known open problem in football analytics
5. **~54% accuracy is competitive:** The academic literature on EPL prediction typically cites 50–57% as achievable with traditional ML; deep learning with additional data sometimes reaches 60–63%

---

## 🏆 Predicted 2025/26 Table (Monte Carlo, 500 simulations)

Based on real Gameweek 15 standings (December 2025):

| Pos | Team | Exp Pts | Title % | Top 4 % | Rel % |
|---|---|---|---|---|---|
| 1 | **Arsenal** | 79 | 87.4% | 99.4% | 0.0% |
| 2 | Liverpool | 69 | 7.4% | 80.6% | 0.0% |
| 3 | Manchester City | 63 | 1.4% | 41.0% | 0.0% |
| 4 | Crystal Palace | 63 | 1.4% | 38.0% | 0.4% |
| ... | ... | ... | ... | ... | ... |
| 18 | Nottingham Forest | 46 | 0.0% | 0.2% | 38.4% |
| 19 | Burnley | 45 | 0.0% | 0.0% | 43.2% |
| 20 | Wolverhampton | 27 | 0.0% | 0.0% | 99.6% |

**Arsenal is the predicted 2025/26 champion with 87.4% probability.**

---

## ⚠️ Limitations

- **No player-level data:** Injuries, suspensions, and squad depth changes are invisible to the model
- **No match context:** Home/away city, derby matches, fixture congestion are not encoded
- **Static features:** The Monte Carlo simulation uses fixed win rates derived from December standings — it doesn't update as simulated results accumulate
- **Draw prediction is poor:** No model tested reliably predicts draws; this likely requires Poisson-based goal modeling (separate from classification)
- **Single-season calibration:** Performance may vary significantly across different EPL seasons with different competitive dynamics

---

## 🔄 What I'd Do Differently

1. **Frame as a regression problem first:** Predict expected goals (xG) per team, then derive win probabilities from a Poisson model. This is the industry standard and handles draws much better.
2. **Add player availability features:** Sofifa ratings or Transfermarkt injury reports would materially improve accuracy.
3. **Use Elo ratings as a feature:** ELO captures relative team strength over longer horizons than rolling windows, and it's easy to compute from historical results.
4. **Bayesian model averaging:** Instead of a single best model, use posterior probabilities over models (Bayesian Model Averaging) to better capture uncertainty in predictions.
5. **Separate the seasons:** Training across all 11 seasons assumes stationarity; in reality, the EPL in 2015 is a different competitive environment than 2025. Time-weighted training or season-conditioned models would be more realistic.

---

## ⚙️ Setup & Usage

**Requirements:** Python 3.8+

```bash
# Clone the repository
git clone https://github.com/your-username/epl-predictor.git
cd epl-predictor

# Install dependencies
pip install -r requirements.txt

# Open the notebook
jupyter notebook notebooks/EPL_Predictor.ipynb
```

The notebook is self-contained and runs end-to-end. The data file is in `data/epl_all_seasons.csv`.

---

## 👥 Team

Built as part of an **AI in Business** course project.

- **Moaz Abdelaleem**
- **Omar Khaled**
- **Omar Labib**
- **Youssef Hassan**

---

*Data source: [football-data.co.uk](https://www.football-data.co.uk) | Seasons: 2015/16 – 2025/26*
