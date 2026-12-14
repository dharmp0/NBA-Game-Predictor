# NBA Game Outcome Prediction from Pre-Game Team Performance

## Abstract

We predict whether the home team wins an NBA regular-season game using only information available before tip-off.
From the Kaggle *NBA games data* (Nathan Lauga) we build 50 strictly lagged features for 23,161 games (2003-04 to Dec 2022):

* Elo ratings
* rolling 10-game box-score form
* rest and back-to-backs
* season and venue-specific win rates
* streaks
* head-to-head record

Current-game box scores are never used as inputs. We compare logistic regression, random forest and gradient boosting against an "always home" baseline and a pure-Elo baseline. Models are tuned with 5-fold time-series cross-validation inside the training period and tested once on the most recent 20% of games (Dec 2018 to Dec 2022).

All three models reach about 65% accuracy and 0.633 log loss, compared with 56% / 0.689 for always picking the home team. Tuned logistic regression is the final model (lowest CV log loss). It beats the Elo formula on log loss (paired bootstrap), but the three learned models are statistically indistinguishable. Elo difference, back-to-back fatigue and recent net rating carry almost all of the signal. Test performance is lower than CV mainly because home advantage collapsed in the 2019-22 seasons (COVID-era games with few or no fans).

## Key results (test set: 4,634 games, 2018-12-17 to 2022-12-22)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Log loss | CV log loss |
|---|---|---|---|---|---|---|---|
| Always home | 0.560 | 0.560 | 1.000 | 0.718 | 0.500 | 0.689 | – |
| Elo only (formula) | 0.642 | 0.640 | 0.823 | 0.720 | 0.686 | 0.647 | – |
| **Logistic regression (tuned, L1)** | **0.647** | 0.649 | 0.804 | 0.718 | **0.693** | **0.633** | **0.5995** |
| Random forest (tuned) | 0.645 | 0.650 | 0.794 | 0.715 | 0.691 | 0.634 | 0.6019 |
| Gradient boosting (tuned) | 0.647 | 0.650 | 0.800 | 0.717 | 0.692 | 0.633 | 0.6019 |

Full tables are in `results/`, and all figures are in `figures/`.

## Neural network follow-up

`neural_networks.ipynb` asks whether a neural network can do better than the final logistic regression (LR). Scores are log loss (lower is better). Cross-validation (CV) is the main comparison, because the other models' test results were already known.

| Model | Inputs | CV log loss | Test log loss |
|---|---|---|---|
| **LR (final model)** | 50 features | **0.5995** | 0.6327 |
| LSTM + context | last 20 games, Elo, rest | 0.6007 | 0.6313 |
| MLP | 50 features | 0.6016 | 0.6316 |
| LR | 40-game averages | 0.6056 | 0.6383 |
| LSTM, form only | last 40 games | 0.6085 | 0.6363 |
| LR | 10-game averages | 0.6234 | 0.6507 |

Network scores average the predictions of 5 random seeds.

* **No network beats LR.** The MLP is slightly worse in CV. The LSTM with context shows no clear difference. On the test set, neither is clearly different from LR.
* **The 10-game window is too short.** The form-only LSTM clearly beats LR on 10-game averages, but LR on plain 40-game averages beats the LSTM in CV. The gain comes from looking further back, not from learning the order of games.
* **More flexible models fit the training games better, not new ones.** On the same 50 features, gradient boosting, random forest and the MLP all beat LR on their own training games, and all do slightly worse than LR in CV.

![CV log loss of each network compared with logistic regression](figures/nn_cv_difference.png)

## Setup

Python 3.11+ is recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

`neural_networks.ipynb` also needs PyTorch (2.13.0 was used).

**Google Colab:** upload the whole folder (or at least `nba_home_win_prediction.ipynb` and `data/raw/`) and keep the same folder layout. Everything needed is pre-installed on Colab.

## Reproducing the results

1. Open `nba_home_win_prediction.ipynb` and choose **Kernel > Restart & Run All** (Colab: **Runtime > Run all**).
   A full run takes about 5 minutes on a laptop. Set `QUICK = True` in section 1 for a roughly 1-minute smoke test that uses smaller searches.
2. The run rebuilds `data/nba_games_processed.csv` from the raw Kaggle files. It then rewrites every CSV in `results/` and every PNG in `figures/`, and saves the final model to `results/final_model.joblib`.
3. For the neural networks, run `neural_networks.ipynb` the same way. It uses the files already in `data/` and `results/`, and takes about 35–50 minutes on an 8-thread laptop CPU (no GPU needed). `QUICK = True` gives a roughly 1-minute smoke test that saves nothing.
4. Demo (after step 1):
   ```bash
   python predict_game.py                            # 5 random test-set games
   python predict_game.py --game-id 22200477         # one game, with its key pre-game inputs
   python predict_game.py --team "Boston Celtics" --season 2021 --random 10
   python predict_game.py --date 2022-12-21          # all games on one day
   ```

All randomness is seeded (`RANDOM_STATE = 42`), so reruns reproduce the committed numbers.

## Data

* Source: Nathan Lauga, *NBA games data*, Kaggle: https://www.kaggle.com/datasets/nathanlauga/nba-games
* Used tables (included in `data/raw/`):
  * `games.csv`: 26,651 games × 21 columns, Oct 2003 to Dec 2022
  * `teams.csv`: 30 teams × 14 columns
* If `data/raw/` is missing, the notebook downloads the dataset automatically with `kagglehub` (public dataset, no API key needed). You can also download the ZIP from the URL above and copy `games.csv` and `teams.csv` into `data/raw/`.
* The other three tables (`games_details.csv`, `players.csv`, `ranking.csv`) are not used.

Cleaning:

* keep regular-season games only (26,651 → 23,273)
* drop 29 duplicated games (→ 23,244)
* drop 83 warm-up games where a team has fewer than 5 previous games, so the rolling averages exist (→ 23,161)

## Code structure

| Path | What it is |
|---|---|
| `nba_home_win_prediction.ipynb` | The whole pipeline, end to end, in 22 numbered sections. It covers loading, cleaning, EDA, feature engineering (rolling form, Elo, streak, venue and head-to-head), leakage checks, the chronological split, time-series CV, baselines, tuning, the comparison, significance tests, ablation, feature importance, the season-by-season analysis and a demo. |
| `neural_networks.ipynb` | Neural network follow-up, added by Dharm: sequence building and leakage checks, MLP and LSTM models, tuning, comparison with logistic regression, diagnostics |
| `predict_game.py` | Command-line demo that loads the saved final model and predicts test-set games |
| `data/raw/` | The two raw Kaggle tables used |
| `data/nba_games_processed.csv` | One row per game with all 50 pre-game features (generated by the notebook) |
| `results/model_comparison.csv` | All metrics for every model on the test set, plus CV log loss |
| `results/cv_<model>.csv` | Every hyperparameter setting searched, with per-fold CV scores |
| `results/best_params.csv` | Chosen hyperparameters |
| `results/significance.csv` | Paired bootstrap CIs and McNemar tests between models |
| `results/ablation.csv` | Feature-group ablation (CV and test) |
| `results/permutation_importance.csv` | Permutation importance per model |
| `results/logreg_coefficients.csv` | Standardized logistic regression coefficients |
| `results/by_season.csv` | Test performance and calibration season by season |
| `results/*.joblib` | Fitted tuned models; `final_model.joblib` is the chosen model and its feature list |
| `results/nn_cv_<model>.csv`, `results/nn_best_params.csv` | Neural networks: every setting searched, and the chosen ones |
| `results/nn_cv_comparison.csv`, `results/nn_model_comparison.csv` | Neural networks against logistic regression: CV scores with spread over 5 seeds, and test-set metrics |
| `results/nn_significance.csv` | Paired bootstrap and McNemar tests for the networks, in CV and on the test set |
| `results/nn_train_cv_gap.csv`, `results/nn_averaging.csv` | Training loss against CV loss for every model, and the effect of averaging each network with logistic regression |
| `figures/nn_*.png` | Neural networks: CV differences, loss by epoch, training against CV loss |
| `figures/` (others) | EDA, tuning curves, ROC, calibration, confusion matrices, ablation, importance, home advantage by season |

## Methodology notes

* **No target leakage.** Every feature uses only games played strictly before the one being predicted: rolling stats use `shift(1)`, and Elo, streak, venue and head-to-head values are recorded before the result is added.
* **The notebook checks this.** Section 8 shows that the change in each feature *into* a game has about 0 correlation with that game's result. It also shows how strongly same-game box scores would leak: the current game's point difference "predicts" 100% of results.
* **Split.** The split is chronological (oldest 80% train, newest 20% test, cut at a date boundary). Hyperparameters are tuned with `TimeSeriesSplit(5)` on the training rows only. The final model is chosen by CV log loss, not by test score.
* **Scaling.** Logistic regression is a `Pipeline(StandardScaler → LogisticRegression)`, so the scaler is refit inside each CV fold.
* **Elo.** FiveThirtyEight-style: start 1500, K = 20, home advantage 100, margin-of-victory multiplier, and 75% carry-over between seasons.
