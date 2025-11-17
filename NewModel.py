import requests
import pandas as pd
import numpy as np
import joblib
import optuna
from datetime import datetime
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score, confusion_matrix
import warnings
warnings.filterwarnings("ignore")

# Configuración
API_URL = "https://api.football-data.org/v4/competitions/PL/matches"
API_TOKEN = "a0ad534d460540339afe2e8da56e5d49"   # Este token lo creé con mi cuenta
HEADERS = {"X-Auth-Token": API_TOKEN}
SEASONS = [2023, 2024, 2025]

DATA_PATH = "premier_league_results.csv"
ELO_PATH = "current_elo.csv"
MODEL_PATH = "pl_predictor_pro_optuna.pkl"
N_TRIALS = 30  # Se puede configurar el tiempo de entrenamiento
CV_FOLDS = 3

# ELO Rating para que el historial de juegos importe
def update_elo(elo_ratings, home, away, result, k=25):
    Ra = elo_ratings.get(home, 1500)
    Rb = elo_ratings.get(away, 1500)
    Ea = 1 / (1 + 10 ** ((Rb - Ra) / 400))
    Eb = 1 - Ea
    if result == "Home Win":
        Sa, Sb = 1, 0
    elif result == "Away Win":
        Sa, Sb = 0, 1
    else:
        Sa, Sb = 0.5, 0.5
    elo_ratings[home] = Ra + k * (Sa - Ea)
    elo_ratings[away] = Rb + k * (Sb - Eb)
    return elo_ratings


def fetch_matches():
    all_matches = []
    for s in SEASONS:
        print(f"Fetching season {s}...")
        r = requests.get(f"{API_URL}?season={s}", headers=HEADERS)
        if r.status_code != 200:
            print(f"  skipped {s} (status {r.status_code})")
            continue
        js = r.json()
        for m in js.get("matches", []):
            if m.get("status") != "FINISHED":
                continue
            all_matches.append({
                "date": m["utcDate"],
                "season": s,
                "home_team": m["homeTeam"]["name"],
                "away_team": m["awayTeam"]["name"],
                "home_score": m["score"]["fullTime"]["home"],
                "away_score": m["score"]["fullTime"]["away"]
            })
    df = pd.DataFrame(all_matches)
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
    df = df.sort_values("date").reset_index(drop=True)
    return df

# Features
def compute_dynamic_elo_and_features(df):
    df = df.copy().sort_values("date").reset_index(drop=True)


    elo = {}
    elo_home_before = []
    elo_away_before = []
    results = []

    for _, row in df.iterrows():
        home = row["home_team"]; away = row["away_team"]
        home_elo = elo.get(home, 1500)
        away_elo = elo.get(away, 1500)
        elo_home_before.append(home_elo)
        elo_away_before.append(away_elo)


        hs, as_ = row["home_score"], row["away_score"]
        if hs > as_:
            res = "Home Win"
        elif hs < as_:
            res = "Away Win"
        else:
            res = "Draw"
        results.append(res)


        elo = update_elo(elo, home, away, res, k=25)

    df["elo_home_before"] = elo_home_before
    df["elo_away_before"] = elo_away_before
    df["elo_diff"] = df["elo_home_before"] - df["elo_away_before"]
    df["result"] = results

    rows = []
    teams = pd.unique(df[["home_team", "away_team"]].values.ravel())
    for team in teams:
        team_mask = (df["home_team"] == team) | (df["away_team"] == team)
        team_matches = df[team_mask].copy().sort_values("date")

        team_matches["gf"] = np.where(team_matches["home_team"] == team, team_matches["home_score"], team_matches["away_score"])
        team_matches["ga"] = np.where(team_matches["home_team"] == team, team_matches["away_score"], team_matches["home_score"])
        team_matches["win"] = np.where(
            ((team_matches["home_team"] == team) & (team_matches["home_score"] > team_matches["away_score"])) |
            ((team_matches["away_team"] == team) & (team_matches["away_score"] > team_matches["home_score"])), 1, 0
        )

        team_matches["gf_shift"] = team_matches["gf"].shift(1)
        team_matches["ga_shift"] = team_matches["ga"].shift(1)
        team_matches["win_shift"] = team_matches["win"].shift(1)
        team_matches["avg_gf_5"] = team_matches["gf_shift"].rolling(5, min_periods=1).mean()
        team_matches["avg_ga_5"] = team_matches["ga_shift"].rolling(5, min_periods=1).mean()
        team_matches["winrate_10"] = team_matches["win_shift"].rolling(10, min_periods=1).mean()
        team_matches["Team"] = team
        rows.append(team_matches[["date", "Team", "avg_gf_5", "avg_ga_5", "winrate_10"]])
    stats_df = pd.concat(rows).reset_index(drop=True)
    stats_df["date"] = pd.to_datetime(stats_df["date"]).dt.tz_localize(None)


    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
    df = df.merge(stats_df, left_on=["date", "home_team"], right_on=["date", "Team"], how="left")
    df = df.rename(columns={"avg_gf_5": "home_avg_gf5", "avg_ga_5": "home_avg_ga5", "winrate_10": "home_winrate10"}).drop(columns=["Team"])


    df = df.merge(stats_df, left_on=["date", "away_team"], right_on=["date", "Team"], how="left")
    df = df.rename(columns={"avg_gf_5": "away_avg_gf5", "avg_ga_5": "away_avg_ga5", "winrate_10": "away_winrate10"}).drop(columns=["Team"])


    df["pair_key"] = df.apply(lambda r: tuple(sorted([r["home_team"], r["away_team"]])), axis=1)
    h2h_gf_diff = []
    h2h_matches = {}
    for idx, row in df.iterrows():
        key = row["pair_key"]
        prev = h2h_matches.get(key, [])
        last5 = prev[-5:]
        if last5:
            diffs = [p["hs"] - p["as"] for p in last5]
            h2h_feat = np.mean(diffs)
        else:
            h2h_feat = 0.0
        h2h_gf_diff.append(h2h_feat)
        h2h_matches.setdefault(key, []).append({
            "hs": row["home_score"], "as": row["away_score"]
        })
    df["h2h_goal_diff_prev5"] = h2h_gf_diff

    # xG proxy
    df["home_xg_proxy"] = df["home_avg_gf5"] * 1.1
    df["away_xg_proxy"] = df["away_avg_gf5"] * 1.1
    df["xg_diff"] = df["home_xg_proxy"] - df["away_xg_proxy"]

    # Esto es para darle algo de ventaja al que está en casa
    df["home_adv"] = 1

    df.fillna(0, inplace=True)

    final_elo = {}
    for _, r in df.iterrows():
        home = r["home_team"]; away = r["away_team"]
        if home not in final_elo: final_elo[home] = 1500
        if away not in final_elo: final_elo[away] = 1500
        if r["home_score"] > r["away_score"]:
            res = "Home Win"
        elif r["home_score"] < r["away_score"]:
            res = "Away Win"
        else:
            res = "Draw"
        final_elo = update_elo(final_elo, home, away, res, k=25)
    elo_df = pd.DataFrame([{"Team": t, "Elo": e} for t, e in final_elo.items()])
    elo_df.to_csv(ELO_PATH, index=False)

    return df

# Afinación
def objective(trial, X, y):
    param = {
        "n_estimators": trial.suggest_int("n_estimators", 200, 800),
        "max_depth": trial.suggest_int("max_depth", 3, 9),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "gamma": trial.suggest_float("gamma", 0.0, 5.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10)
    }
    model = XGBClassifier(use_label_encoder=False, eval_metric="mlogloss", random_state=42, **param)
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=42)
    scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy", n_jobs=1)
    return float(np.mean(scores))

# Entrenamiento
def tune_and_train(df):
    features = [
        "elo_home_before", "elo_away_before", "elo_diff",
        "home_avg_gf5", "home_avg_ga5", "home_winrate10",
        "away_avg_gf5", "away_avg_ga5", "away_winrate10",
        "h2h_goal_diff_prev5", "xg_diff", "home_adv"
    ]
    df = df.copy()
    X = df[features].fillna(0)
    y = df["result"].map({"Home Win": 0, "Draw": 1, "Away Win": 2})

    
    mask = ~X.isnull().any(axis=1)
    X = X[mask]; y = y[mask]


    def opt_objective(trial):
        return objective(trial, X, y)

    study = optuna.create_study(direction="maximize")
    study.optimize(opt_objective, n_trials=N_TRIALS, show_progress_bar=True)
    print("Best trial:", study.best_trial.params)


    best_params = study.best_trial.params
    best_model = XGBClassifier(use_label_encoder=False, eval_metric="mlogloss", random_state=42, **best_params)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    best_model.fit(X_train, y_train)

    preds = best_model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    cm = confusion_matrix(y_test, preds)
    print("Final test accuracy:", acc)
    print("Confusion matrix:\n", cm)

    # Modelo
    meta = {"model": best_model, "features": features, "optuna_best": study.best_trial.params}
    joblib.dump(meta, MODEL_PATH)
    print("Saved tuned model to", MODEL_PATH)

# MAIN
def main():
    print("Fetching matches...")
    df = fetch_matches()
    if df.empty:
        print("No data. Exiting.")
        return
    print(f"Fetched {len(df)} matches.")
    df = compute_dynamic_elo_and_features(df)
    df.to_csv(DATA_PATH, index=False)
    print("Saved enriched dataset to", DATA_PATH)
    tune_and_train(df)
    print("Done.")

if __name__ == "__main__":
    main()
