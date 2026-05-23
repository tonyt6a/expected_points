from __future__ import annotations

import ast
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler


BASE_NUMERIC_COLS = [
    "period",
    "seconds_remaining",
    "home_score_margin",
    "event_player_fouls",
    "avg_off_fouls",
    "avg_def_fouls",
    "max_off_fouls",
    "max_def_fouls",
    "off_foul_trouble_count",
    "def_foul_trouble_count",
]

TERMINAL_NUMERIC_COLS = [
    "shot_distance",
    "x",
    "y",
    "ft_attempts",
    "expected_ft_points",
    "posterior_make_prob",
    "posterior_ft_make_prob",
]

CREATION_CATEGORICAL_COLS = [
    "score_margin_bucket",
    "quarter_time_bucket",
    "prev_off_terminal_bucket",
    "prev_off_ep_bucket",
    "prev_def_terminal_bucket",
]

TERMINAL_CATEGORICAL_COLS = [
    "event_outcome_type",
    "shot_type",
    "action_type",
    "shot_zone_basic",
    "shot_zone_area",
    "shot_zone_range",
    "terminal_bucket",
    "action_bucket",
    "shot_distance_bucket",
    "assist_context",
    "self_creation_proxy",
]

INTERACTION_COLS = [
    "terminal_bucket",
    "action_bucket",
    "assist_context",
    "quarter_time_bucket",
    "score_margin_bucket",
]


@dataclass(frozen=True)
class ModelSpec:
    name: str
    target_col: str
    numeric_cols: list[str]
    categorical_cols: list[str]
    include_lineups: bool = True
    include_endpoint_player: bool = False
    include_off_context_interactions: bool = False
    include_endpoint_context_interactions: bool = False
    interaction_cols: list[str] | None = None


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def result_set(data: dict, name: str) -> dict | None:
    for item in data.get("resultSets", []):
        if item.get("name") == name:
            return item
    return None


def rows_as_dicts(data: dict, name: str) -> list[dict]:
    item = result_set(data, name)
    if item is None:
        return []
    headers = item.get("headers", [])
    return [dict(zip(headers, row)) for row in item.get("rowSet", [])]


def safe_int(value) -> int | None:
    try:
        if value is None or pd.isna(value):
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def parse_players(value) -> list[int]:
    if isinstance(value, list):
        return [int(v) for v in value]
    if pd.isna(value):
        return []
    return [int(v) for v in ast.literal_eval(value)]


def load_modeling_csv(path: Path, max_rows: int | None = None) -> pd.DataFrame:
    df = pd.read_csv(path)
    if max_rows is not None:
        df = df.head(max_rows).copy()
    df = df.dropna(subset=["bayes_expected_points"]).copy()
    df["game_id"] = df["game_id"].astype(str).str.zfill(10)
    df["off_players"] = df["off_players"].apply(parse_players)
    df["def_players"] = df["def_players"].apply(parse_players)
    return df.sort_values(["game_id", "event_num"]).reset_index(drop=True)


def load_assists_by_event(game_ids: list[str], pbp_dir: Path) -> dict[tuple[str, int], int]:
    assists = {}
    for game_id in game_ids:
        path = pbp_dir / f"stats_{game_id}.json"
        if not path.exists():
            continue
        for row in rows_as_dicts(read_json(path), "PlayByPlay"):
            if safe_int(row.get("EVENTMSGTYPE")) != 1:
                continue
            event_num = safe_int(row.get("EVENTNUM"))
            assister = safe_int(row.get("PLAYER2_ID"))
            if event_num is not None and assister not in {None, 0}:
                assists[(game_id, event_num)] = int(assister)
    return assists


def add_assist_context(df: pd.DataFrame, pbp_dir: Path | None) -> pd.DataFrame:
    out = df.copy()
    out["assist_context"] = "not_made_fg"
    out["assister_id"] = np.nan

    if pbp_dir is None:
        out.loc[out["event_outcome_type"].eq("shot"), "assist_context"] = "unknown_fg"
        return out

    assists = load_assists_by_event(sorted(out["game_id"].unique()), pbp_dir)
    assister_values = []
    assist_context = []

    for row in out.itertuples(index=False):
        key = (row.game_id, safe_int(row.event_num))
        assister = assists.get(key)
        assister_values.append(float(assister) if assister is not None else np.nan)

        is_made_fg = getattr(row, "made", 0) == 1 and getattr(row, "shot_value", 0) in {2, 3}
        if not is_made_fg:
            assist_context.append("not_made_fg")
        elif assister is None:
            assist_context.append("unassisted_made_fg")
        else:
            assist_context.append("assisted_made_fg")

    out["assister_id"] = assister_values
    out["assist_context"] = assist_context
    return out


def action_bucket(action_type: str, event_outcome_type: str) -> str:
    text = str(action_type or "").lower()
    outcome = str(event_outcome_type or "").lower()

    if "turnover" in outcome or "turnover" in text:
        return "turnover"
    if "free throw" in text or "free_throw" in text or "free" in outcome:
        return "free_throw"
    if any(key in text for key in ["pullup", "step back", "fadeaway", "turnaround"]):
        return "self_created_jumper"
    if any(key in text for key in ["driving", "running"]):
        return "self_created_drive"
    if "post" in text or "hook" in text:
        return "post_or_hook"
    if any(key in text for key in ["alley oop", "cutting", "dunk", "layup"]):
        return "rim_finish"
    if "putback" in text or "tip" in text:
        return "rebound_finish"
    if "jump" in text:
        return "jumper"
    return "other"


def terminal_bucket_from_values(
    event_outcome_type,
    shot_type,
    shot_zone_basic,
    shot_zone_area,
    shot_zone_range,
) -> str:
    outcome = str(event_outcome_type or "").lower()
    shot_type = str(shot_type or "").lower()
    zone_basic = str(shot_zone_basic or "").lower()
    zone_area = str(shot_zone_area or "").lower()
    zone_range = str(shot_zone_range or "").lower()

    if "turnover" in outcome:
        return "turnover"
    if "free" in outcome or "free throw" in shot_type:
        return "free_throw_trip"
    if "restricted area" in zone_basic or "less than 8" in zone_range:
        return "rim"
    if "3pt" in shot_type and "corner" in zone_basic:
        return "corner_three"
    if "3pt" in shot_type:
        return "above_break_three"
    if "mid-range" in zone_basic:
        return "midrange"
    if "paint" in zone_basic:
        return "paint_non_rim"
    if "center" in zone_area:
        return "center_floor_other"
    return "other"


def shot_distance_bucket(distance) -> str:
    try:
        value = float(distance)
    except (TypeError, ValueError):
        return "unknown"
    if value <= 3:
        return "rim"
    if value <= 10:
        return "short_paint"
    if value <= 16:
        return "mid_short"
    if value <= 23:
        return "long_two"
    return "three_range"


def margin_bucket(margin) -> str:
    try:
        value = float(margin)
    except (TypeError, ValueError):
        return "unknown"
    if value <= -15:
        return "trailing_big"
    if value <= -6:
        return "trailing"
    if value < 6:
        return "close"
    if value < 15:
        return "leading"
    return "leading_big"


def quarter_time_bucket(seconds_remaining) -> str:
    try:
        value = float(seconds_remaining)
    except (TypeError, ValueError):
        return "unknown"
    if value <= 24:
        return "period_final_24"
    if value <= 120:
        return "period_late"
    if value >= 600:
        return "period_early"
    return "period_middle"


def ep_bucket(value) -> str:
    try:
        ep = float(value)
    except (TypeError, ValueError):
        return "unknown"
    if ep <= 0.05:
        return "empty"
    if ep < 0.9:
        return "low"
    if ep < 1.25:
        return "average"
    if ep < 1.55:
        return "good"
    return "great"


def add_context_features(df: pd.DataFrame, pbp_dir: Path | None = None) -> pd.DataFrame:
    out = add_assist_context(df, pbp_dir)
    out["terminal_bucket"] = [
        terminal_bucket_from_values(outcome, shot_type, zone_basic, zone_area, zone_range)
        for outcome, shot_type, zone_basic, zone_area, zone_range in zip(
            out["event_outcome_type"],
            out["shot_type"],
            out["shot_zone_basic"],
            out["shot_zone_area"],
            out["shot_zone_range"],
        )
    ]
    out["action_bucket"] = [
        action_bucket(action, outcome)
        for action, outcome in zip(out["action_type"], out["event_outcome_type"])
    ]
    out["shot_distance_bucket"] = out["shot_distance"].apply(shot_distance_bucket)
    out["score_margin_bucket"] = out["home_score_margin"].apply(margin_bucket)
    out["quarter_time_bucket"] = out["seconds_remaining"].apply(quarter_time_bucket)
    out["self_creation_proxy"] = np.where(
        out["action_bucket"].isin(["self_created_jumper", "self_created_drive", "post_or_hook"]),
        "self_created_proxy",
        "not_self_created_proxy",
    )

    prev_off_terminal = []
    prev_off_ep = []
    prev_def_terminal = []
    previous_by_team: dict[tuple[str, int], tuple[str, str]] = {}
    context_cols = [
        "game_id",
        "team_id",
        "opponent_team_id",
        "terminal_bucket",
        "bayes_expected_points",
    ]

    for row in out[context_cols].itertuples(index=False):
        game_id = row.game_id
        team_id = safe_int(row.team_id)
        opp_id = safe_int(row.opponent_team_id)

        off_prev = None
        if team_id is not None:
            off_prev = previous_by_team.get((game_id, team_id))
        prev_off_terminal.append(off_prev[0] if off_prev else "none")
        prev_off_ep.append(off_prev[1] if off_prev else "none")

        def_prev = None
        if opp_id is not None:
            def_prev = previous_by_team.get((game_id, opp_id))
        prev_def_terminal.append(def_prev[0] if def_prev else "none")

        if team_id is not None:
            previous_by_team[(game_id, team_id)] = (
                row.terminal_bucket,
                ep_bucket(row.bayes_expected_points),
            )

    out["prev_off_terminal_bucket"] = prev_off_terminal
    out["prev_off_ep_bucket"] = prev_off_ep
    out["prev_def_terminal_bucket"] = prev_def_terminal
    return out


def player_name_map(df: pd.DataFrame) -> dict[int, str]:
    names = {}
    for row in df.itertuples(index=False):
        player_id = safe_int(getattr(row, "player_id", None))
        player = getattr(row, "player", None)
        if player_id is not None and isinstance(player, str) and player.strip():
            names.setdefault(player_id, player)
    return names


def count_players(df: pd.DataFrame, col: str) -> dict[int, int]:
    counts = defaultdict(int)
    for players in df[col]:
        for player_id in players:
            counts[int(player_id)] += 1
    return dict(counts)


def endpoint_counts(df: pd.DataFrame) -> dict[int, int]:
    counts = defaultdict(int)
    for player_id in df["player_id"]:
        value = safe_int(player_id)
        if value is not None and value != 0:
            counts[value] += 1
    return dict(counts)


def build_design_matrix(
    df: pd.DataFrame,
    spec: ModelSpec,
) -> tuple[sparse.csr_matrix, list[str], StandardScaler, DictVectorizer]:
    numeric_cols = [col for col in spec.numeric_cols if col in df.columns]
    categorical_cols = [col for col in spec.categorical_cols if col in df.columns]
    interaction_cols = spec.interaction_cols or []

    numeric = df[numeric_cols].fillna(0.0).astype(float) if numeric_cols else pd.DataFrame(index=df.index)
    scaler = StandardScaler()
    if numeric_cols:
        x_num = sparse.csr_matrix(scaler.fit_transform(numeric))
    else:
        x_num = sparse.csr_matrix((len(df), 0))

    dict_rows = []
    for row in df.itertuples(index=False):
        features = {}

        for col in categorical_cols:
            features[f"{col}={getattr(row, col, 'unknown')}"] = 1.0

        if spec.include_lineups:
            for player_id in getattr(row, "off_players"):
                features[f"off_{int(player_id)}"] = 1.0
            for player_id in getattr(row, "def_players"):
                features[f"def_{int(player_id)}"] = 1.0

        endpoint_player = safe_int(getattr(row, "player_id", None))
        if spec.include_endpoint_player and endpoint_player not in {None, 0}:
            features[f"endpoint_{endpoint_player}"] = 1.0

        if spec.include_off_context_interactions:
            for player_id in getattr(row, "off_players"):
                for col in interaction_cols:
                    features[f"offctx_{int(player_id)}__{col}={getattr(row, col, 'unknown')}"] = 1.0

        if (
            spec.include_endpoint_context_interactions
            and endpoint_player not in {None, 0}
        ):
            for col in interaction_cols:
                features[f"endctx_{endpoint_player}__{col}={getattr(row, col, 'unknown')}"] = 1.0

        dict_rows.append(features)

    vectorizer = DictVectorizer(sparse=True)
    x_sparse = vectorizer.fit_transform(dict_rows)
    x = sparse.hstack([x_num, x_sparse], format="csr")
    feature_names = numeric_cols + list(vectorizer.get_feature_names_out())
    return x, feature_names, scaler, vectorizer


def evaluate(y_true: np.ndarray, pred: np.ndarray) -> dict:
    return {
        "rmse": float(mean_squared_error(y_true, pred) ** 0.5),
        "mae": float(mean_absolute_error(y_true, pred)),
        "r2": float(r2_score(y_true, pred)),
        "corr": float(np.corrcoef(y_true, pred)[0, 1]) if len(y_true) > 1 else None,
    }


def fit_ridge_model(
    df: pd.DataFrame,
    spec: ModelSpec,
    alpha: float,
) -> dict:
    model_df = df.dropna(subset=[spec.target_col]).copy()
    x, feature_names, scaler, vectorizer = build_design_matrix(model_df, spec)
    y = model_df[spec.target_col].astype(float).to_numpy()
    split_idx = int(len(model_df) * 0.8)

    model = Ridge(alpha=alpha, solver="lsqr")
    model.fit(x[:split_idx], y[:split_idx])
    pred = model.predict(x)

    coef = pd.DataFrame({"feature": feature_names, "coef": model.coef_})
    metrics = {
        "train": evaluate(y[:split_idx], pred[:split_idx]),
        "test": evaluate(y[split_idx:], pred[split_idx:]),
    }

    return {
        "spec": spec,
        "df": model_df,
        "x": x,
        "y": y,
        "pred": pred,
        "model": model,
        "coef": coef,
        "metrics": metrics,
        "split_idx": split_idx,
        "scaler": scaler,
        "vectorizer": vectorizer,
    }


def extract_feature_effects(
    df: pd.DataFrame,
    coef: pd.DataFrame,
    prefixes: tuple[str, ...],
) -> pd.DataFrame:
    names = player_name_map(df)
    off_counts = count_players(df, "off_players")
    def_counts = count_players(df, "def_players")
    end_counts = endpoint_counts(df)
    rows = []

    for feature, value in zip(coef["feature"], coef["coef"]):
        for prefix in prefixes:
            if not feature.startswith(prefix):
                continue
            player_text = feature.removeprefix(prefix)
            if not player_text.isdigit():
                continue
            player_id = int(player_text)
            if prefix == "off_":
                side = "offense"
                possessions = off_counts.get(player_id, 0)
            elif prefix == "def_":
                side = "defense_ep_allowed"
                possessions = def_counts.get(player_id, 0)
            else:
                side = "endpoint"
                possessions = end_counts.get(player_id, 0)
            rows.append(
                {
                    "player_id": player_id,
                    "player": names.get(player_id),
                    "side": side,
                    "possessions": possessions,
                    "coef_ep_per_possession": float(value),
                    "impact_per_100": float(value) * 100.0,
                }
            )

    return pd.DataFrame(rows)


def summarize_interaction_contributions(
    df: pd.DataFrame,
    coef: pd.DataFrame,
    interaction_cols: list[str],
) -> pd.DataFrame:
    names = player_name_map(df)
    coef_map = dict(zip(coef["feature"], coef["coef"]))
    totals = defaultdict(float)
    counts = defaultdict(int)

    for row in df.itertuples(index=False):
        for player_id in getattr(row, "off_players"):
            player_id = int(player_id)
            contribution = float(coef_map.get(f"off_{player_id}", 0.0))
            for col in interaction_cols:
                key = f"offctx_{player_id}__{col}={getattr(row, col, 'unknown')}"
                contribution += float(coef_map.get(key, 0.0))
            totals[player_id] += contribution
            counts[player_id] += 1

    rows = []
    for player_id, total in totals.items():
        count = counts[player_id]
        rows.append(
            {
                "player_id": player_id,
                "player": names.get(player_id),
                "offensive_possessions": count,
                "avg_interaction_ep": total / count if count else 0.0,
                "interaction_impact_per_100": 100.0 * total / count if count else 0.0,
            }
        )

    return (
        pd.DataFrame(rows)
        .sort_values("interaction_impact_per_100", ascending=False)
        .reset_index(drop=True)
    )


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
