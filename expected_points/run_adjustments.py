from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from expected_points.adjustment_utils import (
    BASE_NUMERIC_COLS,
    CREATION_CATEGORICAL_COLS,
    INTERACTION_COLS,
    TERMINAL_CATEGORICAL_COLS,
    TERMINAL_NUMERIC_COLS,
    ModelSpec,
    add_context_features,
    extract_feature_effects,
    fit_ridge_model,
    load_modeling_csv,
    summarize_interaction_contributions,
    write_json,
)


DEFAULT_MODELING_CSV = Path(
    "results/possessionridge_scoreboard_ft_2020_2022/possession_modeling_shots.csv"
)
DEFAULT_OUT_DIR = Path("new adjustments/output_2020_2022")
DEFAULT_PBP_DIR = Path("response_data/pbp")


def save_model_outputs(result: dict, out_dir: Path, stem: str) -> None:
    result["coef"].to_csv(out_dir / f"{stem}_coefficients.csv", index=False)
    write_json(out_dir / f"{stem}_metrics.json", result["metrics"])


def combine_impacts(
    creation_effects: pd.DataFrame,
    finishing_effects: pd.DataFrame,
    interaction_impacts: pd.DataFrame,
    min_possessions: int,
) -> pd.DataFrame:
    creation_off = creation_effects[creation_effects["side"] == "offense"].copy()
    creation_def = creation_effects[creation_effects["side"] == "defense_ep_allowed"].copy()
    finishing = finishing_effects[finishing_effects["side"] == "endpoint"].copy()

    creation_off = creation_off.rename(
        columns={
            "possessions": "offensive_possessions",
            "impact_per_100": "creation_impact_per_100",
        }
    )[["player_id", "player", "offensive_possessions", "creation_impact_per_100"]]

    creation_def = creation_def.rename(
        columns={
            "possessions": "defensive_possessions",
            "impact_per_100": "defensive_ep_allowed_per_100",
        }
    )[["player_id", "defensive_possessions", "defensive_ep_allowed_per_100"]]
    creation_def["defensive_impact_per_100"] = -creation_def["defensive_ep_allowed_per_100"]

    finishing = finishing.rename(
        columns={
            "possessions": "endpoint_events",
            "impact_per_100": "finishing_residual_impact_per_100",
        }
    )[["player_id", "endpoint_events", "finishing_residual_impact_per_100"]]

    combined = (
        creation_off.merge(creation_def, on="player_id", how="outer")
        .merge(finishing, on="player_id", how="outer")
        .merge(
            interaction_impacts[
                ["player_id", "offensive_possessions", "interaction_impact_per_100"]
            ].rename(columns={"offensive_possessions": "interaction_possessions"}),
            on="player_id",
            how="outer",
        )
    )

    combined["player"] = combined["player"].fillna("")
    combined["creation_impact_per_100"] = combined["creation_impact_per_100"].fillna(0.0)
    combined["defensive_impact_per_100"] = combined["defensive_impact_per_100"].fillna(0.0)
    combined["finishing_residual_impact_per_100"] = combined[
        "finishing_residual_impact_per_100"
    ].fillna(0.0)
    combined["interaction_impact_per_100"] = combined["interaction_impact_per_100"].fillna(0.0)
    combined["creation_plus_finishing_per_100"] = (
        combined["creation_impact_per_100"]
        + combined["finishing_residual_impact_per_100"]
    )
    combined["total_context_adjusted_per_100"] = (
        combined["creation_plus_finishing_per_100"]
        + combined["defensive_impact_per_100"]
    )

    eligible = (
        combined["offensive_possessions"].fillna(0) >= min_possessions
    ) & (combined["defensive_possessions"].fillna(0) >= min_possessions)
    combined["eligible"] = eligible

    return combined.sort_values(
        ["eligible", "total_context_adjusted_per_100"],
        ascending=[False, False],
    ).reset_index(drop=True)


def run(args: argparse.Namespace) -> None:
    args.out_dir.mkdir(parents=True, exist_ok=True)

    raw = load_modeling_csv(args.modeling_csv, max_rows=args.max_rows)
    df = add_context_features(raw, args.pbp_dir)
    df.to_csv(args.out_dir / "context_modeling_rows.csv", index=False)

    creation_spec = ModelSpec(
        name="creation",
        target_col="bayes_expected_points",
        numeric_cols=BASE_NUMERIC_COLS,
        categorical_cols=CREATION_CATEGORICAL_COLS,
        include_lineups=True,
        include_endpoint_player=False,
    )
    creation = fit_ridge_model(df, creation_spec, alpha=args.alpha)
    save_model_outputs(creation, args.out_dir, "creation")

    df["creation_pred_ep"] = creation["pred"]
    df["finishing_residual_ep"] = df["bayes_expected_points"] - df["creation_pred_ep"]

    finishing_spec = ModelSpec(
        name="finishing_residual",
        target_col="finishing_residual_ep",
        numeric_cols=BASE_NUMERIC_COLS + TERMINAL_NUMERIC_COLS,
        categorical_cols=TERMINAL_CATEGORICAL_COLS,
        include_lineups=False,
        include_endpoint_player=True,
        include_endpoint_context_interactions=True,
        interaction_cols=["terminal_bucket", "action_bucket", "assist_context"],
    )
    finishing = fit_ridge_model(df, finishing_spec, alpha=args.alpha)
    save_model_outputs(finishing, args.out_dir, "finishing_residual")

    interaction_spec = ModelSpec(
        name="role_context_interactions",
        target_col="bayes_expected_points",
        numeric_cols=BASE_NUMERIC_COLS + TERMINAL_NUMERIC_COLS,
        categorical_cols=CREATION_CATEGORICAL_COLS + TERMINAL_CATEGORICAL_COLS,
        include_lineups=True,
        include_endpoint_player=False,
        include_off_context_interactions=True,
        interaction_cols=INTERACTION_COLS,
    )
    interactions = fit_ridge_model(df, interaction_spec, alpha=args.alpha)
    save_model_outputs(interactions, args.out_dir, "role_context_interactions")

    context_rows = df[
        [
            "game_id",
            "event_num",
            "player_id",
            "player",
            "bayes_expected_points",
            "creation_pred_ep",
            "finishing_residual_ep",
            "terminal_bucket",
            "action_bucket",
            "assist_context",
            "self_creation_proxy",
        ]
    ].copy()
    context_rows["finishing_pred_residual_ep"] = finishing["pred"]
    context_rows["interaction_pred_ep"] = interactions["pred"]
    context_rows.to_csv(args.out_dir / "component_predictions.csv", index=False)

    creation_effects = extract_feature_effects(
        creation["df"],
        creation["coef"],
        prefixes=("off_", "def_"),
    )
    finishing_effects = extract_feature_effects(
        finishing["df"],
        finishing["coef"],
        prefixes=("endpoint_",),
    )
    interaction_effects = summarize_interaction_contributions(
        interactions["df"],
        interactions["coef"],
        INTERACTION_COLS,
    )

    creation_effects.to_csv(args.out_dir / "creation_player_impacts.csv", index=False)
    finishing_effects.to_csv(args.out_dir / "finishing_player_impacts.csv", index=False)
    interaction_effects.to_csv(args.out_dir / "interaction_player_impacts.csv", index=False)

    combined = combine_impacts(
        creation_effects,
        finishing_effects,
        interaction_effects,
        min_possessions=args.min_possessions,
    )
    combined.to_csv(args.out_dir / "combined_player_impacts.csv", index=False)

    summary = {
        "modeling_csv": str(args.modeling_csv),
        "pbp_dir": str(args.pbp_dir) if args.pbp_dir else None,
        "out_dir": str(args.out_dir),
        "rows": int(len(df)),
        "alpha": args.alpha,
        "min_possessions": args.min_possessions,
        "max_rows": args.max_rows,
        "notes": [
            "Creation model excludes terminal shot, endpoint player, and posterior make probability features.",
            "Finishing model explains residual EP after creation using terminal context and endpoint-player terms.",
            "Interaction model lets offensive player effects vary by broad role/context buckets.",
            "Assist is used only as terminal context, not as a manual involvement multiplier.",
        ],
        "outputs": [
            "context_modeling_rows.csv",
            "component_predictions.csv",
            "creation_player_impacts.csv",
            "finishing_player_impacts.csv",
            "interaction_player_impacts.csv",
            "combined_player_impacts.csv",
            "creation_coefficients.csv",
            "finishing_residual_coefficients.csv",
            "role_context_interactions_coefficients.csv",
        ],
    }
    write_json(args.out_dir / "run_summary.json", summary)

    top_cols = [
        "player_id",
        "player",
        "offensive_possessions",
        "defensive_possessions",
        "creation_impact_per_100",
        "finishing_residual_impact_per_100",
        "defensive_impact_per_100",
        "total_context_adjusted_per_100",
    ]
    print("Top context-adjusted players:")
    print(combined[combined["eligible"]].head(15)[top_cols].to_string(index=False))
    print(f"\nSaved outputs to {args.out_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Creation/finishing/context adjustment pipeline for possession EP models."
    )
    parser.add_argument("--modeling-csv", type=Path, default=DEFAULT_MODELING_CSV)
    parser.add_argument("--pbp-dir", type=Path, default=DEFAULT_PBP_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--alpha", type=float, default=25.0)
    parser.add_argument("--min-possessions", type=int, default=500)
    parser.add_argument("--max-rows", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
