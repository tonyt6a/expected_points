from __future__ import annotations

import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from expected_points.run_adjustments import run

SMOKE_CSV = ROOT / "examples" / "synthetic_possession_modeling_shots.csv"
OUT_DIR = ROOT / "output_smoke"


def make_synthetic_csv(path: Path) -> None:
    players_a = [1001, 1002, 1003, 1004, 1005]
    players_b = [2001, 2002, 2003, 2004, 2005]
    rows = []

    for i in range(120):
        offense = players_a if i % 2 == 0 else players_b
        defense = players_b if i % 2 == 0 else players_a
        endpoint = offense[i % 5]
        is_turnover = i % 11 == 0
        is_three = i % 3 == 0
        expected = 0.0 if is_turnover else (1.14 if is_three else 1.32)

        rows.append(
            {
                "game_id": "0000000001",
                "event_num": i + 1,
                "season_game_prefix": "00000",
                "player_id": endpoint,
                "player": f"Player {endpoint}",
                "team_id": 1 if i % 2 == 0 else 2,
                "opponent_team_id": 2 if i % 2 == 0 else 1,
                "period": 1 + (i // 30),
                "seconds_remaining": 720 - ((i * 5) % 720),
                "home_score_margin": (i % 17) - 8,
                "shot_type": "Turnover" if is_turnover else ("3PT Field Goal" if is_three else "2PT Field Goal"),
                "action_type": "Turnover_1" if is_turnover else ("Pullup Jump shot" if is_three else "Driving Layup Shot"),
                "shot_zone_basic": "Turnover" if is_turnover else ("Above the Break 3" if is_three else "Restricted Area"),
                "shot_zone_area": "Turnover" if is_turnover else "Center(C)",
                "shot_zone_range": "Turnover" if is_turnover else ("24+ ft." if is_three else "Less Than 8 ft."),
                "shot_distance": 0.0 if is_turnover else (25.0 if is_three else 2.0),
                "x": 0.0,
                "y": 0.0 if is_turnover else (240.0 if is_three else 10.0),
                "made": 0 if is_turnover else int(i % 2 == 0),
                "event_outcome_type": "turnover" if is_turnover else "shot",
                "shot_value": 0 if is_turnover else (3 if is_three else 2),
                "actual_points": 0,
                "posterior_make_prob": 0.0 if is_turnover else (0.38 if is_three else 0.66),
                "ft_attempts": 0,
                "posterior_ft_make_prob": 0.0,
                "expected_ft_points": 0.0,
                "bayes_expected_points": expected,
                "off_players": str(offense),
                "def_players": str(defense),
            }
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def main() -> None:
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    make_synthetic_csv(SMOKE_CSV)

    run(
        SimpleNamespace(
            modeling_csv=SMOKE_CSV,
            pbp_dir=ROOT / "missing_pbp",
            out_dir=OUT_DIR,
            alpha=25.0,
            min_possessions=10,
            max_rows=None,
        )
    )


if __name__ == "__main__":
    main()
