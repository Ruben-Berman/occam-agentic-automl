"""Quick CLI run, useful for testing without the UI.

    python cli.py data.csv target_column
    python cli.py --demo diabetes
    python cli.py --demo cancer --offline
    python cli.py --demo diabetes --agents strategist      # test one agent only
    python cli.py --demo diabetes --profile normal --no-cache
"""
import argparse
import os

import pandas as pd
from dotenv import load_dotenv
from sklearn.datasets import load_breast_cancer, load_diabetes

load_dotenv()
ap = argparse.ArgumentParser()
ap.add_argument("csv", nargs="?")
ap.add_argument("target", nargs="?")
ap.add_argument("--demo", choices=["diabetes", "cancer"])
ap.add_argument("--offline", action="store_true", help="skip the LLM agents")
ap.add_argument("--agents", help="comma list: strategist,critic,judge")
ap.add_argument("--profile", choices=["dev", "normal", "demo"])
ap.add_argument("--no-cache", action="store_true")
a = ap.parse_args()
if a.profile:
    os.environ["OCCAM_PROFILE"] = a.profile

from occam.orchestrator import run  # noqa: E402  (after env is set)

if a.demo:
    df = (load_diabetes if a.demo == "diabetes" else load_breast_cancer)(as_frame=True).frame
    target = "target"
else:
    df, target = pd.read_csv(a.csv), a.target

agents_on = set(a.agents.split(",")) if a.agents else None
for event, payload in run(df, target, use_llm=not a.offline, agents_on=agents_on, use_cache=not a.no_cache):
    print(f"\n=== {event.upper()} ===")
    if event == "selection":
        sel, board = payload
        print(board.drop(columns=["score", "fold_scores"], errors="ignore").to_string())
        print(sel)
    else:
        print(payload.to_string() if isinstance(payload, pd.DataFrame) else payload)
