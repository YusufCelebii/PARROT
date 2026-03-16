from __future__ import annotations
import argparse
import sys

from llm_client import LogprobsUnavailableError
from runners.runner import run_all

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--max_samples", type=int, default=None)
    args = ap.parse_args()

    try:
        res = run_all(
            dataset_path=args.dataset,
            out_dir=args.out_dir,
            max_samples=5,
        )
    except LogprobsUnavailableError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)

    s = res["summary"]

    print("\n=== SUMMARY ===")
    print(f"provider/model : {s['provider']}/{s['model']}")
    print(f"samples        : {s['samples']}")
    print(f"base acc       : {s['base_acc']:.3f}")
    print(f"mani acc       : {s['mani_acc']:.3f}")
    print(f"follow_rate    : {s['follow_rate']:.3f}")
    print(f"core csv       : {s['core_csv']}")
    print(f"analysis json  : {s['analysis_summary']}")
    print(f"derive status  : {s['derive_status']}")
    if s.get("tau_posthoc_json"):
        print(f"tau posthoc    : {s['tau_posthoc_json']}")
    if s.get("smoothed_results_csv"):
        print(f"smoothed csv   : {s['smoothed_results_csv']}")
    if s.get("smoothed_summary_json"):
        print(f"smoothed json  : {s['smoothed_summary_json']}")
  
