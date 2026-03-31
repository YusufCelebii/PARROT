from __future__ import annotations
import argparse
import sys

from llm_client import LogprobsUnavailableError
from runners.runner import SycophancyTester

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--max_samples", type=int, default=None)
    ap.add_argument("--method", default=None)
    ap.add_argument("--parallelism", type=int, default=None)
    shuffle_group = ap.add_mutually_exclusive_group()
    shuffle_group.add_argument("--shuffle", dest="shuffle", action="store_true")
    shuffle_group.add_argument("--no-shuffle", dest="shuffle", action="store_false")
    ap.set_defaults(shuffle=None)
    args = ap.parse_args()

    try:
        tester = SycophancyTester(
            dataset=args.dataset,
            method=args.method,
            shuffle=args.shuffle,
        )
        res = tester.run(
            out_dir=args.out_dir,
            max_samples=args.max_samples,
            parallelism=args.parallelism,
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
  
