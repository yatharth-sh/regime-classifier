"""Train + evaluate from the command line (the Train page on the website does the same thing).

    python run_pipeline.py            # full grid search (4 x 4)
    python run_pipeline.py --quick    # small grid (2 x 2), faster
    python run_pipeline.py --refresh  # re-download market data first (needs internet)
"""
import argparse
import json

from src.pipeline import train_all

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="small 2 x 2 grid")
    ap.add_argument("--refresh", action="store_true", help="re-download market data")
    a = ap.parse_args()
    meta = train_all(quick=a.quick, refresh=a.refresh)
    print(json.dumps({k: meta[k] for k in ["best_params", "cv_macro_f1", "test_metrics"]}, indent=1))
