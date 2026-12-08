#!/usr/bin/env python
"""Run the Group 15 credit-scoring pipeline.

Examples
--------
  python run_pipeline.py                       # everything, real data, full budget
  python run_pipeline.py --stages data tune    # just some stages
  python run_pipeline.py --stages tune --models hgb
  python run_pipeline.py --source synthetic --budget fast   # smoke test only
"""
import argparse
import time
import warnings

from src import config as C
from src import pipeline as PL

ORDER = ["data", "tune", "verify", "calibrate", "evaluate", "explain", "ablate", "report"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["real", "synthetic"], default="real")
    ap.add_argument("--budget", choices=list(C.BUDGETS), default="full")
    ap.add_argument("--stages", nargs="+", choices=ORDER + ["all"], default=["all"])
    ap.add_argument("--models", nargs="+", choices=C.MODEL_ORDER, default=C.MODEL_ORDER,
                    help="models to tune in the 'tune' stage")
    ap.add_argument("--no-pdf", action="store_true", help="export LaTeX tables but do not compile")
    a = ap.parse_args()
    stages = ORDER if "all" in a.stages else [s for s in ORDER if s in a.stages]
    warnings.filterwarnings("ignore", category=FutureWarning)
    for st in stages:
        t0 = time.time()
        PL._log(f"=== stage {st} ===")
        if st == "data":
            PL.stage_data(a.source, a.budget)
        elif st == "tune":
            PL.stage_tune(a.models)
        elif st == "report":
            PL.stage_report(compile_pdf=not a.no_pdf)
        else:
            PL.STAGES[st]()
        PL._log(f"=== {st} done in {time.time() - t0:.0f}s ===")


if __name__ == "__main__":
    main()
