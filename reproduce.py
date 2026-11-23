#!/usr/bin/env python
"""One-shot reproduction of every Project 4 (MTP speculative decoding) result.

    python reproduce.py

runs, in order:

  1. the required evaluation       -> project4/results/required_evaluation.csv / .md
  2. the validation (DeepSeek-V3)  -> project4/results/validation.csv / .md
  3. the case studies              -> project4/results/batch.csv, depth.csv, hardware.csv,
                                      max_batch.csv, modelling.csv, mimo_published_acceptance.csv,
                                      case_studies.md and figures/*.png

About 100 simulations in total. They run in parallel (half the cores by default); expect roughly
15 minutes on a 16-core machine. Every simulation is deterministic, so the outputs are identical
from run to run.

Options:
  --jobs N            parallel simulations
  --skip-validation   leave out the six DeepSeek-V3 simulations (the slowest part)
  --check             first verify that, with MTP off, every output of the simulator is
                      byte-identical to the upstream code (needs git; about 2 minutes)
"""

from __future__ import annotations

import argparse
import os
import sys
import time

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(REPO_ROOT, "project4"))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jobs", type=int, default=None, help="parallel simulations (default: half the cores)")
    parser.add_argument("--skip-validation", action="store_true", help="skip the slow DeepSeek-V3 validation runs")
    parser.add_argument("--check", action="store_true", help="also run the byte-exact regression against upstream")
    args = parser.parse_args(argv)
    jobs = ["--jobs", str(args.jobs)] if args.jobs else []

    import case_studies
    import regress
    import required_eval
    import validation

    started = time.perf_counter()
    steps = []
    if args.check:
        steps.append(("regression against upstream (MTP off must change nothing)", lambda: regress.main(jobs)))
    steps.append(("required evaluation", lambda: required_eval.main(jobs)))
    if not args.skip_validation:
        steps.append(("validation against published DeepSeek-V3 data", lambda: validation.main(jobs)))
    steps.append(("case studies", lambda: case_studies.main(jobs)))

    for number, (title, run) in enumerate(steps, start=1):
        print(f"\n===== {number}/{len(steps)}: {title} =====", flush=True)
        status = run()
        if status:
            print(f"Step failed: {title}")
            return status

    results = os.path.join("project4", "results")
    print(f"\nAll done in {(time.perf_counter() - started) / 60:.1f} minutes. Results are in {results}:")
    for name in sorted(os.listdir(os.path.join(REPO_ROOT, results))):
        print(f"  {os.path.join(results, name)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
