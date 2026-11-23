#!/usr/bin/env python
"""The required Project 4 evaluation (PROJECTS.md), exactly as specified.

    Model     configs/model-config/course_project/mimo_7b_inf.yaml
    Hardware  configs/hardware-config/course_project/a100_80GB_1gpu.yaml  (one A100 80 GB)
    Workload  batch 32 and 64, prompt 2048, output 128 and 256
    MTP       D = 3 guesses, acceptance p = 0.8 and 0.6

    Reported  time per output token, speedup over normal decode, peak memory

Normal decode is the unmodified simulator: the same model YAML without any
``project_param`` block. That gives 4 baseline runs and 8 MTP runs.

    python project4/required_eval.py

writes project4/results/required_evaluation.csv and required_evaluation.md.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import common  # noqa: E402

BATCHES = (32, 64)
PROMPT = 2048
OUTPUTS = (128, 256)
GUESSES = 3
ACCEPT_PROBS = (0.8, 0.6)


def build_cases():
    cases = []
    for batch in BATCHES:
        for output in OUTPUTS:
            cases.append(common.Case(
                name=f"normal_b{batch}_o{output}",
                model=common.make_model(batch=batch, prompt=PROMPT, output=output),
                labels={"batch": batch, "output": output, "decode": "normal"},
            ))
            for prob in ACCEPT_PROBS:
                cases.append(common.Case(
                    name=f"mtp_b{batch}_o{output}_p{prob}",
                    model=common.make_model(batch=batch, prompt=PROMPT, output=output,
                                            mtp={"guesses": GUESSES, "accept_prob": prob}),
                    labels={"batch": batch, "output": output, "decode": "mtp", "accept_prob": prob},
                ))
    return cases


def tabulate(results):
    by_name = {result["case"]: result for result in results}
    rows = []
    for batch in BATCHES:
        for output in OUTPUTS:
            normal = by_name[f"normal_b{batch}_o{output}"]
            for prob in ACCEPT_PROBS:
                run = by_name[f"mtp_b{batch}_o{output}_p{prob}"]
                summary = run["mtp"]
                # The normal-decode reference priced inside an MTP run must be the baseline run itself.
                if summary["normal_decode_time_s"] != normal["decode_time_s"]:
                    raise AssertionError(
                        f"baseline mismatch at batch {batch}, output {output}: "
                        f"{summary['normal_decode_time_s']!r} vs {normal['decode_time_s']!r}"
                    )
                first = summary["samples"][0]
                rows.append({
                    "batch": batch,
                    "prompt": PROMPT,
                    "output": output,
                    "D": GUESSES,
                    "p": prob,
                    "tokens_per_round": summary["tokens_per_round"],
                    "normal_ms_per_token": normal["time_per_output_token_s"] * 1e3,
                    "mtp_ms_per_token": run["time_per_output_token_s"] * 1e3,
                    "speedup": normal["decode_time_s"] / run["decode_time_s"],
                    "normal_tokens_per_s": normal["tokens_per_s"],
                    "mtp_tokens_per_s": run["tokens_per_s"],
                    "normal_step_ms": first["normal_step_s"] * 1e3,
                    "check_ms": first["check_s"] * 1e3,
                    "guess_ms": first["guess_s"] * 1e3,
                    "round_ms": first["round_s"] * 1e3,
                    "check_over_normal_step": first["check_s"] / first["normal_step_s"],
                    "normal_peak_gib": normal["memory"]["max_peak_gib"],
                    "mtp_peak_gib": run["memory"]["max_peak_gib"],
                    "normal_decode_peak_gib": normal["memory"]["decode_peak_gib"],
                    "mtp_decode_peak_gib": run["memory"]["decode_peak_gib"],
                    "mtp_weights_gib": summary["memory"]["weights"] / 2 ** 30,
                    "mtp_kv_cache_gib": summary["memory"]["kv_cache"] / 2 ** 30,
                    "fits_80gib": not run["memory"]["exceeds_capacity"],
                    "normal_prefill_s": normal["prefill_time_s"],
                    "mtp_prefill_s": run["prefill_time_s"],
                    "normal_ttft_s": normal["time_to_first_token_s"],
                    "mtp_ttft_s": run["time_to_first_token_s"],
                })
    return rows


def render_markdown(rows) -> str:
    timing = common.markdown_table(
        rows,
        ["batch", "output", "p", "tokens_per_round", "normal_ms_per_token", "mtp_ms_per_token", "speedup",
         "normal_peak_gib", "mtp_peak_gib"],
        {"tokens_per_round": ".3f", "normal_ms_per_token": ".3f", "mtp_ms_per_token": ".3f", "speedup": ".3f",
         "normal_peak_gib": ".2f", "mtp_peak_gib": ".2f"},
    )
    rounds = common.markdown_table(
        [row for row in rows if row["p"] == ACCEPT_PROBS[0]],
        ["batch", "output", "normal_step_ms", "check_ms", "check_over_normal_step", "guess_ms", "round_ms"],
        {"normal_step_ms": ".3f", "check_ms": ".3f", "check_over_normal_step": ".3f", "guess_ms": ".3f",
         "round_ms": ".3f"},
    )
    memory = common.markdown_table(
        [row for row in rows if row["p"] == ACCEPT_PROBS[0]],
        ["batch", "output", "normal_peak_gib", "mtp_peak_gib", "normal_decode_peak_gib", "mtp_decode_peak_gib",
         "mtp_weights_gib", "mtp_kv_cache_gib", "fits_80gib", "normal_prefill_s", "mtp_prefill_s"],
        {"normal_peak_gib": ".2f", "mtp_peak_gib": ".2f", "normal_decode_peak_gib": ".2f",
         "mtp_decode_peak_gib": ".2f", "mtp_weights_gib": ".2f", "mtp_kv_cache_gib": ".2f",
         "normal_prefill_s": ".3f", "mtp_prefill_s": ".3f"},
    )
    return "\n".join([
        "# Project 4: required evaluation",
        "",
        "MiMo-7B on one A100 80 GB, prompt 2048 tokens, MTP with D = 3 guesses per round.",
        "Generated by `python project4/required_eval.py`; do not edit by hand.",
        "",
        "## Time per output token, speedup and peak memory",
        "",
        "Times are per sequence (all sequences of the batch advance together). Peak memory is the",
        "larger of the prefill peak and the decode peak, per GPU, in GiB.",
        "",
        timing,
        "",
        "## What one round costs (first output position)",
        "",
        "A round is one check of D + 1 = 4 positions plus 3 guesses. `check_over_normal_step` is how",
        "much more the 4-position check costs than a normal 1-token decode step.",
        "",
        rounds,
        "",
        "## Memory and prefill",
        "",
        "The MTP columns include the three MTP layers, their projections and their KV cache. The",
        "peak is set by prefill at these workloads. The MTP layers also read the prompt, which adds",
        "to the prefill time.",
        "",
        memory,
        "",
    ])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jobs", type=int, default=None, help="parallel simulations (default: half the cores)")
    args = parser.parse_args(argv)

    results = common.run_cases(build_cases(), "required_evaluation", jobs=args.jobs)
    rows = tabulate(results)
    csv_path = os.path.join(common.RESULTS_DIR, "required_evaluation.csv")
    md_path = os.path.join(common.RESULTS_DIR, "required_evaluation.md")
    common.write_csv(csv_path, rows)
    with open(md_path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(render_markdown(rows))
    print(f"wrote {os.path.relpath(csv_path, common.REPO_ROOT)} and {os.path.relpath(md_path, common.REPO_ROOT)}")
    print()
    print(render_markdown(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
