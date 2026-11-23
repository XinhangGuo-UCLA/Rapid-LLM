#!/usr/bin/env python
"""Validate the MTP model against published data.

Two published data points, both for DeepSeek-V3:

1. Speed (DeepSeek-V3 Technical Report, arXiv:2412.19437). The model predicts one
   additional token with one MTP module (D = 1, Section 4.2). Used for speculative
   decoding, the acceptance rate of the second token is 85% to 90% and decoding
   reaches 1.8 times the tokens per second (Section 5.4.3).

2. Size (DeepSeek-V3 model card on Hugging Face, "Model Downloads"). The released
   weights are 685B parameters: 671B for the main model and 14B for the MTP module.

What we do: model DeepSeek-V3 (the repository's DeepSeekV3_inf.yaml, which follows
the published architecture) with D = 1, and compare the predicted speedup for
acceptance 85% to 90% with 1.8x, and the modelled MTP weights with 14B.

What the speed comparison can and cannot show. The report does not say on which
hardware, at which batch size or with which serving stack the 1.8x was measured, so
the measurement itself cannot be reproduced. We run a single-GPU what-if (the 671B
model does not fit in one GPU's memory; RAPID-LLM still prices the time). What is
tested is the cost structure of a round: with one guess, a round must cost only a
few percent more than a normal decode step, otherwise 85-90% acceptance could not
give 1.8x.

    python project4/validation.py

writes project4/results/validation.csv and validation.md.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import common  # noqa: E402

DEEPSEEK = "DeepSeekV3_inf.yaml"
PUBLISHED_SPEEDUP = 1.8
PUBLISHED_SPEEDUP_ROUNDING = (1.75, 1.85)     # "1.8 times" is quoted to one decimal
PUBLISHED_ACCEPTANCE = (0.85, 0.90)
PUBLISHED_MTP_PARAMS_BILLION = 14.0
PROMPT, OUTPUT = 2048, 128
BATCHES = (1, 8, 32)
HARDWARE = (("A100", common.A100), ("H100", common.H100))


def build_cases():
    cases = []
    for hw_label, hardware in HARDWARE:
        for batch in BATCHES:
            cases.append(common.Case(
                name=f"deepseek_v3_{hw_label}_b{batch}",
                model=common.make_model(base=DEEPSEEK, batch=batch, prompt=PROMPT, output=OUTPUT,
                                        mtp={"guesses": 1, "accept_prob": PUBLISHED_ACCEPTANCE[0]}),
                hardware=hardware,
                labels={"hardware": hw_label, "batch": batch},
            ))
    return cases


def tabulate(results):
    rows = []
    low_p, high_p = PUBLISHED_ACCEPTANCE
    for result in results:
        summary = result["mtp"]
        first = summary["samples"][0]
        low = common.at_acceptance(result, low_p)["speedup"]
        high = common.at_acceptance(result, high_p)["speedup"]
        middle = common.at_acceptance(result, 0.5 * (low_p + high_p))["speedup"]
        rows.append({
            "hardware": result["labels"]["hardware"],
            "batch": result["labels"]["batch"],
            "normal_step_ms": first["normal_step_s"] * 1e3,
            "check_ms": first["check_s"] * 1e3,
            "guess_ms": first["guess_s"] * 1e3,
            "round_over_normal": common.round_cost_ratio(result),
            "predicted_speedup_p85": low,
            "predicted_speedup_p875": middle,
            "predicted_speedup_p90": high,
            "published_speedup": PUBLISHED_SPEEDUP,
            "error_at_p875_percent": (middle - PUBLISHED_SPEEDUP) / PUBLISHED_SPEEDUP * 100.0,
            "overlaps_published_rounding": low <= PUBLISHED_SPEEDUP_ROUNDING[1] and high >= PUBLISHED_SPEEDUP_ROUNDING[0],
            "mtp_module_params_billion": summary["memory"]["weights"] / 2.0 / 1e9,  # bf16: 2 bytes per parameter
        })
    return rows


def render_markdown(rows) -> str:
    table = common.markdown_table(
        rows,
        ["hardware", "batch", "normal_step_ms", "check_ms", "guess_ms", "round_over_normal",
         "predicted_speedup_p85", "predicted_speedup_p90", "published_speedup", "error_at_p875_percent"],
        {"normal_step_ms": ".2f", "check_ms": ".2f", "guess_ms": ".2f", "round_over_normal": ".3f",
         "predicted_speedup_p85": ".3f", "predicted_speedup_p90": ".3f", "published_speedup": ".1f",
         "error_at_p875_percent": "+.1f"},
    )
    errors = [abs(row["error_at_p875_percent"]) for row in rows]
    lowest = min(row["predicted_speedup_p85"] for row in rows)
    highest = max(row["predicted_speedup_p90"] for row in rows)
    overlapping = sum(1 for row in rows if row["overlaps_published_rounding"])
    overhead = [(row["round_over_normal"] - 1.0) * 100.0 for row in rows]

    model = common.load_model(DEEPSEEK)["model_param"]
    table_params = model["vocab_size"] * model["hidden_dim"] / 1e9     # one embedding table or output head
    modelled = rows[0]["mtp_module_params_billion"]
    with_tables = modelled + 2 * table_params

    def percent(value):
        return (value - PUBLISHED_MTP_PARAMS_BILLION) / PUBLISHED_MTP_PARAMS_BILLION * 100.0

    return "\n".join([
        "# Project 4: validation against published data",
        "",
        "Generated by `python project4/validation.py`; do not edit by hand.",
        "",
        "## 1. Speed: DeepSeek-V3, one MTP module, 85-90% acceptance, 1.8x tokens per second",
        "",
        "Source: DeepSeek-V3 Technical Report (arXiv:2412.19437), Section 5.4.3 for the acceptance rate and",
        "the 1.8x, Section 4.2 for D = 1. Model: `configs/model-config/DeepSeekV3_inf.yaml` with",
        f"prompt {PROMPT}, output {OUTPUT}, `project_param.mtp.guesses: 1`. One GPU (a what-if: the model",
        "does not fit in 80 GB; only its time is priced).",
        "",
        table,
        "",
        "`round_over_normal` is the cost of a round (one 2-position check plus one guess) relative to a",
        "normal decode step. The predicted speedup is (1 + p) / round_over_normal.",
        "`error_at_p875_percent` compares the prediction at the middle of the published acceptance range",
        "with the published 1.8x.",
        "",
        f"- Predicted speedup for acceptance 0.85 to 0.90: {lowest:.2f}x to {highest:.2f}x. Published: 1.8x.",
        f"- Mean absolute error at p = 0.875: {sum(errors) / len(errors):.1f}% (worst case {max(errors):.1f}%).",
        f"- The published figure is quoted to one decimal ({PUBLISHED_SPEEDUP_ROUNDING[0]} to {PUBLISHED_SPEEDUP_ROUNDING[1]}); "
        f"the predicted range overlaps it in {overlapping} of {len(rows)} cases.",
        f"- A round costs {min(overhead):.1f}% to {max(overhead):.1f}% more than a normal decode step. Batch size and GPU",
        "  type barely change this, because the one guess is one layer out of 61 and the check has only 2 positions.",
        "",
        "The report does not state the hardware, batch size or serving stack of its measurement, so this",
        "is a check of the cost structure of a round, not a reproduction of the experiment.",
        "",
        "## 2. Size: the MTP module's weights",
        "",
        "Source: DeepSeek-V3 model card on Hugging Face, section \"Model Downloads\": 685B parameters in",
        "total, 671B for the main model and 14B for the MTP module.",
        "",
        "| quantity | billion parameters | vs published 14B |",
        "|---|---|---|",
        f"| modelled MTP module: one transformer block + 2H -> H projection | {modelled:.2f} | {percent(modelled):+.0f}% |",
        f"| the same plus one embedding table and one output head | {with_tables:.2f} | {percent(with_tables):+.0f}% |",
        "",
        "Our memory model counts only the block and the projection, because the embedding and the output",
        "head are shared with the main model at run time (Section 2.2 of the report). The second row shows",
        f"what the total would be if the released MTP weights also stored their own copies of the two "
        f"{table_params:.2f}B tables.",
        "We have not confirmed that this is what the remaining difference is.",
        "",
    ])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jobs", type=int, default=None)
    args = parser.parse_args(argv)

    results = common.run_cases(build_cases(), "validation", jobs=args.jobs)
    rows = tabulate(results)
    csv_path = os.path.join(common.RESULTS_DIR, "validation.csv")
    md_path = os.path.join(common.RESULTS_DIR, "validation.md")
    common.write_csv(csv_path, rows)
    text = render_markdown(rows)
    with open(md_path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    print(f"wrote {os.path.relpath(csv_path, common.REPO_ROOT)} and {os.path.relpath(md_path, common.REPO_ROOT)}")
    print()
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
