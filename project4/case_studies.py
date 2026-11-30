#!/usr/bin/env python
"""Project 4 case studies: where MTP speculative decoding helps, where it stops helping, and why.

Six studies, all on the course's MiMo-7B model:

  batch      How large can the batch get before the D + 1-position check stops being nearly free?
             Prompts of 512, 2048 and 8192 tokens.
  anatomy    Why: what a normal decode step and a 4-position check are made of.
  depth      How many tokens should MTP guess (D), for which acceptance and batch?
  hardware   What do faster memory, faster compute, or an H100 do to the benefit?
  max_batch  How much batch capacity does the MTP memory cost?
  modelling  How much do our modelling choices move the reported numbers?

    python project4/case_studies.py                  # all studies
    python project4/case_studies.py batch depth      # only some

Each study writes project4/results/<study>.csv (depth also writes mimo_published_acceptance.csv,
modelling also writes slowest_sequence.csv); figures go to project4/results/figures/ and the
written summary to project4/results/case_studies.md.

Acceptance sweeps need no extra simulations: a round costs the same whatever p is, so every
p is evaluated from one run per (hardware, workload, D). See common.at_acceptance.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import common  # noqa: E402

OUTPUT = 128
ACCEPTANCES = (0.6, 0.7, 0.8, 0.9)
FIGURES = os.path.join(common.RESULTS_DIR, "figures")
SUMMARY_JSON = os.path.join(common.WORK_DIR, "case_study_rows.json")


def _mtp_rows(result, extra=None):
    """One table row for an MTP run, with every acceptance of ACCEPTANCES evaluated."""
    summary = result["mtp"]
    first = summary["samples"][0]
    guess = first["guess_s"]
    row = dict(result["labels"])
    row.update({
        "guesses": summary["guesses"],
        "rows_checked": result["batch_size"] * summary["query_tokens"],
        "normal_ms_per_token": summary["normal_time_per_token_s"] * 1e3,
        "normal_tokens_per_s": result["batch_size"] / summary["normal_time_per_token_s"],   # whole batch
        "normal_step_ms": first["normal_step_s"] * 1e3,
        "check_ms": first["check_s"] * 1e3,
        "guess_ms": guess * 1e3,
        "check_over_normal": first["check_s"] / first["normal_step_s"],
        "guesses_over_normal": summary["guesses"] * guess / first["normal_step_s"],
        "round_over_normal": common.round_cost_ratio(result),
        "guess_projection_share": first["guess_projection_s"] / guess,
        "guess_layer_share": first["guess_layer_s"] / guess,
        "guess_head_share": first["guess_head_s"] / guess,
        "break_even_p": common.break_even_acceptance(result),
        "peak_gib": result["memory"]["max_peak_gib"],
        "fits_80gib": not result["memory"]["exceeds_capacity"],
        "prefill_s": result["prefill_time_s"],
        "ttft_s": result["time_to_first_token_s"],
    })
    for prob in ACCEPTANCES:
        view = common.at_acceptance(result, prob)
        row[f"speedup_p{prob}"] = view["speedup"]
        row[f"mtp_ms_per_token_p{prob}"] = view["time_per_token_s"] * 1e3
        row[f"mtp_tokens_per_s_p{prob}"] = result["batch_size"] / view["time_per_token_s"]
    if extra:
        row.update(extra)
    return row


# ---------------------------------------------------------------------------
# Study: batch
# ---------------------------------------------------------------------------

BATCH_GRID = {
    512: (1, 8, 32, 64, 96, 128, 192, 256),
    2048: (1, 4, 8, 16, 32, 48, 64),
    8192: (1, 4, 8, 16, 18, 19),        # 80 GiB holds 18 sequences of this length with three MTP modules, not 19
}


def study_batch(jobs):
    cases = [
        common.Case(
            name=f"s{prompt}_b{batch}",
            model=common.make_model(batch=batch, prompt=prompt, output=OUTPUT,
                                    mtp={"guesses": 3, "accept_prob": 0.8}),
            labels={"prompt": prompt, "batch": batch},
        )
        for prompt, batches in BATCH_GRID.items() for batch in batches
    ]
    rows = [_mtp_rows(result) for result in common.run_cases(cases, "batch", jobs=jobs)]
    common.write_csv(os.path.join(common.RESULTS_DIR, "batch.csv"), rows)
    return rows


def figure_batch(rows):
    import plots

    figure, axes = plots.new_figure(len(BATCH_GRID), width=4.4 * len(BATCH_GRID), height=4.4)
    for ax, prompt in zip(axes, BATCH_GRID):
        simulated = [row for row in rows if row["prompt"] == prompt]
        subset = [row for row in simulated if row["fits_80gib"]]       # only batches that fit in memory
        batches = [row["batch"] for row in subset]
        series = {f"p = {prob}": [row[f"speedup_p{prob}"] for row in subset] for prob in ACCEPTANCES}
        xlabel = ("Batch size (sequences decoded together)" if len(subset) == len(simulated)
                  else f"Batch size ({batches[-1]} is the largest that fits in 80 GiB)")
        plots.style_axes(ax, title=f"Prompt {prompt} tokens", xlabel=xlabel,
                         ylabel="Speedup over normal decode" if ax is axes[0] else "")
        powers_of_two = [batch for batch in batches if batch & (batch - 1) == 0]
        plots.category_axis(ax, batches, log2=True, labelled=powers_of_two)
        ax.set_ylim(0.5, 3.25)
        plots.lines(ax, batches, series, plots.ORDINAL[4], direct_labels=ax is axes[-1])
        plots.reference_line(ax, 1.0, "normal decode")
    plots.legend(figure, title="Acceptance per guess (D = 3 guesses per round)", loc="upper center",
                 bbox_to_anchor=(0.5, 1.0))
    plots.save(figure, os.path.join(FIGURES, "batch_speedup.png"), right_margin=0.94)

    # What a round costs, in units of one normal decode step, against the tokens it yields.
    import mtp

    subset = [row for row in rows if row["prompt"] == 512]
    figure, (ax,) = plots.new_figure(1, width=8.0, height=4.4)
    positions = list(range(len(subset)))
    check = [row["check_over_normal"] for row in subset]
    guesses = [row["guesses_over_normal"] for row in subset]
    plots.style_axes(ax, title="Cost of one round vs. the tokens it yields",
                     xlabel="Batch size (prompt 512, D = 3)", ylabel="Normal decode steps")
    ax.bar(positions, check, width=0.62, color=plots.CATEGORICAL[0], edgecolor=plots.SURFACE, linewidth=1.5,
           label="check of 4 positions", zorder=3)
    ax.bar(positions, guesses, width=0.62, bottom=check, color=plots.CATEGORICAL[1], edgecolor=plots.SURFACE,
           linewidth=1.5, label="3 guesses", zorder=3)
    ax.set_xticks(positions)
    ax.set_xticklabels([str(row["batch"]) for row in subset])
    ax.set_ylim(0, 4.3)
    for prob in (0.6, 0.8, 1.0):
        tokens = mtp.expected_tokens_per_round([prob] * 3)
        plots.reference_line(ax, tokens, f"a round yields {tokens:.2f} tokens at p = {prob:g}")
    plots.legend(ax, loc="lower right", bbox_to_anchor=(1.0, 1.0), columns=2)
    plots.save(figure, os.path.join(FIGURES, "batch_round_cost.png"), right_margin=0.98)


# ---------------------------------------------------------------------------
# Study: anatomy (why the check is nearly free at small batch and not at large batch)
# ---------------------------------------------------------------------------

ANATOMY_BATCHES = (1, 32, 64)
ANATOMY_PARTS = (
    ("weights_ms", "weight matrix multiplies (projections, FFN)", ("qkv_proj", "output_proj", "ffn1", "ffn2")),
    ("attention_ms", "attention over the KV cache", ("attention",)),
    ("other_ms", "norms, activation, output head", ("layernorm1", "layernorm2", "gelu")),
)


def study_anatomy(jobs):
    cases = [
        common.Case(
            name=f"b{batch}",
            model=common.make_model(batch=batch, prompt=2048, output=OUTPUT,
                                    mtp={"guesses": 3, "accept_prob": 0.8}),
            labels={"batch": batch},
            extra_args=("--anatomy", "1,4"),
        )
        for batch in ANATOMY_BATCHES
    ]
    rows = []
    for result in common.run_cases(cases, "anatomy", jobs=jobs):
        layers = result["num_layers"]
        for tokens, call in sorted(result["calls"].items(), key=lambda item: int(item[0])):
            operations = call["operations_s"]
            row = {"batch": result["labels"]["batch"], "tokens_per_call": int(tokens)}
            for key, _label, names in ANATOMY_PARTS:
                row[key] = layers * sum(operations[name] for name in names) * 1e3
            row["other_ms"] += call["head_s"] * 1e3      # the output head runs once per call, not per layer
            row["step_ms"] = call["step_s"] * 1e3
            rows.append(row)
    common.write_csv(os.path.join(common.RESULTS_DIR, "anatomy.csv"), rows)
    return rows


def figure_anatomy(rows):
    import plots

    figure, axes = plots.new_figure(len(ANATOMY_BATCHES), width=9.6, height=4.4)
    for ax, batch in zip(axes, ANATOMY_BATCHES):
        subset = sorted((row for row in rows if row["batch"] == batch), key=lambda row: row["tokens_per_call"])
        plots.style_axes(ax, title=f"Batch {batch}", ylabel="Time of one model call (ms)" if ax is axes[0] else "")
        bottoms = [0.0 for _ in subset]
        for (key, label, _names), color in zip(ANATOMY_PARTS, plots.CATEGORICAL):
            values = [row[key] for row in subset]
            ax.bar(range(len(subset)), values, bottom=bottoms, width=0.58, color=color, edgecolor=plots.SURFACE,
                   linewidth=1.5, label=label, zorder=3)
            bottoms = [bottom + value for bottom, value in zip(bottoms, values)]
        for x, total in enumerate(bottoms):
            ax.annotate(f"{total:.1f} ms", xy=(x, total), xytext=(0, 3), textcoords="offset points", ha="center",
                        va="bottom", fontsize=8.5, color=plots.INK_SECONDARY)
        ax.set_xticks(range(len(subset)))
        ax.set_xticklabels(["normal step\n(1 token)" if row["tokens_per_call"] == 1
                            else f"check\n({row['tokens_per_call']} tokens)" for row in subset])
        ax.set_xlim(-0.6, len(subset) - 0.4)
        ax.set_ylim(0, 42)
    plots.legend(figure, loc="upper center", bbox_to_anchor=(0.5, 1.0))
    plots.save(figure, os.path.join(FIGURES, "anatomy_step_vs_check.png"), right_margin=0.99)


# ---------------------------------------------------------------------------
# Study: depth
# ---------------------------------------------------------------------------

DEPTHS = (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16)   # far enough for every curve to pass its maximum
DEPTH_BATCHES = (1, 32, 64)
DEPTH_PROMPT = 2048


def study_depth(jobs):
    cases = [
        common.Case(
            name=f"b{batch}_d{depth}",
            model=common.make_model(batch=batch, prompt=DEPTH_PROMPT, output=OUTPUT,
                                    mtp={"guesses": depth, "accept_prob": 0.8}),
            labels={"prompt": DEPTH_PROMPT, "batch": batch},
        )
        for batch in DEPTH_BATCHES for depth in DEPTHS
    ]
    results = common.run_cases(cases, "depth", jobs=jobs)
    rows = [_mtp_rows(result) for result in results]
    common.write_csv(os.path.join(common.RESULTS_DIR, "depth.csv"), rows)

    # Published operating points for MiMo-7B (no published speedup to compare with: predictions only).
    published = []
    by_key = {(row["batch"], row["guesses"]): result for row, result in zip(rows, results)}
    for batch in DEPTH_BATCHES:
        one = common.at_acceptance(by_key[(batch, 1)], 0.9)
        published.append({"batch": batch, "setting": "1 MTP layer, acceptance 0.90 (model card)",
                          "tokens_per_round": one["tokens_per_round"], "speedup": one["speedup"]})
        for second in (0.75, 0.825, 0.9):
            three = common.at_acceptance(by_key[(batch, 3)], [0.9, second, 0.75])
            published.append({"batch": batch,
                              "setting": f"3 MTP layers, acceptance 0.90 / {second:g} / 0.75 (paper; 2nd assumed)",
                              "tokens_per_round": three["tokens_per_round"], "speedup": three["speedup"]})
    common.write_csv(os.path.join(common.RESULTS_DIR, "mimo_published_acceptance.csv"), published)
    return rows, published


def best_depths(rows):
    """Best D per batch and acceptance, among the depths that fit in memory."""
    best = []
    for batch in DEPTH_BATCHES:
        subset = [row for row in rows if row["batch"] == batch and row["fits_80gib"]]
        entry = {"batch": batch}
        for prob in ACCEPTANCES:
            top = max(subset, key=lambda row: row[f"speedup_p{prob}"])
            entry[f"best_D_p{prob}"] = top["guesses"]
            entry[f"best_speedup_p{prob}"] = top[f"speedup_p{prob}"]
        best.append(entry)
    return best


def figure_depth(rows):
    import plots

    figure, axes = plots.new_figure(len(DEPTH_BATCHES), width=10.4, height=4.4)
    for ax, batch in zip(axes, DEPTH_BATCHES):
        subset = [row for row in rows if row["batch"] == batch and row["fits_80gib"]]   # only depths that fit
        depths = [row["guesses"] for row in subset]
        series = {f"p = {prob}": [row[f"speedup_p{prob}"] for row in subset] for prob in ACCEPTANCES}
        best = {name: max(range(len(values)), key=values.__getitem__) for name, values in series.items()}
        plots.style_axes(ax, title=f"Batch {batch}", xlabel="Guesses per round (D)",
                         ylabel="Speedup over normal decode" if ax is axes[0] else "")
        plots.category_axis(ax, depths)
        ax.set_ylim(0.5, 4.0)
        plots.lines(ax, depths, series, plots.ORDINAL[4], highlight=best, direct_labels=ax is axes[-1])
        plots.reference_line(ax, 1.0, "normal decode")
    plots.legend(figure, title="Acceptance per guess (ring = best D)", loc="upper center",
                 bbox_to_anchor=(0.5, 1.0))
    plots.save(figure, os.path.join(FIGURES, "depth_speedup.png"), right_margin=0.94)


# ---------------------------------------------------------------------------
# The same rows drawn for the presentation. Each figure is saved at the size it has on the slide,
# so SLIDE_TYPE is the size of its text there.
# ---------------------------------------------------------------------------

SLIDE_TYPE = 12.0          # pt
SLIDE_BATCH_PROB = 0.8


def figure_batch_slide(rows):
    """Speedup against batch size at p = 0.8, one line per prompt length (5.9 x 3.85 in)."""
    import plots

    with plots.slide_style(SLIDE_TYPE):
        figure, (ax,) = plots.new_figure(1, width=5.9, height=3.85)
        plots.style_axes(ax, xlabel="Batch size (log scale)", ylabel="Speedup over normal decode")
        fitting = [row for row in rows if row["fits_80gib"]]        # only batches that fit in memory
        colors = [plots.CATEGORICAL[1], plots.CATEGORICAL[0], plots.CATEGORICAL[2]]
        for prompt, color in zip(BATCH_GRID, colors):
            subset = [row for row in fitting if row["prompt"] == prompt]
            batches = [row["batch"] for row in subset]
            values = [row[f"speedup_p{SLIDE_BATCH_PROB}"] for row in subset]
            ax.plot(batches, values, color=color, linewidth=2.2, marker="o", markersize=6.5,
                    markeredgecolor="white", markeredgewidth=1.2, label=f"Prompt {prompt}", zorder=3)
            lowest = min(range(len(values)), key=values.__getitem__)
            last = len(values) - 1                                     # the last batch that fits
            marked = {last: (7, 7, "left", "bottom", f"{prompt}: ")}
            if lowest != last:
                marked[lowest] = (0, -9, "center", "top", "")          # and the lowest point, if another
            for index, (dx, dy, ha, va, prefix) in marked.items():
                ax.annotate(f"{prefix}{values[index]:.2f}×", xy=(batches[index], values[index]),
                            xytext=(dx, dy), textcoords="offset points", fontsize=SLIDE_TYPE - 1,
                            color=plots.INK_SECONDARY, ha=ha, va=va, annotation_clip=False)
        every_batch = sorted({row["batch"] for row in fitting})
        plots.category_axis(ax, every_batch, log2=True, labelled=[1, 4, 16, 64, 256])
        ax.set_xlim(0.8, 600)
        ax.set_ylim(1.0, 2.6)
        plots.legend(ax, size=SLIDE_TYPE - 1, loc="lower left", bbox_to_anchor=(0.0, 0.02), columns=1,
                     frameon=True, facecolor="white", edgecolor="none", framealpha=1.0)
        plots.save(figure, os.path.join(FIGURES, "slide_batch_p08.png"), right_margin=1.0, top=1.0)


def figure_depth_slide(rows):
    """figure_depth at 12.0 x 3.85 in with larger type.

    The reference line is named in the first panel only, where no curve comes near the label, and
    the x margins are narrow so that the line ends short of the labels at the line ends.
    """
    import plots

    with plots.slide_style(SLIDE_TYPE):
        figure, axes = plots.new_figure(len(DEPTH_BATCHES), width=12.0, height=3.85)
        for ax, batch in zip(axes, DEPTH_BATCHES):
            subset = [row for row in rows if row["batch"] == batch and row["fits_80gib"]]
            depths = [row["guesses"] for row in subset]
            series = {f"p = {prob}": [row[f"speedup_p{prob}"] for row in subset] for prob in ACCEPTANCES}
            best = {name: max(range(len(values)), key=values.__getitem__) for name, values in series.items()}
            plots.style_axes(ax, title=f"Batch {batch}", xlabel="Guesses per round (D)",
                             ylabel="Speedup over normal decode" if ax is axes[0] else "",
                             title_size=SLIDE_TYPE + 1)
            plots.category_axis(ax, depths)
            ax.margins(x=0.03)
            ax.set_ylim(0.5, 4.0)
            plots.lines(ax, depths, series, plots.ORDINAL[4], highlight=best, direct_labels=ax is axes[-1],
                        label_size=SLIDE_TYPE - 1)
            plots.reference_line(ax, 1.0, "normal decode" if ax is axes[0] else "", size=SLIDE_TYPE - 1,
                                 label_color=plots.INK_SECONDARY)
        plots.legend(figure, size=SLIDE_TYPE - 1, extra=[plots.ring_handle("best D")],
                     loc="upper center", bbox_to_anchor=(0.5, 1.0))
        plots.save(figure, os.path.join(FIGURES, "slide_depth.png"), right_margin=0.95, top=0.9)


# ---------------------------------------------------------------------------
# Study: hardware
# ---------------------------------------------------------------------------

HARDWARE_BATCHES = (8, 32, 64)


def _hardware_variants():
    return [
        ("A100", common.A100),
        ("A100, 2x memory bandwidth", common.hardware_variant("a100_mem2x", "hardware", memory_bandwidth_scale=2.0)),
        ("A100, 4x memory bandwidth", common.hardware_variant("a100_mem4x", "hardware", memory_bandwidth_scale=4.0)),
        ("A100, 2x compute", common.hardware_variant("a100_compute2x", "hardware", compute_scale=2.0)),
        ("H100", common.H100),
    ]


def study_hardware(jobs):
    variants = _hardware_variants()
    cases = [
        common.Case(
            name=f"hw{index}_b{batch}",
            model=common.make_model(batch=batch, prompt=2048, output=OUTPUT,
                                    mtp={"guesses": 3, "accept_prob": 0.8}),
            hardware=path,
            labels={"hardware": label, "batch": batch},
        )
        for index, (label, path) in enumerate(variants) for batch in HARDWARE_BATCHES
    ]
    rows = [_mtp_rows(result) for result in common.run_cases(cases, "hardware", jobs=jobs)]
    common.write_csv(os.path.join(common.RESULTS_DIR, "hardware.csv"), rows)
    return rows


def figure_hardware(rows):
    import plots

    labels = []
    for row in rows:
        if row["hardware"] not in labels:
            labels.append(row["hardware"])
    figure, (ax,) = plots.new_figure(1, width=9.0, height=4.4)
    plots.style_axes(ax, title="MTP speedup by hardware", xlabel="MiMo-7B, prompt 2048, D = 3, p = 0.8",
                     ylabel="Speedup over normal decode (dashed: no gain)")
    width = 0.26
    colors = plots.ORDINAL[3]
    for offset, (batch, color) in enumerate(zip(HARDWARE_BATCHES, colors)):
        values = [next(row["speedup_p0.8"] for row in rows if row["hardware"] == label and row["batch"] == batch)
                  for label in labels]
        positions = [index + (offset - 1) * width for index in range(len(labels))]
        ax.bar(positions, values, width=width, color=color, edgecolor=plots.SURFACE, linewidth=1.5,
               label=f"batch {batch}", zorder=3)
        if batch == HARDWARE_BATCHES[-1]:  # label only the series the story is about
            for x, value in zip(positions, values):
                ax.annotate(f"{value:.2f}x", xy=(x, value), xytext=(0, 3), textcoords="offset points",
                            ha="center", va="bottom", fontsize=8.5, color=plots.INK_SECONDARY)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels([label.replace(", ", "\n").replace("memory bandwidth", "memory\nbandwidth") for label in labels])
    ax.set_ylim(0, 3.0)
    plots.reference_line(ax, 1.0, on_top=True)
    plots.legend(ax, loc="lower right", bbox_to_anchor=(1.0, 1.0))
    plots.save(figure, os.path.join(FIGURES, "hardware_speedup.png"), right_margin=0.98)


# ---------------------------------------------------------------------------
# Study: max_batch
# ---------------------------------------------------------------------------

MAX_BATCH_RANGE = range(70, 79)


def study_max_batch(jobs):
    cases = []
    for batch in MAX_BATCH_RANGE:
        cases.append(common.Case(name=f"normal_b{batch}",
                                 model=common.make_model(batch=batch, prompt=2048, output=OUTPUT),
                                 labels={"batch": batch, "decode": "normal"}))
        cases.append(common.Case(name=f"mtp_b{batch}",
                                 model=common.make_model(batch=batch, prompt=2048, output=OUTPUT,
                                                         mtp={"guesses": 3, "accept_prob": 0.8}),
                                 labels={"batch": batch, "decode": "mtp"}))
    results = common.run_cases(cases, "max_batch", jobs=jobs)
    rows = [{
        "batch": result["labels"]["batch"],
        "decode": result["labels"]["decode"],
        "peak_gib": result["memory"]["max_peak_gib"],
        "prefill_peak_gib": result["memory"]["prefill_peak_gib"],
        "decode_peak_gib": result["memory"]["decode_peak_gib"],
        "fits_80gib": not result["memory"]["exceeds_capacity"],
        "tokens_per_s": result["tokens_per_s"],
    } for result in results]
    common.write_csv(os.path.join(common.RESULTS_DIR, "max_batch.csv"), rows)
    return rows


def largest_fitting(rows, decode):
    fitting = [row for row in rows if row["decode"] == decode and row["fits_80gib"]]
    return max(fitting, key=lambda row: row["batch"]) if fitting else None


# ---------------------------------------------------------------------------
# Study: modelling
# ---------------------------------------------------------------------------

MODELLING_VARIANTS = (
    ("default", {}),
    ("output head priced as in unmodified decode (head_all_rows: false)", {"head_all_rows": False}),
    ("MTP layers never read the prompt (prefill_mtp_layers: false)", {"prefill_mtp_layers": False}),
    ("two transformer layers per MTP module (layers_per_module: 2)", {"layers_per_module": 2}),
)


def study_modelling(jobs):
    cases = [
        common.Case(
            name=f"v{index}_b{batch}",
            model=common.make_model(batch=batch, prompt=2048, output=OUTPUT,
                                    mtp=dict({"guesses": 3, "accept_prob": 0.8}, **extra)),
            labels={"variant": label, "batch": batch},
        )
        for index, (label, extra) in enumerate(MODELLING_VARIANTS) for batch in (32, 64)
    ]
    rows = []
    for result in common.run_cases(cases, "modelling", jobs=jobs):
        summary = result["mtp"]
        rows.append({
            "variant": result["labels"]["variant"],
            "batch": result["labels"]["batch"],
            "speedup": summary["speedup"],
            "mtp_ms_per_token": summary["time_per_token_s"] * 1e3,
            "prefill_s": result["prefill_time_s"],
            "ttft_s": result["time_to_first_token_s"],
            "peak_gib": result["memory"]["max_peak_gib"],
            "mtp_kv_cache_gib": summary["memory"]["kv_cache"] / 2 ** 30,
            "rounds_exact_over_simple": summary["rounds_exact"] / summary["rounds"],
        })
    for row in rows:
        default = next(r for r in rows if r["variant"] == "default" and r["batch"] == row["batch"])
        row["speedup_change_percent"] = (row["speedup"] / default["speedup"] - 1.0) * 100.0
    common.write_csv(os.path.join(common.RESULTS_DIR, "modelling.csv"), rows)
    common.write_csv(os.path.join(common.RESULTS_DIR, "slowest_sequence.csv"), slowest_sequence_rows())
    return rows


def slowest_sequence_rows():
    """Rounds needed by the slowest sequence of a batch, at the points of the required evaluation.

    Arithmetic on the acceptance probabilities alone (D = 3); no simulation is involved.
    """
    rows = []
    for prob in (0.8, 0.6):
        probs = [prob] * 3
        for output in (128, 256):
            simple = output / common.mtp.expected_tokens_per_round(probs)
            for batch in (32, 64):
                slowest = common.mtp.expected_slowest_rounds(output, probs, batch)
                rows.append({
                    "p": prob,
                    "output": output,
                    "batch": batch,
                    "rounds_simple": simple,
                    "rounds_average_sequence": common.mtp.expected_rounds(output, probs),
                    "rounds_slowest_sequence": slowest,
                    "slowest_over_simple": slowest / simple,
                })
    return rows


# ---------------------------------------------------------------------------
# Written summary
# ---------------------------------------------------------------------------

def _first_below_one(rows, prompt, prob):
    for row in rows:
        if row["prompt"] == prompt and row[f"speedup_p{prob}"] < 1.0:
            return row["batch"]
    return None


def render_summary(data) -> str:
    out = [
        "# Project 4: case studies",
        "",
        "Generated by `python project4/case_studies.py`; do not edit by hand. MiMo-7B on one A100 80 GB",
        f"unless stated, output {OUTPUT} tokens. Speedup is normal decode time divided by MTP decode time.",
        "",
    ]

    if "batch" in data:
        rows = data["batch"]
        out += [
            "## 1. Batch size: when do the extra checked tokens stop being nearly free?",
            "",
            "![speedup vs batch](figures/batch_speedup.png)",
            "",
            "A round is one check of D + 1 = 4 positions plus 3 guesses. `check_over_normal` is the cost of that",
            "check relative to a normal one-token decode step; `round_over_normal` adds the guesses. MTP is",
            "faster than normal decode exactly when a round yields more tokens than `round_over_normal`. The two",
            "`tokens_per_s` columns are for the whole batch: normal decode, and MTP at p = 0.8.",
            "",
            common.markdown_table(
                rows,
                ["prompt", "batch", "rows_checked", "check_over_normal", "round_over_normal", "speedup_p0.6",
                 "speedup_p0.8", "speedup_p0.9", "break_even_p", "normal_tokens_per_s", "mtp_tokens_per_s_p0.8",
                 "fits_80gib"],
                {"check_over_normal": ".3f", "round_over_normal": ".3f", "speedup_p0.6": ".2f",
                 "speedup_p0.8": ".2f", "speedup_p0.9": ".2f", "break_even_p": ".2f",
                 "normal_tokens_per_s": ".0f", "mtp_tokens_per_s_p0.8": ".0f"},
            ),
            "",
            "![cost of a round](figures/batch_round_cost.png)",
            "",
        ]
        short = [row for row in rows if row["prompt"] == 512]
        small, large = short[0], short[-1]
        slowest = min(short, key=lambda row: row["speedup_p0.8"])
        out += [
            f"- At batch 1 the 4-position check costs {small['check_over_normal']:.3f}x a normal step: the step is spent",
            "  reading weights, and three more rows of arithmetic are free.",
            f"- The speedup is lowest at batch {slowest['batch']} ({slowest['rows_checked']} rows), where the check costs "
            f"{slowest['check_over_normal']:.2f}x a normal step",
            f"  and a whole round {slowest['round_over_normal']:.2f}x: at p = 0.8 it falls from {small['speedup_p0.8']:.2f}x to "
            f"{slowest['speedup_p0.8']:.2f}x"
            + (f" ({large['speedup_p0.8']:.2f}x at batch {large['batch']}, the largest simulated)." if large is not slowest else "."),
        ]
        for prob in (0.6, 0.8):
            crossing = _first_below_one(rows, 512, prob)
            if crossing:
                out.append(f"- With p = {prob}, MTP becomes slower than normal decode from batch {crossing} (prompt 512).")
            else:
                out.append(f"- With p = {prob}, MTP stays faster than normal decode up to batch {large['batch']} (prompt 512).")
        out += [
            f"- The acceptance needed to break even rises from {small['break_even_p']:.2f} at batch 1 to "
            f"{slowest['break_even_p']:.2f} at batch {slowest['batch']}." if slowest["break_even_p"] is not None else
            f"- At batch {slowest['batch']} no acceptance below 1 breaks even.",
        ]
        middle = [row for row in rows if row["prompt"] == 2048 and row["fits_80gib"]]
        if middle:
            out += [
                f"- Throughput still grows with the batch. At prompt 2048 and batch {middle[0]['batch']}: "
                f"{middle[0]['normal_tokens_per_s']:.0f} tokens/s with normal decode and",
                f"  {middle[0]['mtp_tokens_per_s_p0.8']:.0f} with MTP at p = 0.8; at batch {middle[-1]['batch']}: "
                f"{middle[-1]['normal_tokens_per_s']:.0f} and {middle[-1]['mtp_tokens_per_s_p0.8']:.0f}.",
            ]
        out.append("")
        long_rows = [row for row in rows if row["prompt"] == 8192]
        fitting = [row for row in long_rows if row["fits_80gib"]]
        if fitting:
            too_big = [row for row in long_rows if not row["fits_80gib"]]
            largest = fitting[-1]
            out += [
                "With a prompt of 8192 tokens, memory sets the limit before compute does:",
                "",
                f"- Batch {largest['batch']} is the largest that fits in 80 GiB with three MTP modules"
                + (f" (batch {too_big[0]['batch']} needs {too_big[0]['peak_gib']:.1f} GiB)." if too_big else "."),
                f"- A check then has at most {largest['rows_checked']} rows, too few to make the weight multiplies compute-bound, so the",
                f"  speedup at p = 0.8 only moves from {fitting[0]['speedup_p0.8']:.2f}x at batch 1 to "
                f"{largest['speedup_p0.8']:.2f}x at batch {largest['batch']}.",
            ]
            pair = [next((row for row in rows if row["prompt"] == prompt and row["batch"] == 16), None)
                    for prompt in (2048, 8192)]
            if all(pair):
                out += [
                    f"- At the same batch a longer context makes the check slightly dearer: at batch 16 it costs "
                    f"{pair[1]['check_over_normal']:.3f}x a",
                    f"  normal step, against {pair[0]['check_over_normal']:.3f}x at prompt 2048. Attention is a larger part of a step when the",
                    "  context is longer, and it is the part that four queries make dearer while the weight multiplies",
                    "  still cost the same (section 2).",
                ]
            out.append("")
        out += [
            "Guess cost at prompt 2048 (one guess = projection + one transformer layer + shared output head):",
            "",
            common.markdown_table(
                [row for row in rows if row["prompt"] == 2048],
                ["batch", "guess_ms", "guess_projection_share", "guess_layer_share", "guess_head_share"],
                {"guess_ms": ".3f", "guess_projection_share": ".1%", "guess_layer_share": ".1%",
                 "guess_head_share": ".1%"},
            ),
            "",
        ]

    if "anatomy" in data:
        rows = data["anatomy"]
        out += [
            "## 2. Why: what one model call is made of",
            "",
            "![normal step vs check](figures/anatomy_step_vs_check.png)",
            "",
            "One normal decode step (1 token per sequence) against one MTP check (4 tokens per sequence),",
            "prompt 2048, split into the three kinds of work in a call. Times are for all 36 layers plus the output head.",
            "",
            common.markdown_table(
                rows, ["batch", "tokens_per_call", "weights_ms", "attention_ms", "other_ms", "step_ms"],
                {"weights_ms": ".2f", "attention_ms": ".2f", "other_ms": ".2f", "step_ms": ".2f"},
            ),
            "",
        ]
        attention_growth = []
        for batch in ANATOMY_BATCHES:
            one = next(row for row in rows if row["batch"] == batch and row["tokens_per_call"] == 1)
            four = next(row for row in rows if row["batch"] == batch and row["tokens_per_call"] == 4)
            attention_growth.append((four["attention_ms"] / one["attention_ms"] - 1.0) * 100.0)
            out.append(
                f"- Batch {batch}: weight matrix multiplies {one['weights_ms']:.1f} -> {four['weights_ms']:.1f} ms "
                f"({four['weights_ms'] / one['weights_ms']:.2f}x), attention over the KV cache "
                f"{one['attention_ms']:.1f} -> {four['attention_ms']:.1f} ms ({four['attention_ms'] / one['attention_ms']:.2f}x)."
            )
        out += [
            "",
            "Two things are shared by the four positions of a check: the weights (read from memory once per",
            "call) and each sequence's KV cache (read once per call). While a weight matrix multiply has few",
            "rows (batch x tokens per call), reading the weights dominates and more rows are free. With more",
            "rows the arithmetic dominates and the time grows with the row count. The attention part grows with",
            "the batch, because every sequence has its own KV cache, but four queries instead of one add only",
            f"{min(attention_growth):.0f}% to {max(attention_growth):.0f}% to it. That is why a 4-position check never costs 4x.",
            "",
        ]

    if "depth" in data:
        rows, published = data["depth"]
        best = best_depths(rows)
        notes = []
        left_out = sorted({(row["batch"], row["guesses"]) for row in rows if not row["fits_80gib"]})
        if left_out:
            notes.append("Not counted, because the MTP modules no longer fit in 80 GiB: "
                         + ", ".join(f"batch {batch} with D = {depth}" for batch, depth in left_out) + ".")
        at_edge = [
            (entry["batch"], prob) for entry in best for prob in ACCEPTANCES
            if entry[f"best_D_p{prob}"] == max(row["guesses"] for row in rows
                                               if row["batch"] == entry["batch"] and row["fits_80gib"])
        ]
        if at_edge:
            notes.append("Still rising at the largest D that was simulated and fits: "
                         + ", ".join(f"batch {batch} at p = {prob}" for batch, prob in at_edge) + ".")
        bumpy = []
        for batch in DEPTH_BATCHES:
            values = [row["speedup_p0.8"] for row in rows if row["batch"] == batch and row["fits_80gib"]]
            peaks = sum(1 for i in range(1, len(values) - 1) if values[i - 1] < values[i] > values[i + 1])
            if peaks > 1:
                bumpy.append(str(batch))
        if bumpy:
            notes.append(f"The curves are not smooth at batch {' and '.join(bumpy)}: the cost of a check does not rise "
                         "evenly with its number of rows, batch x (D + 1) (`check_over_normal` in `depth.csv`).")
        out += [
            "## 3. Depth: how many tokens should MTP guess?",
            "",
            "![speedup vs D](figures/depth_speedup.png)",
            "",
            f"D was simulated at {', '.join(str(depth) for depth in sorted({row['guesses'] for row in rows}))}. "
            "Best D for each batch and acceptance (prompt 2048):",
            "",
            common.markdown_table(
                best,
                ["batch"] + [f"best_D_p{prob}" for prob in ACCEPTANCES] + [f"best_speedup_p{prob}" for prob in ACCEPTANCES],
                {f"best_speedup_p{prob}": ".2f" for prob in ACCEPTANCES},
            ),
            "",
            "The marginal guess adds p^D tokens but always costs one more guess and one more checked position,",
            "so the best D grows with the acceptance and shrinks with the batch.",
            *notes,
            "",
            "### What the published MiMo-7B acceptance rates would give",
            "",
            "The MiMo-7B model card reports about 90% acceptance with one MTP layer; the paper",
            "(arXiv:2505.07608, Section 2.2) reports about 90% for the first and above 75% for the third of three",
            "layers. Neither gives a speedup, so these are predictions, not a validation. The second layer's",
            "acceptance is not published; three assumed values bracket it.",
            "",
            common.markdown_table(published, ["batch", "setting", "tokens_per_round", "speedup"],
                                  {"tokens_per_round": ".3f", "speedup": ".2f"}),
            "",
        ]

    if "hardware" in data:
        rows = data["hardware"]
        out += [
            "## 4. Hardware: what moves the benefit?",
            "",
            "![speedup by hardware](figures/hardware_speedup.png)",
            "",
            "The what-if variants are generated copies of the shipped A100 file with one number scaled; the",
            "shipped hardware configs are not edited. Prompt 2048, D = 3.",
            "",
            common.markdown_table(
                rows,
                ["hardware", "batch", "normal_ms_per_token", "mtp_ms_per_token_p0.8", "check_over_normal",
                 "speedup_p0.8", "speedup_p0.6"],
                {"normal_ms_per_token": ".2f", "mtp_ms_per_token_p0.8": ".2f", "check_over_normal": ".3f",
                 "speedup_p0.8": ".2f", "speedup_p0.6": ".2f"},
            ),
            "",
        ]

        def at(label, batch, key):
            return next(row[key] for row in rows if row["hardware"] == label and row["batch"] == batch)

        out += [
            f"- Faster memory makes normal decode faster ({at('A100', 64, 'normal_ms_per_token'):.1f} -> "
            f"{at('A100, 4x memory bandwidth', 64, 'normal_ms_per_token'):.1f} ms/token at batch 64 with 4x bandwidth) "
            f"and MTP less useful ({at('A100', 64, 'speedup_p0.8'):.2f}x -> "
            f"{at('A100, 4x memory bandwidth', 64, 'speedup_p0.8'):.2f}x): the step is no longer waiting on memory,",
            "  so the extra checked positions are no longer free.",
            f"- Faster compute does the opposite ({at('A100', 64, 'speedup_p0.8'):.2f}x -> "
            f"{at('A100, 2x compute', 64, 'speedup_p0.8'):.2f}x at batch 64 with 2x compute): MTP spends spare compute.",
            f"- The H100 raises compute more than memory bandwidth, and the batch-64 speedup is "
            f"{at('H100', 64, 'speedup_p0.8'):.2f}x against {at('A100', 64, 'speedup_p0.8'):.2f}x on the A100.",
            "",
        ]

    if "max_batch" in data:
        rows = data["max_batch"]
        normal, with_mtp = largest_fitting(rows, "normal"), largest_fitting(rows, "mtp")
        out += [
            "## 5. Memory: how much batch capacity does MTP cost?",
            "",
            "Prompt 2048, one A100 80 GB. The peak is set by prefill. Largest batch that fits:",
            "",
            common.markdown_table(
                [{"decode": "normal", "largest_batch": normal["batch"] if normal else None,
                  "peak_gib": normal["peak_gib"] if normal else None},
                 {"decode": "MTP, D = 3", "largest_batch": with_mtp["batch"] if with_mtp else None,
                  "peak_gib": with_mtp["peak_gib"] if with_mtp else None}],
                ["decode", "largest_batch", "peak_gib"], {"peak_gib": ".2f"},
            ),
            "",
        ]

    if "modelling" in data:
        rows = data["modelling"]
        out += [
            "## 6. Modelling choices: how much do they move the numbers?",
            "",
            "Prompt 2048, D = 3, p = 0.8. `speedup_change_percent` is relative to the default at the same batch.",
            "",
            common.markdown_table(
                rows,
                ["variant", "batch", "speedup", "speedup_change_percent", "prefill_s", "ttft_s", "peak_gib"],
                {"speedup": ".3f", "speedup_change_percent": "+.1f", "prefill_s": ".3f", "ttft_s": ".3f",
                 "peak_gib": ".2f"},
            ),
            "",
            f"The decode time uses output / E rounds. The exact expected number of rounds for {OUTPUT} tokens is "
            f"{(rows[0]['rounds_exact_over_simple'] - 1) * 100:.2f}% higher, because the last round overshoots.",
            "",
        ]
        spread = slowest_sequence_rows()
        extra = [(row["slowest_over_simple"] - 1.0) * 100.0 for row in spread]
        out += [
            "### The sequences of a batch do not stay in step",
            "",
            "Each sequence accepts its own number of guesses, so after the same number of rounds the sequences",
            "of a batch have emitted different numbers of tokens. The times in this report are the average rate",
            "of a sequence, which is the throughput when a finished sequence is replaced at once. A fixed batch",
            "is done only when its slowest sequence is. Expected rounds for D = 3 (`rounds_simple` is",
            "output / E, the value the decode time uses):",
            "",
            common.markdown_table(
                spread,
                ["p", "output", "batch", "rounds_simple", "rounds_average_sequence", "rounds_slowest_sequence",
                 "slowest_over_simple"],
                {"rounds_simple": ".2f", "rounds_average_sequence": ".2f", "rounds_slowest_sequence": ".2f",
                 "slowest_over_simple": ".3f"},
            ),
            "",
            f"The slowest sequence of a batch needs {min(extra):.0f}% to {max(extra):.0f}% more rounds than output / E.",
            "",
        ]
    return "\n".join(out)


STUDIES = ("batch", "anatomy", "depth", "hardware", "max_batch", "modelling")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("studies", nargs="*", help=f"studies to run, from: {', '.join(STUDIES)} (default: all)")
    parser.add_argument("--jobs", type=int, default=None, help="parallel simulations (default: half the cores)")
    parser.add_argument("--no-figures", action="store_true", help="tables only (does not need matplotlib)")
    args = parser.parse_args(argv)
    unknown = sorted(set(args.studies) - set(STUDIES))
    if unknown:
        parser.error(f"unknown study: {', '.join(unknown)} (choose from {', '.join(STUDIES)})")
    selected = args.studies or list(STUDIES)

    # Keep the rows of studies that are not being rerun, so the summary stays complete.
    data = {}
    if os.path.exists(SUMMARY_JSON):
        with open(SUMMARY_JSON, "r", encoding="utf-8") as handle:
            data = json.load(handle)

    if "batch" in selected:
        data["batch"] = study_batch(args.jobs)
    if "anatomy" in selected:
        data["anatomy"] = study_anatomy(args.jobs)
    if "depth" in selected:
        data["depth"] = list(study_depth(args.jobs))
    if "hardware" in selected:
        data["hardware"] = study_hardware(args.jobs)
    if "max_batch" in selected:
        data["max_batch"] = study_max_batch(args.jobs)
    if "modelling" in selected:
        data["modelling"] = study_modelling(args.jobs)

    os.makedirs(os.path.dirname(SUMMARY_JSON), exist_ok=True)
    with open(SUMMARY_JSON, "w", encoding="utf-8") as handle:
        json.dump(data, handle)

    if not args.no_figures:
        if "batch" in data:
            figure_batch(data["batch"])
            figure_batch_slide(data["batch"])
        if "anatomy" in data:
            figure_anatomy(data["anatomy"])
        if "depth" in data:
            figure_depth(data["depth"][0])
            figure_depth_slide(data["depth"][0])
        if "hardware" in data:
            figure_hardware(data["hardware"])

    # The written summary covers all six studies, so it is rewritten only when the rows of all of
    # them are at hand: after a full run, or after single studies once a full run has been made here.
    path = os.path.relpath(os.path.join(common.RESULTS_DIR, "case_studies.md"), common.REPO_ROOT)
    missing = [name for name in STUDIES if name not in data]
    if missing:
        print(f"{path} left as it is: it is rewritten once all studies have been run in this clone "
              f"(not run yet: {', '.join(missing)}). Run this script without arguments, or reproduce.py.")
        return 0
    with open(os.path.join(common.REPO_ROOT, path), "w", encoding="utf-8", newline="\n") as handle:
        handle.write(render_summary(data))
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
