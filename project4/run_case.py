#!/usr/bin/env python
"""Run one hardware/model config pair and write every result as JSON, at full precision.

``run_perf.py`` prints rounded numbers for people. Sweeps need the exact values, the
MTP round details and the memory peaks in one machine-readable file. The simulation
itself is identical: this calls the same entry point ``run_perf.py`` calls.

    python project4/run_case.py --hardware_config <hw.yaml> --model_config <model.yaml> --json result.json

The simulator writes an ``output/`` folder into the current directory and deletes it
at the start of every run, so each case runs inside its own temporary directory. That
keeps parallel runs from stepping on each other.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
import tempfile

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def simulate(hardware_config: str, model_config: str, *, keep_log: bool = False) -> dict:
    """Simulate one inference config and return every reported quantity."""
    import config
    from inference_timing import TimeCalculationLLMInference

    hardware_config = os.path.abspath(hardware_config)
    model_config = os.path.abspath(model_config)
    previous_dir = os.getcwd()
    log = io.StringIO()
    with tempfile.TemporaryDirectory(prefix="rapid_case_", ignore_cleanup_errors=True) as workdir:
        os.chdir(workdir)
        try:
            with contextlib.redirect_stdout(log):
                hw = config.parse_config(hardware_config, config_type="hardware")
                model = config.parse_config(model_config, config_type="LLM")
                config.validate_configs(hw, model)
                run_type = str(getattr(model.model_config, "run_type", "")).lower()
                if run_type != "inference":
                    raise ValueError(f"run_case.py handles inference configs only (run_type={run_type!r})")
                tc = TimeCalculationLLMInference(hw, model, "LLM", output_dir=os.path.join("output", "LLM"))
                timing = tc.calc_total_inference_time()
        finally:
            os.chdir(previous_dir)

    output_tokens = int(tc.model.decode_len)
    batch = int(tc.batch_size)
    decode_time = float(timing["decode_time"])
    result = {
        "hardware_config": hardware_config,
        "model_config": model_config,
        "batch_size": batch,
        "prompt_tokens": int(tc.seq_len) - output_tokens,
        "output_tokens": output_tokens,
        "prefill_time_s": float(timing["prefill_time"]),
        "decode_time_s": decode_time,
        "total_time_s": float(timing["total_inference_time"]),
        "time_to_first_token_s": float(timing["time_to_first_token"]),
        # Per sequence: the time one sequence takes to gain one output token (with MTP, on average).
        "time_per_output_token_s": decode_time / output_tokens if output_tokens else None,
        # Whole batch.
        "tokens_per_s": batch * output_tokens / decode_time if decode_time > 0 else None,
        "memory": {
            "prefill_peak_gib": float(getattr(tc, "memory_prefill_peak_gb", 0.0)),
            "decode_peak_gib": float(getattr(tc, "memory_decode_peak_gb", 0.0)),
            "max_peak_gib": float(tc.memory_peak_gb),
            "capacity_gib": tc.memory_capacity_per_device_gb,
            "headroom_gib": tc.memory_headroom_gb,
            "exceeds_capacity": bool(tc.memory_capacity_exceeded),
        },
        "mtp": timing.get("mtp"),
    }
    if keep_log:
        result["log"] = log.getvalue()
    return result


def step_anatomy(hardware_config: str, model_config: str, tokens_per_call) -> dict:
    """Price one decode call per value of ``tokens_per_call`` and return every operation's time.

    This is the per-layer operation table the simulator builds for a decode step, at the
    context length of the first output token. It shows where a step's time goes and which
    parts grow when one call handles several tokens per sequence. No full simulation is run.
    """
    import config
    from inference_timing import TimeCalculationLLMInference

    hardware_config = os.path.abspath(hardware_config)
    model_config = os.path.abspath(model_config)
    previous_dir = os.getcwd()
    calls = {}
    with tempfile.TemporaryDirectory(prefix="rapid_case_", ignore_cleanup_errors=True) as workdir:
        os.chdir(workdir)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                hw = config.parse_config(hardware_config, config_type="hardware")
                model = config.parse_config(model_config, config_type="LLM")
                config.validate_configs(hw, model)
                tc = TimeCalculationLLMInference(hw, model, "LLM", output_dir=os.path.join("output", "LLM"))
                batch = tc._effective_transformer_batch()
                cached = int(tc.seq_len) - int(tc.model.decode_len)   # the prompt is in the KV cache
                for tokens in tokens_per_call:
                    timings, breakdown = tc._build_decode_transformer_results(
                        batch_size=batch,
                        total_seq_len=cached + tokens,
                        use_moe_layer=False,
                        query_tokens=tokens,
                        head_all_rows=tokens > 1 and tc.mtp_config.head_all_rows,
                    )
                    calls[str(tokens)] = {
                        "operations_s": {name: op.forward.compute_time + op.forward.comm_time
                                         for name, op in timings.items() if name != "linear_softmax"},
                        "layer_s": breakdown["transformer_time_f"],
                        "head_s": breakdown["linear_softmax_f"],
                        "step_s": tc.num_layers * breakdown["transformer_time_f"] + breakdown["linear_softmax_f"],
                    }
        finally:
            os.chdir(previous_dir)
    return {
        "hardware_config": hardware_config,
        "model_config": model_config,
        "batch_size": batch,
        "cached_tokens": cached,
        "num_layers": int(tc.num_layers),
        "calls": calls,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hardware_config", required=True)
    parser.add_argument("--model_config", required=True)
    parser.add_argument("--json", help="write the result here (default: print it)")
    parser.add_argument("--log", action="store_true", help="include the simulator's console output in the result")
    parser.add_argument("--anatomy", metavar="Q[,Q...]",
                        help="instead of simulating, price one decode call for each of these tokens-per-sequence "
                             "counts and report every operation (for example --anatomy 1,4)")
    args = parser.parse_args(argv)

    if args.anatomy:
        result = step_anatomy(args.hardware_config, args.model_config,
                              [int(value) for value in args.anatomy.split(",")])
    else:
        result = simulate(args.hardware_config, args.model_config, keep_log=args.log)
    text = json.dumps(result, indent=2)
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as handle:
            handle.write(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
