#!/usr/bin/env python
"""Optional check for Project 4 (MTP speculative decoding): nothing changes with MTP off.

This is our own check and goes beyond what the course asks for; it is not part
of reproducing the results (that is reproduce.py). With the feature off, and
with it on in its neutral setting (no guesses, D = 0), every number RAPID-LLM
prints or writes should be exactly what it was before our changes.

This script exports the upstream commit we started from into a temporary
directory, runs the same hardware/model configs through ``run_perf.py`` in that
pristine copy and in this working tree, and compares the results byte for byte:
the console output and every file written under ``output/``.

Usage (from anywhere inside a git clone of the repository):

    python project4/regress.py                # the standard cases (about 2 minutes)
    python project4/regress.py --full         # plus DeepSeek-V3 and GLM-4.7 (about 10 more minutes)
    python project4/regress.py -k mimo        # cases whose name contains "mimo"
    python project4/regress.py --list         # show the case names
    python project4/regress.py --base <rev>   # compare against another commit

Exit status is 0 only if every case matches.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import difflib
import io
import os
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import yaml

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Upstream `course` branch at the moment the project started ("PROJECTS.md: one GPU except AFD").
DEFAULT_BASE = "ce9bfe7dacbc9cfda8a8338afc9d994b16d40c9c"

HW_DIR = os.path.join("configs", "hardware-config")
MODEL_DIR = os.path.join("configs", "model-config")

HW_1GPU = "course_project/a100_80GB_1gpu.yaml"
HW_2GPU_TP = "course_project/a100_80GB.yaml"
HW_H100 = "course_project/H100_SXM5_80GB.yaml"

# The neutral MTP setting: the block is present, but there are no guesses.
NEUTRAL_MTP = {"mtp": {"guesses": 0, "accept_prob": 0.8}}

SLOW_MODELS = ("DeepSeekV3", "GLM4.7")


@dataclass
class Case:
    name: str
    hardware: str                      # path below configs/hardware-config
    model: str                         # path below configs/model-config
    mutate: Optional[Callable[[dict], None]] = None  # edit the parsed model YAML (None = file as shipped)
    env: Dict[str, str] = field(default_factory=dict)

    @property
    def slow(self) -> bool:
        """The very large MoE models take minutes each; they only run with --full."""
        return any(name in self.model for name in SLOW_MODELS)


def _workload(batch: int, prompt: int, output: int, *, neutral: bool = True, sample_every: Optional[int] = None):
    def apply(cfg: dict) -> None:
        mp = cfg["model_param"]
        mp["global_batch_size"] = batch
        mp["seq_len"] = prompt + output
        mp["decode_len"] = output
        if sample_every is not None:
            cfg.setdefault("inference_param", {})["sample_every"] = sample_every
        if neutral:
            cfg["project_param"] = copy.deepcopy(NEUTRAL_MTP)
    return apply


def _neutral(cfg: dict) -> None:
    cfg["project_param"] = copy.deepcopy(NEUTRAL_MTP)


def build_cases() -> List[Case]:
    cases: List[Case] = []

    # 1. Feature off: every shipped model config, exactly as it is in the repository.
    shipped = [
        "course_project/Llama3.1-8B_inf.yaml",
        "course_project/mimo_7b_inf.yaml",
        "course_project/qwen3_30b_a3b_inf.yaml",
        "course_project/gemma_3_4b_inf.yaml",   # refused upstream (Project 2): the same refusal is expected
        "Llama3.1-70B_inf.yaml",
        "Llama3.1-405B_inf.yaml",
        "DeepSeekV3_inf.yaml",
        "GLM4.7_358B_inf.yaml",
        "minicpm3_4b_inf.yaml",
    ]
    for model in shipped:
        stem = os.path.splitext(os.path.basename(model))[0]
        cases.append(Case(f"off/1gpu/{stem}", HW_1GPU, model))
    for model in ("course_project/mimo_7b_inf.yaml", "course_project/qwen3_30b_a3b_inf.yaml", "DeepSeekV3_inf.yaml"):
        stem = os.path.splitext(os.path.basename(model))[0]
        cases.append(Case(f"off/2gpu-tp/{stem}", HW_2GPU_TP, model))
        cases.append(Case(f"off/h100/{stem}", HW_H100, model))
    cases.append(Case("off/1gpu/mimo_7b_inf/mem-only", HW_1GPU, "course_project/mimo_7b_inf.yaml",
                      env={"RAPID_MEM_ONLY": "1"}))

    # 2. Feature on, neutral (D = 0): must equal what the pristine code gives for the same file.
    for model in ("course_project/mimo_7b_inf.yaml", "course_project/Llama3.1-8B_inf.yaml",
                  "course_project/qwen3_30b_a3b_inf.yaml", "DeepSeekV3_inf.yaml", "minicpm3_4b_inf.yaml"):
        stem = os.path.splitext(os.path.basename(model))[0]
        cases.append(Case(f"neutral/1gpu/{stem}", HW_1GPU, model, mutate=_neutral))
    cases.append(Case("neutral/2gpu-tp/mimo_7b_inf", HW_2GPU_TP, "course_project/mimo_7b_inf.yaml", mutate=_neutral))
    cases.append(Case("neutral/1gpu/mimo_7b_inf/mem-only", HW_1GPU, "course_project/mimo_7b_inf.yaml",
                      mutate=_neutral, env={"RAPID_MEM_ONLY": "1"}))

    # 3. The Project 4 evaluation workloads (prompt 2048) with D = 0, plus a densely sampled run.
    for batch in (32, 64):
        for output in (128, 256):
            cases.append(Case(f"neutral/1gpu/mimo_7b_b{batch}_o{output}", HW_1GPU,
                              "course_project/mimo_7b_inf.yaml", mutate=_workload(batch, 2048, output)))
    cases.append(Case("neutral/1gpu/mimo_7b_b32_o128_sample16", HW_1GPU, "course_project/mimo_7b_inf.yaml",
                      mutate=_workload(32, 2048, 128, sample_every=16)))
    cases.append(Case("off/1gpu/mimo_7b_b32_o128_sample16", HW_1GPU, "course_project/mimo_7b_inf.yaml",
                      mutate=_workload(32, 2048, 128, neutral=False, sample_every=16)))
    return cases


# ---------------------------------------------------------------------------
# Running one case in one source tree
# ---------------------------------------------------------------------------

_WALL_CLOCK = re.compile(r"^RAPID-LLM wall-clock time: .*$")
_TRACE_FRAME = re.compile(r'^\s+File ".*", line \d+, in .*$')


def _normalise(text: str, tree: str, workdir: str) -> str:
    """Remove the two things that legitimately differ between runs: paths and wall-clock time."""
    for path, token in ((workdir, "<CWD>"), (tree, "<REPO>")):
        for variant in {path, path.replace("\\", "/"), path.replace("\\", "\\\\")}:
            text = text.replace(variant, token)
    lines = []
    skip_next = False
    for line in text.splitlines():
        if skip_next:               # source line quoted below a traceback frame
            skip_next = False
            continue
        if _WALL_CLOCK.match(line):
            continue
        if _TRACE_FRAME.match(line):  # frame locations move when we add lines; the error itself must not
            skip_next = True
            continue
        if line.strip() and set(line.strip()) <= set("^~"):
            continue
        lines.append(line.rstrip())
    return "\n".join(lines) + "\n"


def _collect_outputs(workdir: str, tree: str) -> Dict[str, bytes]:
    found: Dict[str, bytes] = {}
    out_root = os.path.join(workdir, "output")
    for dirpath, _dirnames, filenames in os.walk(out_root):
        for name in sorted(filenames):
            full = os.path.join(dirpath, name)
            rel = os.path.relpath(full, workdir).replace("\\", "/")
            with open(full, "rb") as handle:
                data = handle.read()
            try:
                text = data.decode("utf-8")
            except UnicodeDecodeError:
                found[rel] = data
                continue
            found[rel] = _normalise(text.replace("\r\n", "\n"), tree, workdir).encode("utf-8")
    return found


def run_case(tree: str, case: Case, model_path: str, workdir: str) -> Dict[str, bytes]:
    os.makedirs(workdir, exist_ok=True)
    cmd = [
        sys.executable,
        os.path.join(tree, "run_perf.py"),
        "--hardware_config", os.path.join(tree, HW_DIR, *case.hardware.split("/")),
        "--model_config", model_path,
    ]
    env = dict(os.environ)
    env.update({"PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1"})
    env.pop("RAPID_MEM_ONLY", None)
    env.pop("RAPID_VISUALIZE_GRAPHS", None)
    env.update(case.env)
    started = time.perf_counter()
    proc = subprocess.run(cmd, cwd=workdir, env=env, capture_output=True)
    elapsed = time.perf_counter() - started
    artefacts = _collect_outputs(workdir, tree)
    artefacts["<seconds>"] = f"{elapsed:.1f}".encode()  # informational; removed before comparing
    artefacts["<exit status>"] = f"{proc.returncode}\n".encode()
    artefacts["<stdout>"] = _normalise(proc.stdout.decode("utf-8", "replace").replace("\r\n", "\n"), tree, workdir).encode("utf-8")
    artefacts["<stderr>"] = _normalise(proc.stderr.decode("utf-8", "replace").replace("\r\n", "\n"), tree, workdir).encode("utf-8")
    return artefacts


# ---------------------------------------------------------------------------
# Pristine copy, comparison, reporting
# ---------------------------------------------------------------------------

def export_commit(commit: str, dest: str) -> None:
    try:
        archive = subprocess.run(
            ["git", "-C", REPO_ROOT, "archive", "--format=tar", commit],
            check=True, capture_output=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        detail = getattr(exc, "stderr", b"") or b""
        raise SystemExit(
            f"Could not export commit {commit} with `git archive`. Run this script inside a git clone "
            f"whose history contains that commit.\n{detail.decode('utf-8', 'replace')}"
        )
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        try:
            tar.extractall(dest, filter="data")
        except TypeError:  # Python < 3.12
            tar.extractall(dest)


def _force_remove(func, path, _exc):
    """Windows: some sync tools mark folders read-only, which makes rmtree fail."""
    os.chmod(path, stat.S_IWRITE)
    func(path)


def _rmtree(path: str) -> None:
    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=_force_remove)
    else:
        shutil.rmtree(path, onerror=lambda func, p, _info: _force_remove(func, p, None))


def compare(reference: Dict[str, bytes], candidate: Dict[str, bytes]) -> List[str]:
    """Return a human-readable description of every difference (empty list = identical)."""
    problems: List[str] = []
    for key in sorted(set(reference) | set(candidate)):
        if key not in candidate:
            problems.append(f"missing in working tree: {key}")
        elif key not in reference:
            problems.append(f"only in working tree: {key}")
        elif reference[key] != candidate[key]:
            ref_lines = reference[key].decode("utf-8", "replace").splitlines()
            new_lines = candidate[key].decode("utf-8", "replace").splitlines()
            diff = list(difflib.unified_diff(ref_lines, new_lines, "pristine", "working tree", lineterm="", n=1))
            problems.append(f"differs: {key}\n      " + "\n      ".join(diff[:30]))
    return problems


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", default=DEFAULT_BASE, help="pristine commit to compare against")
    parser.add_argument("-k", dest="keyword", default="", help="only run cases whose name contains this text")
    parser.add_argument("--list", action="store_true", help="list the case names and exit")
    parser.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1), help="parallel runs")
    parser.add_argument("--keep", action="store_true", help="keep the temporary directory for inspection")
    parser.add_argument("--full", action="store_true",
                        help="also run the very large models (DeepSeek-V3, GLM-4.7): about 10 more minutes")
    args = parser.parse_args(argv)

    cases = [case for case in build_cases() if args.keyword in case.name and (args.full or not case.slow)]
    if args.list:
        for case in cases:
            print(case.name + ("   (slow)" if case.slow else ""))
        return 0
    if not cases:
        print("No case matches.")
        return 2

    tmp = tempfile.mkdtemp(prefix="rapid_regress_")
    pristine = os.path.join(tmp, "pristine")
    os.makedirs(pristine)
    try:
        export_commit(args.base, pristine)
        print(f"Comparing the working tree against {args.base[:12]} on {len(cases)} cases ({args.jobs} at a time)")

        # One model file per case, shared by both trees, so the inputs are identical by construction.
        jobs: List[Tuple[int, str, str, str, str]] = []
        for index, case in enumerate(cases):
            case_dir = os.path.join(tmp, f"case_{index:03d}")
            os.makedirs(case_dir)
            for label, tree in (("pristine", pristine), ("working", REPO_ROOT)):
                shipped = os.path.join(tree, MODEL_DIR, *case.model.split("/"))
                if case.mutate is None:
                    model_path = shipped
                else:
                    with open(os.path.join(REPO_ROOT, MODEL_DIR, *case.model.split("/")), "r", encoding="utf-8") as handle:
                        cfg = yaml.safe_load(handle)
                    case.mutate(cfg)
                    model_path = os.path.join(case_dir, "model.yaml")
                    with open(model_path, "w", encoding="utf-8") as handle:
                        yaml.safe_dump(cfg, handle, sort_keys=False)
                jobs.append((index, label, tree, model_path, os.path.join(case_dir, label)))

        results: Dict[Tuple[int, str], Dict[str, bytes]] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
            future_map = {
                pool.submit(run_case, tree, cases[index], model_path, workdir): (index, label)
                for index, label, tree, model_path, workdir in jobs
            }
            for future in concurrent.futures.as_completed(future_map):
                results[future_map[future]] = future.result()

        failures = 0
        for index, case in enumerate(cases):
            reference = results[(index, "pristine")]
            candidate = results[(index, "working")]
            seconds = max(float(reference.pop("<seconds>")), float(candidate.pop("<seconds>")))
            problems = compare(reference, candidate)
            status = reference["<exit status>"].decode().strip()
            note = "" if status == "0" else f"  (both exit with status {status})"
            if problems:
                failures += 1
                print(f"FAIL  {case.name}  [{seconds:.0f}s]")
                for problem in problems:
                    print(f"    - {problem}")
            else:
                print(f"ok    {case.name}  [{seconds:.0f}s]{note}")
        print()
        if failures:
            print(f"{failures} of {len(cases)} cases differ from the pristine code.")
            return 1
        print(f"All {len(cases)} cases are byte-identical to the pristine code.")
        return 0
    finally:
        if args.keep:
            print(f"Temporary files kept in {tmp}")
        else:
            _rmtree(tmp)


if __name__ == "__main__":
    sys.exit(main())
