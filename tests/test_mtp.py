"""Tests for ECE201C Project 4: speculative decoding with MTP (mtp.py and the q-token decode path)."""

import copy
import math
import random
from pathlib import Path

import pytest
import yaml

import config
import llm_util
import mtp
from inference_timing import TimeCalculationLLMInference

REPO = Path(__file__).resolve().parents[1]
HARDWARE = REPO / "configs" / "hardware-config" / "course_project" / "a100_80GB_1gpu.yaml"
MIMO = REPO / "configs" / "model-config" / "course_project" / "mimo_7b_inf.yaml"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _write_model(tmp_path, *, batch=4, prompt=256, output=16, mtp_block=None, name="model.yaml"):
    """A small MiMo-7B workload (short prompt, small batch) so each test runs in about a second."""
    with open(MIMO, "r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    cfg["model_param"]["global_batch_size"] = batch
    cfg["model_param"]["seq_len"] = prompt + output
    cfg["model_param"]["decode_len"] = output
    if mtp_block is not None:
        cfg["project_param"] = {"mtp": copy.deepcopy(mtp_block)}
    path = tmp_path / name
    with open(path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(cfg, handle, sort_keys=False)
    return path


def _timing_object(tmp_path, monkeypatch, **kwargs):
    monkeypatch.chdir(tmp_path)  # the simulator writes ./output relative to the working directory
    model_path = _write_model(tmp_path, **kwargs)
    hw = config.parse_config(str(HARDWARE), config_type="hardware")
    model = config.parse_config(str(model_path), config_type="LLM")
    config.validate_configs(hw, model)
    return TimeCalculationLLMInference(hw, model, "LLM", output_dir=str(tmp_path / "output" / "LLM"))


def _run(tmp_path, monkeypatch, **kwargs):
    tc = _timing_object(tmp_path, monkeypatch, **kwargs)
    result = tc.calc_total_inference_time()
    return tc, result


# ---------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------

def test_no_block_means_feature_off():
    for project_param in (None, {}, {"other_project": 1}, {"mtp": None}):
        cfg = mtp.MTPConfig.from_project_param(project_param)
        assert not cfg.enabled
        assert cfg.query_tokens == 1
        assert cfg.tokens_per_round == 1.0


def test_scalar_and_list_acceptance():
    scalar = mtp.MTPConfig.from_project_param({"mtp": {"guesses": 3, "accept_prob": 0.8}})
    assert scalar.enabled and scalar.query_tokens == 4
    assert scalar.accept_probs == (0.8, 0.8, 0.8)
    per_guess = mtp.MTPConfig.from_project_param({"mtp": {"guesses": 3, "accept_prob": [0.9, 0.8, 0.7]}})
    assert per_guess.accept_probs == (0.9, 0.8, 0.7)


def test_zero_guesses_is_neutral_whatever_else_is_set():
    cfg = mtp.MTPConfig.from_project_param({"mtp": {"guesses": 0, "accept_prob": 0.8, "layers_per_module": 2}})
    assert not cfg.enabled and cfg.accept_probs == ()


@pytest.mark.parametrize(
    "block",
    [
        {"guesses": -1},
        {"guesses": 2.0, "accept_prob": 0.5},
        {"guesses": True, "accept_prob": 0.5},
        {"guesses": 3},                                   # accept_prob missing
        {"guesses": 3, "accept_prob": 1.2},
        {"guesses": 3, "accept_prob": [0.9, 0.8]},        # one value per guess
        {"guesses": 3, "accept_prob": "high"},
        {"guesses": 3, "accept_prob": 0.8, "layers_per_module": 0},
        {"guesses": 3, "accept_prob": 0.8, "prefill_mtp_layers": "yes"},
        {"guesses": 3, "accept_prob": 0.8, "head_all_rows": 1},
        {"guesses": 3, "accept_prob": 0.8, "gueses": 3},  # typo: unknown keys stop the run
        ["guesses", 3],
    ],
)
def test_bad_inputs_are_refused(block):
    with pytest.raises(ValueError):
        mtp.MTPConfig.from_project_param({"mtp": block})


def test_example_config_is_one_point_of_the_required_evaluation():
    """configs/model-config/course_project/mimo_7b_mtp_inf.yaml: MiMo-7B itself plus the MTP block."""
    example = config.parse_config(str(MIMO.with_name("mimo_7b_mtp_inf.yaml")), config_type="LLM")
    shipped = config.parse_config(str(MIMO), config_type="LLM")
    cfg = mtp.MTPConfig.from_project_param(example.project_param)
    assert (cfg.guesses, cfg.accept_probs) == (3, (0.8, 0.8, 0.8))
    assert cfg.layers_per_module == 1 and cfg.prefill_mtp_layers and cfg.head_all_rows

    model = example.model_config
    assert model.global_batch_size == 32
    assert model.seq_len - model.decode_len == 2048 and model.decode_len == 128
    for field_name in ("hidden_dim", "num_layers", "vocab_size", "intermediate_size", "model_type"):
        assert getattr(model, field_name) == getattr(shipped.model_config, field_name), field_name
    for field_name in ("attention_type", "num_heads", "kv_heads"):
        assert getattr(model.attention, field_name) == getattr(shipped.model_config.attention, field_name), field_name
    assert shipped.project_param == {}                     # the shipped MiMo config is untouched


# ---------------------------------------------------------------------------
# round arithmetic
# ---------------------------------------------------------------------------

def test_expected_tokens_per_round_matches_the_handout():
    assert mtp.expected_tokens_per_round([0.8] * 4) == pytest.approx(3.3616)          # class slides
    assert mtp.expected_tokens_per_round([0.8] * 3) == pytest.approx(2.952)           # required evaluation
    assert mtp.expected_tokens_per_round([0.6] * 3) == pytest.approx(2.176)
    assert mtp.expected_tokens_per_round([0.9, 0.8, 0.7]) == pytest.approx(1 + 0.9 + 0.72 + 0.504)
    assert mtp.expected_tokens_per_round([]) == 1.0
    assert mtp.expected_tokens_per_round([1.0] * 5) == 6.0                            # every guess right
    assert mtp.expected_tokens_per_round([0.0] * 5) == 1.0                            # every guess wrong


def test_pmf_is_a_distribution_with_the_right_mean():
    probs = [0.9, 0.8, 0.7]
    pmf = mtp.tokens_per_round_pmf(probs)
    assert len(pmf) == len(probs) + 1
    assert sum(pmf) == pytest.approx(1.0)
    mean = sum((accepted + 1) * p for accepted, p in enumerate(pmf))
    assert mean == pytest.approx(mtp.expected_tokens_per_round(probs))


def test_expected_rounds_exact_agrees_with_simulation_and_the_long_run_value():
    probs = [0.8, 0.8, 0.8]
    output = 128
    exact = mtp.expected_rounds(output, probs)
    long_run = output / mtp.expected_tokens_per_round(probs)
    # The last round overshoots, so a finite output needs slightly more rounds than O / E.
    assert long_run < exact < long_run + 1.0

    rng = random.Random(201)
    trials = 20000
    total_rounds = 0
    for _ in range(trials):
        emitted = 0
        while emitted < output:
            total_rounds += 1
            emitted += 1
            for prob in probs:
                if rng.random() >= prob:
                    break
                emitted += 1
    assert total_rounds / trials == pytest.approx(exact, rel=5e-3)

    assert mtp.expected_rounds(output, []) == output                 # no guesses: one token per round
    assert mtp.expected_rounds(output, [0.0, 0.0]) == output         # never right: still one per round
    assert mtp.expected_rounds(8, [1.0] * 3) == 2                    # always right: 4 tokens per round


def test_slowest_sequence_of_a_batch_needs_more_rounds_than_the_average_one():
    probs = [0.8, 0.8, 0.8]
    output = 128
    cdf = mtp.rounds_cdf(output, probs)
    assert len(cdf) == output + 1 and cdf[0] == 0.0 and cdf[-1] == 1.0
    assert all(later >= earlier for earlier, later in zip(cdf, cdf[1:]))

    # One sequence is its own slowest; with more sequences the slowest one falls further behind.
    alone, of_32, of_64 = (mtp.expected_slowest_rounds(output, probs, batch) for batch in (1, 32, 64))
    assert alone == pytest.approx(mtp.expected_rounds(output, probs))
    assert alone < of_32 < of_64

    rng = random.Random(202)
    trials = 1000
    total_rounds = 0
    for _ in range(trials):
        slowest = 0
        for _ in range(32):
            emitted = rounds = 0
            while emitted < output:
                rounds += 1
                emitted += 1
                for prob in probs:
                    if rng.random() >= prob:
                        break
                    emitted += 1
            slowest = max(slowest, rounds)
        total_rounds += slowest
    assert total_rounds / trials == pytest.approx(of_32, rel=5e-3)

    # Without randomness the sequences stay in step.
    assert mtp.expected_slowest_rounds(8, [1.0] * 3, 64) == 2
    assert mtp.expected_slowest_rounds(output, [0.0] * 3, 64) == output
    assert mtp.expected_slowest_rounds(output, [], 64) == output


def test_integrate_samples_is_the_decode_loop_rule():
    # first sample + trapezoid over the gap + flat tail
    assert mtp.integrate_samples([0, 127], [1.0, 3.0], 128) == pytest.approx(1.0 + 0.5 * (1.0 + 3.0) * 127)
    assert mtp.integrate_samples([0], [2.0], 10) == pytest.approx(2.0 + 9 * 2.0)
    assert mtp.integrate_samples([0, 4], [1.0, 1.0], 8) == pytest.approx(8.0)


# ---------------------------------------------------------------------------
# q tokens per decode call (course helper H2)
# ---------------------------------------------------------------------------

def test_query_tokens_scale_the_decode_shapes(tmp_path, monkeypatch):
    tc = _timing_object(tmp_path, monkeypatch, batch=4)

    def shapes(q):
        return llm_util.autoregressive_decoder_gemm(
            tc, batch_size=4, current_seq_len=300, d_model=tc.hidden_dim, num_heads=tc.num_heads,
            kv_heads=tc.kv_heads, intermediate_size=tc.intermediate_size, vocab_size=tc.vocab_size,
            model_type=tc.model_type, query_tokens=q,
        )

    one, four = shapes(1), shapes(4)
    shared_heads = tc.num_heads // tc.kv_heads
    for key in ("qkv_proj", "output_proj", "ffn1", "ffn2", "linear", "router"):
        assert one[key][1] == 1 and four[key][1] == 4, key          # rows per sequence
        assert one[key][0] == four[key][0] == 4                      # batch
        assert one[key][2:] == four[key][2:]                         # the weights do not change
    # Attention: the q queries of a sequence are rows of one GEMM, so its K/V are read once.
    assert one["attention_score"] == (4 * tc.kv_heads, shared_heads, tc.head_dim, 300)
    assert four["attention_score"] == (4 * tc.kv_heads, 4 * shared_heads, tc.head_dim, 300)
    assert four["attention_output"] == (4 * tc.kv_heads, 4 * shared_heads, 300, tc.head_dim)

    with pytest.raises(ValueError):
        shapes(0)


def test_more_tokens_per_call_cost_more_but_far_less_than_separate_calls(tmp_path, monkeypatch):
    tc = _timing_object(tmp_path, monkeypatch, batch=4)

    def step(q):
        _, breakdown = tc._build_decode_transformer_results(
            batch_size=4, total_seq_len=256 + q, use_moe_layer=False, query_tokens=q
        )
        return tc.num_layers * breakdown["transformer_time_f"] + breakdown["linear_softmax_f"]

    one, four = step(1), step(4)
    assert one < four < 1.2 * one       # at batch 4 the call is bound by reading weights, not by compute
    assert four < 4 * one


def test_head_all_rows_only_changes_the_output_head(tmp_path, monkeypatch):
    tc = _timing_object(tmp_path, monkeypatch, batch=64)
    kwargs = dict(batch_size=64, total_seq_len=260, use_moe_layer=False, query_tokens=4)
    _, upstream = tc._build_decode_transformer_results(**kwargs)
    _, all_rows = tc._build_decode_transformer_results(head_all_rows=True, **kwargs)
    assert all_rows["transformer_time_f"] == upstream["transformer_time_f"]
    # 64 x 4 = 256 rows through a 4096 x 151680 head is compute-bound; one sequence's 4 rows are not.
    assert all_rows["linear_softmax_f"] > 1.3 * upstream["linear_softmax_f"]


# ---------------------------------------------------------------------------
# end to end
# ---------------------------------------------------------------------------

def test_zero_guesses_gives_exactly_normal_decode(tmp_path, monkeypatch):
    off_dir, neutral_dir = tmp_path / "off", tmp_path / "neutral"
    off_dir.mkdir()
    neutral_dir.mkdir()
    tc_off, off = _run(off_dir, monkeypatch)
    tc_neutral, neutral = _run(neutral_dir, monkeypatch, mtp_block={"guesses": 0, "accept_prob": 0.8})
    assert "mtp" not in off and "mtp" not in neutral
    assert neutral == off                                   # every reported number, bit for bit
    assert tc_neutral.memory_peak_gb == tc_off.memory_peak_gb


def test_round_model_end_to_end(tmp_path, monkeypatch):
    base_dir, mtp_dir = tmp_path / "base", tmp_path / "mtp"
    base_dir.mkdir()
    mtp_dir.mkdir()
    tc_base, base = _run(base_dir, monkeypatch)
    tc_mtp, result = _run(mtp_dir, monkeypatch, mtp_block={"guesses": 3, "accept_prob": 0.8})
    summary = result["mtp"]

    # The reference inside an MTP run is exactly what a normal-decode run reports.
    assert summary["normal_decode_time_s"] == base["decode_time"]
    assert summary["tokens_per_round"] == pytest.approx(2.952)
    assert summary["query_tokens"] == 4

    for sample in summary["samples"]:
        assert sample["round_s"] == pytest.approx(sample["check_s"] + 3 * sample["guess_s"])
        assert sample["per_token_s"] == pytest.approx(sample["round_s"] / 2.952)
        assert sample["guess_s"] == pytest.approx(
            sample["guess_projection_s"] + sample["guess_layer_s"] + sample["guess_head_s"]
        )
        assert sample["check_s"] >= sample["normal_step_s"]          # 4 positions never cost less than 1
        assert sample["guess_s"] < 0.25 * sample["normal_step_s"]    # one layer + head vs 36 layers + head

    assert result["decode_time"] == pytest.approx(summary["decode_time_s"])
    assert summary["check_time_s"] + summary["guess_time_s"] == pytest.approx(summary["decode_time_s"])
    assert summary["speedup"] == pytest.approx(base["decode_time"] / result["decode_time"])
    assert 1.0 < summary["speedup"] < 2.952                          # can never beat tokens per round

    # Prefill: three more layers (plus projections) read the prompt.
    overhead = result["prefill_time"] - base["prefill_time"]
    assert overhead == pytest.approx(summary["prefill_overhead_s"])
    assert 0.0 < overhead < 0.25 * base["prefill_time"]
    assert result["time_to_first_token"] == pytest.approx(result["prefill_time"] + summary["samples"][0]["round_s"])


def test_acceptance_only_rescales_the_same_rounds(tmp_path, monkeypatch):
    high_dir, low_dir = tmp_path / "high", tmp_path / "low"
    high_dir.mkdir()
    low_dir.mkdir()
    _, high = _run(high_dir, monkeypatch, mtp_block={"guesses": 3, "accept_prob": 0.8})
    _, low = _run(low_dir, monkeypatch, mtp_block={"guesses": 3, "accept_prob": 0.6})
    for a, b in zip(high["mtp"]["samples"], low["mtp"]["samples"]):
        assert a["round_s"] == b["round_s"]                 # a round costs the same; it just emits fewer tokens
    assert low["decode_time"] / high["decode_time"] == pytest.approx(2.952 / 2.176)
    assert low["mtp"]["speedup"] < high["mtp"]["speedup"]


def test_experiment_helpers_reevaluate_acceptance_exactly(tmp_path, monkeypatch):
    """project4/common.py derives every acceptance from one run; it must agree with direct runs."""
    import sys

    sys.path.insert(0, str(REPO / "project4"))
    import common

    high_dir, low_dir = tmp_path / "high", tmp_path / "low"
    high_dir.mkdir()
    low_dir.mkdir()
    _, high = _run(high_dir, monkeypatch, mtp_block={"guesses": 3, "accept_prob": 0.8})
    _, low = _run(low_dir, monkeypatch, mtp_block={"guesses": 3, "accept_prob": [0.9, 0.6, 0.3]})

    derived = common.at_acceptance({"mtp": high["mtp"]}, [0.9, 0.6, 0.3])
    assert derived["tokens_per_round"] == pytest.approx(low["mtp"]["tokens_per_round"])
    assert derived["decode_time_s"] == pytest.approx(low["decode_time"])
    assert derived["speedup"] == pytest.approx(low["mtp"]["speedup"])
    same = common.at_acceptance({"mtp": high["mtp"]}, 0.8)
    assert same["speedup"] == pytest.approx(high["mtp"]["speedup"])

    # At the break-even acceptance MTP is exactly as fast as normal decode.
    break_even = common.break_even_acceptance({"mtp": high["mtp"]})
    assert 0.0 < break_even < 0.8
    assert common.at_acceptance({"mtp": high["mtp"]}, break_even)["speedup"] == pytest.approx(1.0)


def test_memory_adds_the_modules_and_their_kv_cache(tmp_path, monkeypatch):
    base_dir, mtp_dir, bare_dir = tmp_path / "base", tmp_path / "mtp", tmp_path / "bare"
    for folder in (base_dir, mtp_dir, bare_dir):
        folder.mkdir()
    batch, prompt, output, guesses = 4, 256, 16, 3
    tc_base, _ = _run(base_dir, monkeypatch, batch=batch, prompt=prompt, output=output)
    tc_mtp, result = _run(mtp_dir, monkeypatch, batch=batch, prompt=prompt, output=output,
                          mtp_block={"guesses": guesses, "accept_prob": 0.8})
    memory = result["mtp"]["memory"]

    hidden, inter = tc_mtp.hidden_dim, tc_mtp.intermediate_size
    kv_width = tc_mtp.kv_heads * tc_mtp.head_dim
    q_width = tc_mtp.num_heads * tc_mtp.head_dim
    layer_params = hidden * (q_width + 2 * kv_width) + q_width * hidden + 3 * hidden * inter   # attention + SwiGLU
    projection_params = 2 * hidden * hidden
    bytes_per_value = 2                                                                        # bf16
    assert memory["weights"] == pytest.approx(guesses * (layer_params + projection_params) * bytes_per_value)

    kv_tokens = prompt + output + guesses          # the last check leaves up to D speculative tokens
    assert memory["kv_cache"] == pytest.approx(guesses * batch * kv_tokens * 2 * kv_width * bytes_per_value)
    assert memory["total"] == pytest.approx(memory["weights"] + memory["kv_cache"])

    gib = float(1024 ** 3)
    assert tc_mtp.memory_peak_gb > tc_base.memory_peak_gb
    assert tc_mtp.memory_peak_gb - tc_base.memory_peak_gb == pytest.approx(memory["total"] / gib, rel=0.15)

    # Modules that never read the prompt keep a KV cache for the generated tokens only.
    tc_bare, bare = _run(bare_dir, monkeypatch, batch=batch, prompt=prompt, output=output,
                         mtp_block={"guesses": guesses, "accept_prob": 0.8, "prefill_mtp_layers": False})
    assert bare["mtp"]["memory"]["weights"] == memory["weights"]
    assert bare["mtp"]["memory"]["kv_cache"] == pytest.approx(
        guesses * batch * (output + guesses) * 2 * kv_width * bytes_per_value
    )
    assert bare["mtp"]["prefill_overhead_s"] == 0.0


def test_modules_that_skip_the_prompt_guess_over_the_generated_tokens_only(tmp_path, monkeypatch):
    full_dir, bare_dir = tmp_path / "full", tmp_path / "bare"
    full_dir.mkdir()
    bare_dir.mkdir()
    block = {"guesses": 3, "accept_prob": 0.8}
    _, full = _run(full_dir, monkeypatch, batch=16, prompt=1024, mtp_block=block)
    _, bare = _run(bare_dir, monkeypatch, batch=16, prompt=1024, mtp_block=dict(block, prefill_mtp_layers=False))
    for a, b in zip(full["mtp"]["samples"], bare["mtp"]["samples"]):
        assert b["normal_step_s"] == a["normal_step_s"] and b["check_s"] == a["check_s"]
        assert b["guess_projection_s"] == a["guess_projection_s"] and b["guess_head_s"] == a["guess_head_s"]
        assert b["guess_layer_s"] < a["guess_layer_s"]          # far fewer keys in the module's own KV cache
    assert bare["mtp"]["speedup"] > full["mtp"]["speedup"]
    assert bare["prefill_time"] < full["prefill_time"]


def test_layers_per_module_scales_the_layer_part_of_a_guess(tmp_path, monkeypatch):
    one_dir, two_dir = tmp_path / "one", tmp_path / "two"
    one_dir.mkdir()
    two_dir.mkdir()
    _, one = _run(one_dir, monkeypatch, mtp_block={"guesses": 2, "accept_prob": 0.7})
    _, two = _run(two_dir, monkeypatch, mtp_block={"guesses": 2, "accept_prob": 0.7, "layers_per_module": 2})
    a, b = one["mtp"]["samples"][0], two["mtp"]["samples"][0]
    assert b["guess_layer_s"] == pytest.approx(2 * a["guess_layer_s"])
    assert b["guess_head_s"] == a["guess_head_s"]
    assert b["guess_projection_s"] == a["guess_projection_s"]
    assert b["check_s"] == a["check_s"]
