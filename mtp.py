"""ECE201C Project 4: speculative decoding with multi-token prediction (MTP).

The model
---------
MTP adds D small modules to a language model. Each module owns one transformer
layer and a projection from 2H to H; the token embedding and the output head
are shared with the main model. Decoding then proceeds in rounds:

1. the D modules guess the next D tokens one after another. A guess is one
   projection, one transformer layer and the shared output head, for a single
   token per sequence;
2. one pass of the full model checks all D + 1 positions at once;
3. guess k is right with probability p_k and the round stops at the first wrong
   guess, so a round emits

       E = 1 + p_1 + p_1 p_2 + ... + p_1 p_2 ... p_D

   tokens on average: the accepted guesses plus the full model's own next token.

Time per output token is (check + D guesses) / E.

Inputs
------
All inputs live in the model YAML, next to ``model_param`` (course helper H1)::

    project_param:
      mtp:
        guesses: 3                 # D. 0, or no block at all, is normal decode
        accept_prob: 0.8           # p, or one value per guess: [0.9, 0.8, 0.7]
        layers_per_module: 1       # transformer layers inside each MTP module
        prefill_mtp_layers: true   # the MTP layers also read the prompt (see below)
        head_all_rows: true        # price the output head for every row (see below)

``prefill_mtp_layers``: an MTP layer attends over its own key/value cache. For
that cache to cover the prompt, the layer has to process the prompt during
prefill, which costs D extra layers (plus projections) of prefill time and D
layers of prompt KV cache. Set it to false to model modules that only ever see
the generated tokens: no extra prefill, a cache that holds the generated tokens
only, and guesses that attend over those tokens only.

``head_all_rows``: the unmodified decode step prices the output-head GEMM for
the tokens of one sequence, whatever the batch (prefill prices all rows). With
one token per sequence that is harmless up to batch ~128, because reading the
head's weights dominates. An MTP check has batch x (D + 1) rows, which is
compute-bound from ~128 rows on, so by default the MTP passes (check and
guesses) price every row. Set it to false to price them exactly like the
unmodified decode step. Normal decode is never affected by this switch.

What lives where
----------------
This file holds what is specific to MTP: reading the inputs, the round
arithmetic, the price of one guess, the prefill overhead and the extra memory.
How many tokens one model call handles is a general property of the decode
path; it is implemented through the ``query_tokens`` argument (course helper
H2) in ``llm_util.autoregressive_decoder_gemm`` and
``inference_timing._build_decode_transformer_results``.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

PROJECT_PARAM_KEY = "mtp"
_ALLOWED_KEYS = ("guesses", "accept_prob", "layers_per_module", "prefill_mtp_layers", "head_all_rows")


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MTPConfig:
    """Validated ``project_param.mtp`` block. The default instance means "feature off"."""

    guesses: int = 0                         # D
    accept_probs: Tuple[float, ...] = ()     # p_1 .. p_D
    layers_per_module: int = 1
    prefill_mtp_layers: bool = True
    head_all_rows: bool = True

    @property
    def enabled(self) -> bool:
        return self.guesses > 0

    @property
    def query_tokens(self) -> int:
        """Positions the checking pass handles per sequence: the last known token plus D guesses."""
        return self.guesses + 1

    @property
    def tokens_per_round(self) -> float:
        return expected_tokens_per_round(self.accept_probs)

    @classmethod
    def from_project_param(cls, project_param: Optional[Mapping[str, Any]]) -> "MTPConfig":
        block = (project_param or {}).get(PROJECT_PARAM_KEY)
        if block is None:
            return cls()
        if not isinstance(block, Mapping):
            raise ValueError(
                f"project_param.{PROJECT_PARAM_KEY} must be a mapping with the keys {list(_ALLOWED_KEYS)}; "
                f"got {type(block).__name__}"
            )
        unknown = sorted(set(block) - set(_ALLOWED_KEYS))
        if unknown:
            raise ValueError(
                f"Unknown key(s) in project_param.{PROJECT_PARAM_KEY}: {unknown}. Allowed: {list(_ALLOWED_KEYS)}"
            )

        guesses = block.get("guesses", 0)
        if isinstance(guesses, bool) or not isinstance(guesses, int) or guesses < 0:
            raise ValueError(f"project_param.mtp.guesses must be an integer >= 0 (got {guesses!r})")

        layers = block.get("layers_per_module", 1)
        if isinstance(layers, bool) or not isinstance(layers, int) or layers < 1:
            raise ValueError(f"project_param.mtp.layers_per_module must be an integer >= 1 (got {layers!r})")

        prefill = block.get("prefill_mtp_layers", True)
        if not isinstance(prefill, bool):
            raise ValueError(f"project_param.mtp.prefill_mtp_layers must be true or false (got {prefill!r})")

        head_all_rows = block.get("head_all_rows", True)
        if not isinstance(head_all_rows, bool):
            raise ValueError(f"project_param.mtp.head_all_rows must be true or false (got {head_all_rows!r})")

        probs: Tuple[float, ...] = ()
        if guesses > 0:
            if "accept_prob" not in block:
                raise ValueError("project_param.mtp.accept_prob is required when guesses > 0")
            probs = _read_accept_prob(block["accept_prob"], guesses)
        return cls(
            guesses=guesses,
            accept_probs=probs,
            layers_per_module=layers,
            prefill_mtp_layers=prefill,
            head_all_rows=head_all_rows,
        )


def _read_accept_prob(raw: Any, guesses: int) -> Tuple[float, ...]:
    def one(value: Any) -> float:
        if isinstance(value, bool) or not isinstance(value, Real) or not 0.0 <= float(value) <= 1.0:
            raise ValueError(f"project_param.mtp.accept_prob values must be numbers in [0, 1] (got {value!r})")
        return float(value)

    if isinstance(raw, (list, tuple)):
        if len(raw) != guesses:
            raise ValueError(
                f"project_param.mtp.accept_prob lists one probability per guess: expected {guesses}, got {len(raw)}"
            )
        return tuple(one(value) for value in raw)
    return tuple(one(raw) for _ in range(guesses))


def config_of(time_calc: Any) -> MTPConfig:
    """The MTP inputs of a timing object (feature off if it carries none)."""
    cached = getattr(time_calc, "mtp_config", None)
    if isinstance(cached, MTPConfig):
        return cached
    return MTPConfig.from_project_param(getattr(time_calc, "project_param", None))


# ---------------------------------------------------------------------------
# Round arithmetic
# ---------------------------------------------------------------------------

def expected_tokens_per_round(accept_probs: Sequence[float]) -> float:
    """E = 1 + p_1 + p_1 p_2 + ... : accepted guesses plus the full model's own token."""
    total = 1.0
    run = 1.0
    for prob in accept_probs:
        run *= prob
        total += run
    return total


def tokens_per_round_pmf(accept_probs: Sequence[float]) -> List[float]:
    """pmf[k] = probability that exactly k guesses are accepted, i.e. the round emits k + 1 tokens."""
    pmf: List[float] = []
    run = 1.0
    for prob in accept_probs:
        pmf.append(run * (1.0 - prob))
        run *= prob
    pmf.append(run)
    return pmf


def expected_rounds(output_tokens: int, accept_probs: Sequence[float]) -> float:
    """Exact expected number of rounds until at least ``output_tokens`` tokens are out.

    ``output_tokens / E`` is the long-run value; this adds the effect of the last
    round overshooting a finite output length.
    """
    pmf = tokens_per_round_pmf(accept_probs)
    need = [0.0] * (int(output_tokens) + 1)  # need[m]: expected rounds to emit >= m more tokens
    for remaining in range(1, len(need)):
        need[remaining] = 1.0 + sum(
            prob * need[max(0, remaining - (accepted + 1))] for accepted, prob in enumerate(pmf)
        )
    return need[-1]


def rounds_cdf(output_tokens: int, accept_probs: Sequence[float]) -> List[float]:
    """cdf[n] = probability that a sequence has at least ``output_tokens`` tokens out after n rounds.

    A round emits at least one token, so the list ends at n = ``output_tokens`` with a 1.
    """
    pmf = tokens_per_round_pmf(accept_probs)
    target = int(output_tokens)
    if target <= 0:
        return [1.0]
    short = [0.0] * target                   # short[t]: probability of exactly t tokens so far, t < target
    short[0] = 1.0
    done = 0.0                               # probability of having reached the target
    cdf = [0.0]
    for _ in range(target - 1):
        after = [0.0] * target
        for emitted, mass in enumerate(short):
            if mass == 0.0:
                continue
            for accepted, prob in enumerate(pmf):
                total = emitted + accepted + 1
                if total < target:
                    after[total] += mass * prob
                else:
                    done += mass * prob
        short = after
        cdf.append(min(1.0, done))
    cdf.append(1.0)                          # ``target`` rounds always emit at least ``target`` tokens
    return cdf


def expected_slowest_rounds(output_tokens: int, accept_probs: Sequence[float], batch_size: int) -> float:
    """Expected rounds until every one of ``batch_size`` sequences has ``output_tokens`` tokens out.

    Each sequence accepts its own number of guesses, so the sequences of a batch drift apart, and a
    fixed batch is done only when its slowest sequence is. The decode time of the model uses the
    average sequence instead (``output_tokens / E``); this function measures what that leaves out.
    With one sequence it equals ``expected_rounds``.
    """
    # E[max] = sum over n of P(some sequence still needs more than n rounds).
    return sum(1.0 - done ** int(batch_size) for done in rounds_cdf(output_tokens, accept_probs)[:-1])


def integrate_samples(step_ids: Sequence[int], values: Sequence[float], total_steps: int) -> float:
    """Sum a per-token quantity over all output tokens from a few sampled positions.

    Same rule as ``DecodeGraph._integrate_decode_samples``: the first sample, then
    trapezoids between samples, then a flat tail.
    """
    total = values[0]
    for idx in range(1, len(values)):
        total += 0.5 * (values[idx - 1] + values[idx]) * (step_ids[idx] - step_ids[idx - 1])
    remaining = total_steps - (step_ids[-1] + 1)
    if remaining > 0:
        total += remaining * values[-1]
    return total


# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------

def mtp_layer_is_moe(time_calc: Any) -> bool:
    """An MTP module copies the model's last transformer block: MoE if that block is MoE."""
    mask = list(getattr(time_calc, "moe_layer_mask", []) or [])
    return bool(getattr(time_calc, "use_moe", False) and mask and mask[-1])


def projection_time(time_calc: Any, rows: int) -> float:
    """Time of the 2H -> H projection for ``rows`` tokens, priced like any other GEMM."""
    hidden = int(time_calc.hidden_dim)
    return time_calc.get_gemm_time(int(rows), 2 * hidden, hidden, "mtp_projection_f")[0]


def price_guess(time_calc: Any, cfg: MTPConfig, *, batch_size: int, total_seq_len: int) -> Dict[str, float]:
    """Price one guess: projection + the module's transformer layer(s) + the shared output head.

    One token per sequence, attending over ``total_seq_len`` keys of the module's own KV cache.
    """
    timings, breakdown = time_calc._build_decode_transformer_results(
        batch_size=batch_size,
        total_seq_len=total_seq_len,
        use_moe_layer=mtp_layer_is_moe(time_calc),
        query_tokens=1,
        head_all_rows=cfg.head_all_rows,
    )
    projection = projection_time(time_calc, batch_size)
    layer = cfg.layers_per_module * breakdown["transformer_time_f"]
    head = breakdown["linear_softmax_f"]
    # Energy in the tool's own convention (one layer's operations plus the head).
    energy = time_calc.calc_energy(timings, batch_size * int(time_calc.hidden_dim) * time_calc.precision_bytes)
    return {
        "projection": projection,
        "layer": layer,
        "head": head,
        "total": projection + layer + head,
        "energy": energy,
    }


def prefill_overhead(
    time_calc: Any,
    cfg: MTPConfig,
    *,
    batch_size: int,
    prefill_len: int,
    layer_time_f: float,
) -> Dict[str, float]:
    """Extra prefill time when the D MTP layers also process the prompt.

    Per module: one projection over all prompt tokens plus its transformer layer(s),
    priced as a prefill layer of the main model. No output head: nothing is guessed yet.
    """
    if not (cfg.enabled and cfg.prefill_mtp_layers) or prefill_len <= 0:
        return {"projection": 0.0, "layer": 0.0, "total": 0.0}
    projection = projection_time(time_calc, batch_size * prefill_len)
    layer = cfg.layers_per_module * layer_time_f
    return {"projection": projection, "layer": layer, "total": cfg.guesses * (projection + layer)}


# ---------------------------------------------------------------------------
# Memory
# ---------------------------------------------------------------------------

def extra_static_bytes(
    cfg: MTPConfig,
    *,
    layer_weight_bytes: float,
    layer_kv_bytes: float,
    projection_weight_bytes: float,
) -> Dict[str, float]:
    """Weights and KV cache of the D MTP modules on one device.

    The embedding table and the output head are shared with the main model and
    therefore add nothing here.
    """
    weights = cfg.guesses * (cfg.layers_per_module * layer_weight_bytes + projection_weight_bytes)
    kv_cache = cfg.guesses * cfg.layers_per_module * layer_kv_bytes
    return {"weights": weights, "kv_cache": kv_cache, "total": weights + kv_cache}


def kv_tokens_of_mtp_layer(cfg: MTPConfig, *, kv_tokens: int, prefill_len: int) -> int:
    """Tokens held in one MTP layer's KV cache when a main layer holds ``kv_tokens``."""
    if cfg.prefill_mtp_layers:
        return int(kv_tokens)
    return max(0, int(kv_tokens) - int(prefill_len))


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def format_summary(summary: Mapping[str, Any]) -> List[str]:
    """Human-readable lines for the console and for LLM_inference_results.txt."""
    probs = " ".join(f"{p:g}" for p in summary["accept_prob"])
    first = summary["samples"][0]
    last = summary["samples"][-1]

    def round_line(tag: str, sample: Mapping[str, Any]) -> str:
        return (
            f"  Round at {tag} (cache {sample['cached_tokens']} tokens): "
            f"check {sample['check_s'] * 1e3:.3f} ms + {summary['guesses']} x guess {sample['guess_s'] * 1e3:.3f} ms "
            f"= {sample['round_s'] * 1e3:.3f} ms; normal decode step {sample['normal_step_s'] * 1e3:.3f} ms"
        )

    guess = first["guess_s"]
    lines = [
        "MTP speculative decoding (Project 4)",
        f"  Guesses per round D: {summary['guesses']}, acceptance p: {probs}, "
        f"layers per module: {summary['layers_per_module']}",
        f"  Expected tokens per round: {summary['tokens_per_round']:.4f}",
        round_line("first output token", first),
        round_line("last output token", last),
        f"  One guess = projection {first['guess_projection_s'] / guess * 100:.1f}% + "
        f"layer {first['guess_layer_s'] / guess * 100:.1f}% + output head {first['guess_head_s'] / guess * 100:.1f}%",
        f"  Time per output token: {summary['time_per_token_s'] * 1e3:.3f} ms with MTP, "
        f"{summary['normal_time_per_token_s'] * 1e3:.3f} ms normal decode",
        f"  Speedup over normal decode: {summary['speedup']:.3f}x",
        f"  Decode time for {summary['output_tokens']} tokens: {summary['decode_time_s']:.4f} s with MTP "
        f"(about {summary['rounds']:.1f} rounds), {summary['normal_decode_time_s']:.4f} s normal decode",
    ]
    overhead = summary.get("prefill_overhead_s")
    if overhead is not None:
        lines.append(
            f"  Prefill: MTP layers add {overhead:.4f} s (included in the prefill time and time to first token)"
        )
    memory = summary.get("memory")
    if memory:
        gib = float(1024 ** 3)
        lines.append(
            f"  MTP memory per GPU at the end of decode: weights {memory['weights'] / gib:.2f} GiB + "
            f"KV cache {memory['kv_cache'] / gib:.2f} GiB (included in the peak memory)"
        )
    return lines
