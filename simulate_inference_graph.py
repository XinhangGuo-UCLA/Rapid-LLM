# Copyright 2026 NanoCad lab, UCLA
# https://nanocad.ee.ucla.edu/
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
LLM Inference Simulation - Extended Graph Generation for Prefill + Decode

This module extends RAPID-LLM's LLM training simulation to support full inference
workflows including both prefill and autoregressive decode phases.
"""

import math
import os
import shutil
from typing import Any, Callable, Dict, List, Tuple, Optional
from dataclasses import dataclass

from simulate_train_graph import Graph
import llm_util
import mtp
from train_timing import LLMExecutionDispatcher

@dataclass
class InferenceConfig:
    """Configuration for inference simulation parameters."""
    batch_size: int
    seq_len: int  # prefill sequence length
    decode_len: int  # number of decode steps
    hidden_dim: int
    num_heads: int
    kv_heads: int
    intermediate_size: int
    vocab_size: int
    num_layers: int
    use_moe: bool 
    num_experts: int
    top_k: int

    
    moe_dp: int = 1  # inference expert pool expansion (used to size MoE routing group)
    pp: int = 1  # layer parallel
    tp: int = 1  # tensor parallel degree
    cp: int = 1  # context parallel degree
    tp_sp: bool = False  # sequence-parallel toggle
    # Decode sampling configuration
    sample_every: int = 32  # Sample every N decode steps

@dataclass
class DecodeSample:
    """Represents a sampled decode step with execution results."""
    step_id: int
    current_seq_len: int
    execution_time: float
    execution_energy: float
    graph_root: Any
    kv_cache_tokens: int
    # Project 4: for an MTP run, execution_time is the time per output token at this
    # position and this holds the round it came from (check, guess, normal step, ...).
    mtp: Optional[Dict[str, float]] = None


class DecodeGraph(Graph):
    """
    Graph builder for autoregressive decode phase.

    Extends the base Graph class to handle step-by-step token generation
    with evolving sequence lengths and KV-cache considerations.
    """

    def __init__(
        self,
        config: InferenceConfig,
        hw_config,
        model_config,
        time_calc_cls: Callable[..., Any],
        use_moe,
        num_experts,
        top_k,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.config = config
        self.hw_config = hw_config
        self.model_config = model_config
        self.time_calc_cls = time_calc_cls
        self._decode_sample_root: Optional[str] = None
        self.use_moe = config.use_moe
        self.num_experts = config.num_experts
        self.top_k = config.top_k
        # Mirror MoE configuration expected by shared GEMM utilities
        self.moe_num_experts = int(getattr(config, "num_experts", 1) or 1)
        self.moe_top_k = int(getattr(config, "top_k", 1) or 1)
        model_cfg = getattr(model_config, "model_config", None)
        self.moe_intermediate_size = int(
            getattr(model_cfg, "moe_intermediate_size", getattr(config, "intermediate_size", 0))
        )
        self.n_shared_experts = int(getattr(model_cfg, "n_shared_experts", 0) or 0)
        self.head_dim = getattr(model_cfg, "head_dim", None)
        attention_cfg = getattr(model_cfg, "attention", None)
        self.attention_type = getattr(attention_cfg, "attention_type", "mha")
        self.kv_lora_rank = getattr(attention_cfg, "kv_lora_rank", None)
        self.q_lora_rank = getattr(attention_cfg, "q_lora_rank", None)
        self.qk_nope_head_dim = getattr(attention_cfg, "qk_nope_head_dim", None)
        self.qk_rope_head_dim = getattr(attention_cfg, "qk_rope_head_dim", None)
        self.v_head_dim = getattr(attention_cfg, "v_head_dim", None)
        self.run_type = str(getattr(model_cfg, "run_type", "inference")).lower()
        self.mtp_summary: Optional[Dict[str, Any]] = None  # Project 4: filled by an MTP decode

    def build_decode_graph(self) -> Tuple[float, List[DecodeSample]]:
        """
        Build decode phase using sample-based approach for efficiency.

        Instead of simulating every decode step, we sample at regular intervals
        and integrate between sample points using linear interpolation.

        Returns:
            Tuple of (total_decode_time, list_of_decode_samples)
        """
        # Project 4: with MTP guesses one step of the loop is a whole round, not one token.
        mtp_cfg = mtp.MTPConfig.from_project_param(getattr(self.model_config, "project_param", None))
        if mtp_cfg.enabled:
            return self._build_mtp_decode_graph(mtp_cfg)

        # Determine decode steps we actually simulate
        sample_points = self._generate_sample_points()

        # Execute graphs at sample points
        decode_samples = []
        query_tokens = 1  # Course helper H2: new tokens per decode call (Projects 3 and 4)
        for step_id in sample_points:
            generated_tokens = step_id + 1
            total_seq_len = self.config.seq_len + generated_tokens

            gemm_shapes = llm_util.process_decode_gemm_shapes(
                self,
                batch_size=self.config.batch_size,
                current_seq_len=total_seq_len,
                d_model=self.config.hidden_dim,
                num_heads=self.config.num_heads,
                kv_heads=self.config.kv_heads,
                intermediate_size=self.moe_intermediate_size if self.use_moe else self.config.intermediate_size,
                vocab_size=self.config.vocab_size,
                model_type=self.model_config.model_config.model_type,
                query_tokens=query_tokens,
            )

            sample_time, sample_energy = self._execute_decode_step(
                step_id=step_id,
                total_seq_len=total_seq_len,
                gemm_shapes=gemm_shapes,
                query_tokens=query_tokens,
            )

            decode_samples.append(
                DecodeSample(
                    step_id=step_id,
                    current_seq_len=total_seq_len,
                    execution_time=sample_time,
                    execution_energy=sample_energy,
                    graph_root=None,
                    kv_cache_tokens=total_seq_len,
                )
            )

        total_decode_time, total_decode_energy = self._integrate_decode_samples(decode_samples)

        return total_decode_time, total_decode_energy, decode_samples

    def _build_mtp_decode_graph(self, mtp_cfg: "mtp.MTPConfig") -> Tuple[float, List[DecodeSample]]:
        """
        Project 4: decode in MTP rounds (D guesses, then one check of D + 1 positions).

        At every sampled output position three things are priced, each with the KV
        cache as it is at that position:

        * a normal decode step (one token per sequence): the reference for the speedup;
        * the check: one full-model pass over q = D + 1 positions of every sequence;
        * one guess: projection + MTP layer + shared output head, one token per sequence.

        A round costs check + D * guess and emits E tokens on average, so the time per
        output token at that position is round / E. That value takes the place of the
        step time, and the usual integration over the output tokens gives the decode time.
        """
        sample_points = self._generate_sample_points()
        guesses = mtp_cfg.guesses
        query_tokens = mtp_cfg.query_tokens
        tokens_per_round = mtp_cfg.tokens_per_round
        batch_size = self.config.batch_size
        decode_len = self.config.decode_len

        def decode_shapes(current_seq_len: int, tokens_per_call: int):
            return llm_util.process_decode_gemm_shapes(
                self,
                batch_size=batch_size,
                current_seq_len=current_seq_len,
                d_model=self.config.hidden_dim,
                num_heads=self.config.num_heads,
                kv_heads=self.config.kv_heads,
                intermediate_size=self.moe_intermediate_size if self.use_moe else self.config.intermediate_size,
                vocab_size=self.config.vocab_size,
                model_type=self.model_config.model_config.model_type,
                query_tokens=tokens_per_call,
            )

        decode_samples: List[DecodeSample] = []
        details: List[Dict[str, float]] = []
        for step_id in sample_points:
            cached_tokens = self.config.seq_len + step_id  # tokens in the KV cache when the round starts

            # Normal decode at this position: one new token on top of the cache.
            normal_seq_len = cached_tokens + 1
            normal_time, _normal_energy = self._execute_decode_step(
                step_id=step_id,
                total_seq_len=normal_seq_len,
                gemm_shapes=decode_shapes(normal_seq_len, 1),
                query_tokens=1,
                tag="normal",
            )

            # The check: the last known token plus the D guesses, all in one pass.
            check_seq_len = cached_tokens + query_tokens
            check_time, check_energy = self._execute_decode_step(
                step_id=step_id,
                total_seq_len=check_seq_len,
                gemm_shapes=decode_shapes(check_seq_len, query_tokens),
                query_tokens=query_tokens,
                tag="check",
                head_all_rows=mtp_cfg.head_all_rows,
            )

            # One guess, priced on a fresh timing object like every decode step.
            guess_calc = self.time_calc_cls(
                hw_config=self.hw_config,
                model_config=self.model_config,
                mode="LLM",
                output_dir="./output/LLM/",
            )
            # A guess attends over the MTP layer's own KV cache: the whole context, or only the
            # generated tokens when the MTP layers do not read the prompt (prefill_mtp_layers: false).
            guess_keys = mtp.kv_tokens_of_mtp_layer(mtp_cfg, kv_tokens=normal_seq_len, prefill_len=self.config.seq_len)
            guess = mtp.price_guess(guess_calc, mtp_cfg, batch_size=batch_size, total_seq_len=max(1, guess_keys))

            round_time = check_time + guesses * guess["total"]
            round_energy = check_energy + guesses * guess["energy"]
            per_token_time = round_time / tokens_per_round
            print(
                f"[mtp] sample step {step_id}: round = check {check_time:.4f}s + {guesses} x guess "
                f"{guess['total']:.4f}s = {round_time:.4f}s; {tokens_per_round:.4f} tokens/round -> "
                f"{per_token_time:.4f}s per output token (normal decode step {normal_time:.4f}s)"
            )

            detail = {
                "step_id": step_id,
                "cached_tokens": cached_tokens,
                "normal_step_s": normal_time,
                "check_s": check_time,
                "guess_s": guess["total"],
                "guess_projection_s": guess["projection"],
                "guess_layer_s": guess["layer"],
                "guess_head_s": guess["head"],
                "round_s": round_time,
                "per_token_s": per_token_time,
            }
            details.append(detail)
            decode_samples.append(
                DecodeSample(
                    step_id=step_id,
                    current_seq_len=check_seq_len,
                    execution_time=per_token_time,
                    execution_energy=round_energy / tokens_per_round,
                    graph_root=None,
                    kv_cache_tokens=check_seq_len,
                    mtp=detail,
                )
            )

        total_decode_time, total_decode_energy = self._integrate_decode_samples(decode_samples)

        def integrated(key: str, scale: float = 1.0) -> float:
            return mtp.integrate_samples(sample_points, [scale * item[key] for item in details], decode_len)

        normal_decode_time = integrated("normal_step_s")
        self.mtp_summary = {
            "guesses": guesses,
            "accept_prob": list(mtp_cfg.accept_probs),
            "layers_per_module": mtp_cfg.layers_per_module,
            "prefill_mtp_layers": mtp_cfg.prefill_mtp_layers,
            "head_all_rows": mtp_cfg.head_all_rows,
            "query_tokens": query_tokens,
            "tokens_per_round": tokens_per_round,
            "batch_size": batch_size,
            "output_tokens": decode_len,
            "rounds": decode_len / tokens_per_round,
            "rounds_exact": mtp.expected_rounds(decode_len, mtp_cfg.accept_probs),
            "decode_time_s": total_decode_time,
            "normal_decode_time_s": normal_decode_time,
            "time_per_token_s": total_decode_time / decode_len,
            "normal_time_per_token_s": normal_decode_time / decode_len,
            "speedup": normal_decode_time / total_decode_time,
            # decode_time_s split into its two parts (they add up to it):
            "check_time_s": integrated("check_s", 1.0 / tokens_per_round),
            "guess_time_s": integrated("guess_s", guesses / tokens_per_round),
            "samples": details,
        }

        return total_decode_time, total_decode_energy, decode_samples

    def _generate_sample_points(self) -> List[int]:
        """Generate decode step sample points based on sampling configuration."""
        sample_points = []

        # Always sample step 0 (first decode step)
        sample_points.append(0)

        # Sample at regular intervals
        for step_id in range(self.config.sample_every - 1, self.config.decode_len, self.config.sample_every):
            sample_points.append(step_id)

        # Always sample the last step if configured
        last_step = self.config.decode_len - 1
        if last_step not in sample_points:
            sample_points.append(last_step)

        return sorted(sample_points)

    def _execute_decode_step(
        self,
        *,
        step_id: int,
        total_seq_len: int,
        gemm_shapes: Dict[str, Tuple[int, ...]],
        query_tokens: int = 1,
        tag: Optional[str] = None,
        head_all_rows: bool = False,
    ) -> float:
        """Execute decode step using appropriate RAPID-LLM execution mode.

        ``tag`` (Project 4) names the pass when one sampled position prices several
        ("normal", "check"); None keeps the normal-decode log line and folder name.
        ``head_all_rows`` (Project 4) prices the output head for every row of the pass.
        """

        if not self.hw_config or not self.model_config:
            raise RuntimeError("Hardware config and model config are required for decode step execution.")
        if not self.time_calc_cls:
            raise RuntimeError("time_calc_cls must be provided for decode execution.")

        temp_time_calc = self.time_calc_cls(
            hw_config=self.hw_config,
            model_config=self.model_config,
            mode="LLM",
            output_dir="./output/LLM/",
        )

        base_dir = temp_time_calc.output_dir.rstrip(os.sep)
        sample_dir = None
        if self._debug_graphs_enabled():
            sample_name = f"step_{step_id:04d}" if tag is None else f"step_{step_id:04d}_{tag}"
            sample_dir = os.path.join(base_dir, "decode_samples", sample_name)
            root_dir = os.path.dirname(sample_dir)
            if self._decode_sample_root is None:
                self._decode_sample_root = root_dir
                if os.path.isdir(root_dir):
                    shutil.rmtree(root_dir, ignore_errors=True)
            os.makedirs(sample_dir, exist_ok=True)
            gemm_shapes_file = os.path.join(sample_dir, "decode_gemm_shapes.txt")
            with open(gemm_shapes_file, "w", encoding="utf-8") as f:
                for key, shape in gemm_shapes.items():
                    f.write(f"{key}: {shape}\n")
            prev_output_dir = temp_time_calc.output_dir
            temp_time_calc.output_dir = sample_dir

        execution_graphs, energy = temp_time_calc.prepare_decode_graphs(
            batch_size=self.config.batch_size,
            total_seq_len=total_seq_len,
            gemm_shapes=gemm_shapes,
            query_tokens=query_tokens,
            head_all_rows=head_all_rows,
        )
        (
            pipeline_graph,
            pipeline_root,
            _,
            _,
            transformer_graph,
            transformer_forward_root,
            transformer_backward_root,
            moe_transformer_graph,
            moe_transformer_forward_root,
            moe_transformer_backward_root,
            interconnect_params,
        ) = execution_graphs

        dispatcher = LLMExecutionDispatcher(
            time_calc=temp_time_calc,
            pipeline_graph=pipeline_graph,
            pipeline_root=pipeline_root,
            interconnect_params=interconnect_params,
            transformer_graph=transformer_graph,
            transformer_forward_root=transformer_forward_root,
            transformer_backward_root=transformer_backward_root,
            moe_transformer_graph=moe_transformer_graph,
            moe_transformer_forward_root=moe_transformer_forward_root,
            moe_transformer_backward_root=moe_transformer_backward_root,
        )

        result = dispatcher.run(temp_time_calc.execution_mode)
        if tag is None:
            log_head = f"[decode] sample step {step_id}"
        else:
            log_head = f"[mtp] sample step {step_id}, {tag} pass ({query_tokens} token(s) per sequence)"
        if sample_dir:
            temp_time_calc.output_dir = prev_output_dir
            print(
                f"{log_head}: seq_len={total_seq_len}, "
                f"time={result.total_time:.4f}s, artifacts={sample_dir}"
            )
        else:
            print(
                f"{log_head}: seq_len={total_seq_len}, "
                f"time={result.total_time:.4f}s"
            )
        return result.total_time, energy

    def _integrate_decode_samples(self, samples: List[DecodeSample]) -> float:
        """
        Integrate execution times between sample points using linear interpolation.

        Since attention cost grows linearly, we can use trapezoid rule integration
        to get accurate total time from sparse samples.
        """
        if not samples:
            raise ValueError("No decode samples available for integration")

        total_time = 0.0
        total_energy = 0.0

        for idx, sample in enumerate(samples):
            if idx == 0:
                total_time += sample.execution_time
                total_energy += sample.execution_energy
                if self._debug_graphs_enabled():
                    print(
                        f"[decode] integration seed step {sample.step_id:02d}: "
                        f"time={sample.execution_time:.4f}s, energy={sample.execution_energy:.4f}J"
                    )
                continue

            prev_sample = samples[idx - 1]
            step_gap = sample.step_id - prev_sample.step_id
            if step_gap <= 0:
                raise ValueError("Sample points must be strictly increasing")

            midpoint = 0.5 * (prev_sample.execution_time + sample.execution_time)
            segment_time = midpoint * step_gap
            total_time += segment_time

            midpoint_energy = 0.5 * (prev_sample.execution_energy + sample.execution_energy)
            segment_energy = midpoint_energy * step_gap
            total_energy += segment_energy

            print(
                f"[decode] integration segment {prev_sample.step_id}->{sample.step_id}: "
                f"width={step_gap}, midpoint={midpoint:.4f}s, contribution={segment_time:.4f}s"
            )

        last_sample = samples[-1]
        remaining_steps = self.config.decode_len - (last_sample.step_id + 1)
        if remaining_steps > 0:
            tail_time = remaining_steps * last_sample.execution_time
            total_time += tail_time
            total_energy += remaining_steps * last_sample.execution_energy
            print(
                f"[decode] integration tail from {last_sample.step_id} covering {remaining_steps} steps: "
                f"contribution={tail_time:.4f}s"
            )

        print(
            f"[decode] total interpolated decode time: {total_time:.4f}s, energy: {total_energy:.4f}J "
            f"from {len(samples)} samples"
        )

        return total_time, total_energy

    def _debug_graphs_enabled(self) -> bool:
        flag = os.environ.get("RAPID_VISUALIZE_GRAPHS")
        if flag is None:
            return False
        return flag.strip().lower() not in {"", "0", "false", "no"}



class InferenceEngine:
    """
    Main orchestrator for complete LLM inference simulation.

    Manages the transition from prefill to decode phases and coordinates
    the overall inference execution using existing RAPID-LLM infrastructure.
    """

    def __init__(
        self,
        config: InferenceConfig,
        hw_config=None,
        model_config=None,
        *,
        time_calc_cls: Optional[Callable[..., Any]] = None,
    ):
        self.config = config
        self.hw_config = hw_config
        self.model_config = model_config
        self.prefill_graph: Optional[Graph] = None
        self.decode_graph: Optional[DecodeGraph] = None
        self.time_calc_cls = time_calc_cls


    def _build_decode_graph(self) -> Tuple[float, List[DecodeSample]]:
        """
        Build decode phase using sample-based approach with proper RAPID-LLM integration.

        Returns:
            Tuple of (total_decode_time, decode_samples)
        """
        if self.time_calc_cls is None:
            raise RuntimeError("InferenceEngine requires time_calc_cls for decode graph building.")

        self.decode_graph = DecodeGraph(
            config=self.config,
            mode="inference",
            dp=1,
            pp=self.config.pp,
            tp=self.config.tp,
            cp=self.config.cp,
            ep=self.config.moe_dp,
            comp_times={},
            comm_metadata={},
            misc_metadata={
                "sequence_parallel": self.config.tp_sp,
            },
            hw_config=self.hw_config,
            model_config=self.model_config,
            time_calc_cls=self.time_calc_cls,
            use_moe=self.config.use_moe,
            num_experts=self.config.num_experts,
            top_k=self.config.top_k,
        )

        return self.decode_graph.build_decode_graph()
