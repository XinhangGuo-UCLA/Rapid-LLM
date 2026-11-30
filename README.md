# ECE201C Project 4: speculative decoding with MTP in RAPID-LLM

This fork adds a timing and memory model of **speculative decoding with multi-token prediction
(MTP)** to RAPID-LLM. Nothing is trained and no model is run: RAPID-LLM prices operations from the
model's shape and the GPU's compute rate and memory bandwidth, and this project teaches it what an
MTP round costs.

MTP adds D small modules to a model. Each module is one transformer layer plus a projection from
2H to H, and shares the model's embedding and output head. Decoding proceeds in rounds: the D
modules guess the next D tokens one after another, then one pass of the full model checks all
D + 1 positions at once. A guess is right with probability p and a round stops at the first wrong
guess, so a round emits 1 + p + p² + … + p^D tokens on average.

The rest of this section covers setup, how to reproduce every result, how to run one MTP
configuration by hand, the model, the results and the checks. The original course README follows
after it.

## Setup

Python 3.12. No GPU is needed; a full reproduction is CPU work only. All of this work is on the
`course` branch, so clone that branch:

```bash
git clone -b course <URL of this repository>
cd Rapid-LLM
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt pytest
pytest -q                           # 67 tests pass, 2 are skipped
```

`requirements.txt` holds the simulator's own packages (numpy, pandas, pyyaml, graphviz) plus
matplotlib, which is used only for the figures.

Two notes for Windows:

- If the output of a run is piped or captured, set `PYTHONUTF8=1` first on systems whose code page
  cannot encode `µ` (the simulator prints it). The scripts under `project4/` set it themselves.
- Do not keep the repository inside a OneDrive-synced folder. OneDrive marks folders read-only, and
  `run_perf.py` then fails to clear its `output/` folder from the second run on.

## Reproduce every result in one shot

```bash
python reproduce.py
```

This runs the required evaluation, the validation and all case studies (116 simulations, in
parallel on half the cores) and rewrites everything under `project4/results/`. It takes 10 to 20
minutes on our laptop with 16 simulations at a time, depending on its load. Every simulation is
deterministic: on our machine a rerun, also from a fresh clone, regenerates every file exactly.
Options: `--jobs N` sets the number of parallel simulations, and `--skip-validation` leaves out the
six slow DeepSeek-V3 runs.

Which output is which result, and on which slide of the presentation it is shown:

| Result | Slide | Output under `project4/results/` | Command for this result alone |
|---|---|---|---|
| R1. Required evaluation: time per output token, speedup, peak memory | 2, 5, 6, 7 | `required_evaluation.md`, `required_evaluation.csv` | `python project4/required_eval.py` |
| R2. Validation against published DeepSeek-V3 numbers | 6 | `validation.md`, `validation.csv` | `python project4/validation.py` |
| R3. Speedup, tokens per second and break-even acceptance against batch size, for four acceptance rates and three prompt lengths | 8 (left) | `figures/batch_speedup.png`, `figures/slide_batch_p08.png`, `batch.csv` | `python project4/case_studies.py batch` |
| R4. Cost of a round against the tokens it yields; what a guess is made of (projection, layer, output head) | 5 | `figures/batch_round_cost.png`, `batch.csv` | `python project4/case_studies.py batch` |
| R5. What a normal step and a 4-position check are made of | 8 (right) | `figures/anatomy_step_vs_check.png`, `anatomy.csv` | `python project4/case_studies.py anatomy` |
| R6. Speedup against the number of guesses D, and the best D | 9 | `figures/depth_speedup.png`, `figures/slide_depth.png`, `depth.csv` | `python project4/case_studies.py depth` |
| R7. Predicted speedup at MiMo-7B's published acceptance rates | not shown | `mimo_published_acceptance.csv` | `python project4/case_studies.py depth` |
| R8. Speedup on other hardware (faster memory, faster compute, H100) | 10 | `figures/hardware_speedup.png`, `hardware.csv` | `python project4/case_studies.py hardware` |
| R9. Largest batch that fits, with and without MTP | 7 | `max_batch.csv` | `python project4/case_studies.py max_batch` |
| R10. Effect of our modelling choices | 6 | `modelling.csv`, `slowest_sequence.csv` | `python project4/case_studies.py modelling` |

How the slides use these files:

- `figures/slide_batch_p08.png` and `figures/slide_depth.png` are placed on slides 8 and 9 as they
  are. They show the same rows as `figures/batch_speedup.png` (its p = 0.8 lines) and
  `figures/depth_speedup.png`, drawn at the size they have on the slide.
- The bar charts on slides 7, 8 (right) and 10 are drawn in PowerPoint from `required_evaluation.csv`,
  `anatomy.csv` and `hardware.csv`.
- The timeline on slide 2 is drawn to scale from the batch-32 row of R1: a normal step of 19.043 ms,
  a check of 22.028 ms and a guess of 1.203 ms.
- Slide 11 repeats numbers of slides 5 to 10. Slides 1, 3 and 4 show no results; the statement on
  slide 4 that the output is unchanged with MTP off is what `project4/regress.py` reports (see Checks).

`case_studies.md` collects R3 to R10 with their tables and a short reading of each. A command for
one result rewrites that result's CSV and figure; `case_studies.md` is rewritten once all six case
studies have been run in the clone, which `reproduce.py` does. The generated model configs and the
raw per-simulation JSON files are kept under `project4/work/` (not in git).

## Run one MTP configuration by hand

All MTP inputs go in the model YAML, in a `project_param` block next to `model_param`:

```yaml
project_param:
  mtp:
    guesses: 3                 # D: MTP modules = guesses per round. 0, or no block, is normal decode
    accept_prob: 0.8           # p; or one value per guess, for example [0.9, 0.8, 0.7]
    layers_per_module: 1       # optional: transformer layers in each MTP module
    prefill_mtp_layers: true   # optional: the MTP layers also read the prompt
    head_all_rows: true        # optional: price the output head for every row of an MTP pass
```

`configs/model-config/course_project/mimo_7b_mtp_inf.yaml` is a ready-made example: MiMo-7B at
batch 32, prompt 2048, output 128, D = 3, p = 0.8 (one point of the required evaluation).

```bash
python run_perf.py --hardware_config configs/hardware-config/course_project/a100_80GB_1gpu.yaml \
                   --model_config configs/model-config/course_project/mimo_7b_mtp_inf.yaml
```

Besides the usual output it prints, and writes to `output/LLM/LLM_inference_results.txt`:

```
MTP speculative decoding (Project 4)
  Guesses per round D: 3, acceptance p: 0.8 0.8 0.8, layers per module: 1
  Expected tokens per round: 2.9520
  Round at first output token (cache 2048 tokens): check 22.028 ms + 3 x guess 1.203 ms = 25.636 ms; normal decode step 19.043 ms
  ...
  Time per output token: 8.750 ms with MTP, 19.193 ms normal decode
  Speedup over normal decode: 2.193x
```

Peak memory is in `output/LLM/memory-summary/memory_capacity_comparison.txt`, as for any run. For
exact numbers in machine-readable form use
`python project4/run_case.py --hardware_config ... --model_config ... --json result.json`.

## The model

At each sampled output position the simulator prices three things, each with the KV cache as it is
at that position:

| Piece | What it is | How it is priced |
|---|---|---|
| Normal decode step | one token per sequence through the full model | the unmodified simulator; it is the reference for the speedup |
| Check | one pass of the full model over q = D + 1 tokens per sequence | the same decode path with q tokens per call (course helper `query_tokens`) |
| Guess | 2H -> H projection, one transformer layer, shared output head, one token per sequence | the simulator's per-layer and output-head times for a decode step, plus one GEMM for the projection |

Then:

- round time = check + D × guess;
- tokens per round E = 1 + p₁ + p₁p₂ + … + p₁…p_D;
- time per output token = round time / E, summed over the output with the simulator's usual
  sampling of decode positions;
- speedup = normal decode time / MTP decode time.

What a check with q tokens per sequence changes: every weight matrix multiply gets q times the rows,
and the q queries of a sequence are rows of one attention multiply, so the weights and each
sequence's KV cache are still read once per call.

Memory adds, per MTP module, the weights of one transformer layer and of the projection, and one
layer's worth of KV cache. The embedding and the output head are shared and add nothing. The last
check can leave up to D speculative tokens in the cache.

Prefill: for an MTP layer's KV cache to cover the prompt, the layer has to process the prompt, so
prefill takes D more layers (plus projections). This goes into the prefill time and the time to
first token, not into the time per output token. `prefill_mtp_layers: false` models modules that
only ever see generated tokens: no extra prefill, a KV cache that holds the generated tokens only,
and guesses that attend over those tokens only.

Assumptions and limits, in the order they matter:

- **Expected values.** Acceptances are independent with fixed probabilities; decode time uses
  output / E rounds. The exact expected number of rounds is 0.35% to 0.96% higher at the evaluated
  lengths, because the last round overshoots (R10).
- **Every sequence of a batch advances at the average rate.** Each sequence accepts its own number
  of guesses, so the sequences of a batch drift apart. The reported time per output token is the
  average rate of a sequence, which is the throughput when a finished sequence is replaced at once.
  A fixed batch is done only when its slowest sequence is, and at the evaluated points that
  sequence needs 10% to 18% more rounds than output / E (R10).
- **A guess handles one token per sequence.** Keeping an MTP layer's KV cache complete for the
  tokens accepted in earlier rounds would add work to each guess; that is not modelled. For scale:
  one more layer pass per guess (two layers per module, R10) lowers the speedup by about 5%.
- **Output head rows.** The unmodified decode step prices the output-head multiply for one
  sequence's tokens whatever the batch (prefill prices all rows). With one token per sequence that
  is harmless up to a batch of about 128, where reading the head's weights dominates. A check has
  batch × (D + 1) rows, so MTP passes price every row. It lowers the batch-64 speedup by 1.3%
  (R10); `head_all_rows: false` switches it off. Normal decode keeps the unmodified pricing at
  every batch, also at the batches of 192 and 256 in R3.
- **Causality inside a check is ignored**: each of the q queries is priced against all keys, at most
  q − 1 too many out of about 2,000.
- MoE and MLA models run through the same code and are used in the validation, but the required
  evaluation and the case studies are on the dense MiMo-7B. MTP has not been validated on multi-GPU
  (tensor-parallel) hardware configs. Energy is not modelled for MTP beyond the simulator's
  existing convention, and the simulator's own `[kv-cache]` summary line still describes normal
  decode when MTP is on.

## Results in brief

Everything below is MiMo-7B on one A100 80 GB (`a100_80GB_1gpu.yaml`) unless stated.

**R1. Required evaluation** (prompt 2048, D = 3). Time is per sequence per output token.

| batch | output | p | normal decode | MTP | speedup | peak memory, normal -> MTP |
|---|---|---|---|---|---|---|
| 32 | 128 | 0.8 | 19.193 ms | 8.750 ms | 2.193x | 41.71 -> 43.64 GiB |
| 32 | 128 | 0.6 | 19.193 ms | 11.871 ms | 1.617x | 41.71 -> 43.64 GiB |
| 32 | 256 | 0.8 | 19.346 ms | 8.818 ms | 2.194x | 41.71 -> 43.64 GiB |
| 32 | 256 | 0.6 | 19.346 ms | 11.962 ms | 1.617x | 41.71 -> 43.64 GiB |
| 64 | 128 | 0.8 | 26.231 ms | 14.145 ms | 1.854x | 69.23 -> 71.91 GiB |
| 64 | 128 | 0.6 | 26.231 ms | 19.189 ms | 1.367x | 69.23 -> 71.91 GiB |
| 64 | 256 | 0.8 | 26.536 ms | 14.279 ms | 1.858x | 69.23 -> 71.91 GiB |
| 64 | 256 | 0.6 | 26.536 ms | 19.371 ms | 1.370x | 69.23 -> 71.91 GiB |

The speedup shrinks from batch 32 to batch 64 because the 4-position check costs 1.16x a normal
step at batch 32 and 1.43x at batch 64. A guess costs 1.20 ms and 1.42 ms. For the whole batch
that is 1,667 -> 3,657 tokens per second at batch 32 and 2,440 -> 4,525 at batch 64 (p = 0.8,
output 128).

The peak memory is the simulator's prefill peak, which holds the logits of every prompt token
(0.58 GiB per sequence) on top of the weights and the KV cache; MTP adds 1.9 and 2.7 GiB and both
batches fit. The decode peak is far lower: 23.8 -> 25.8 GiB at batch 32 and 33.3 -> 36.2 GiB at
batch 64 (output 128).

These are decode numbers. The MTP layers also read the prompt, so prefill grows from 3.82 s to
4.16 s at batch 32 and from 7.64 s to 8.31 s at batch 64. With a prompt of 2048 tokens most of a
request is prefill: prefill plus the decode of 128 tokens speeds up by 1.19x at batch 32 and 1.09x
at batch 64 (p = 0.8), and by 1.37x and 1.21x for 256 output tokens.

**R2. Validation.** DeepSeek-V3 uses one MTP module (technical report, arXiv:2412.19437, Section
4.2); Section 5.4.3 of the report gives 85% to 90% acceptance and 1.8x tokens per second. Modelling
DeepSeek-V3 with D = 1, we predict 1.81x to 1.87x for that acceptance range, 2.2% above 1.8x at the
middle of the range. The report does not state the hardware or batch of its measurement, so this
checks the cost structure of a round (it must cost only about 2% more than a normal step), not the
experiment itself. With a single guess that cost hardly depends on the batch, so this point does
not test the batch dependence behind R1 and R3 to R8. On size, the modelled MTP module holds 11.6B
parameters against the 14B of the model card on Hugging Face; the gap is close to one embedding
table plus one output head, which we count as shared.

**R3 to R5. Batch size: where the benefit shrinks, and why.**

![Speedup against batch size](project4/results/figures/batch_speedup.png)

At batch 1 the check costs 1.00x a normal step and the speedup at p = 0.8 is 2.37x. With a prompt
of 512 tokens the speedup is lowest at batch 192, where the check costs 1.94x: 1.41x (1.45x at
batch 256), and the acceptance needed to break even rises from 0.20 to 0.57. Throughput still
grows with the batch: at prompt 2048, normal decode gives 81 tokens per second at batch 1 and
2,440 at batch 64; MTP at p = 0.8 gives 192 and 4,525. With a prompt of 8192 tokens memory runs
out first: with three MTP modules 18 sequences are the most that fit in 80 GiB (by the prefill
peak described under R1), a check then has only 72 rows, and the speedup stays between 2.31x and
2.37x.

![What a normal step and a check are made of](project4/results/figures/anatomy_step_vs_check.png)

The reason is in what the four positions of a check share. The weights are read from memory once
per call: at batch 1 and 32 that read dominates the weight multiplies and extra rows are nearly
free (7.3 -> 8.9 ms at batch 32), but at batch 64 the 256 rows make them compute-bound and they
double (7.4 -> 15.3 ms). Each sequence's KV cache is also read once per call, so the attention part
grows with the batch but hardly with the positions (14.4 -> 16.6 ms at batch 64). That second share
is why a 4-position check never costs 4x.

**R6, R7. How many guesses.**

![Speedup against the number of guesses](project4/results/figures/depth_speedup.png)

The best D grows with the acceptance and shrinks with the batch. D was simulated from 1 to 16: at
batch 1 the best is 3, 4, 6 and 10 for p = 0.6, 0.7, 0.8 and 0.9; at batch 64 it is 2, 2, 4 and 5.
Beyond the best D the speedup falls again, and at batch 64 with p = 0.6 eight guesses are already
slower than normal decode (0.96x). At batch 32 and 64 the curves are not smooth, because the cost
of a check does not rise evenly with its number of rows. With MiMo-7B's published acceptance (about
90% for the first MTP layer, above 75% for the third; arXiv:2505.07608, Section 2.2) the model
predicts 2.5x to 2.7x at batch 1 and 1.9x to 2.1x at batch 64 for three guesses.

**R8. Hardware.**

![Speedup by hardware](project4/results/figures/hardware_speedup.png)

MTP turns spare compute into tokens while the GPU waits on memory. Giving the A100 4x the memory
bandwidth makes normal decode faster (26.2 -> 14.6 ms per token at batch 64) and MTP less useful
(1.85x -> 1.46x). Giving it 2x the compute leaves normal decode unchanged and raises the MTP
speedup to 2.14x. The H100, which gains more compute than bandwidth over the A100, reaches 2.10x.

**R9.** At prompt 2048 the largest batch that fits in 80 GiB drops from 76 to 73 with three MTP
modules.

**R10.** If the output head is priced the way the unmodified decode step prices it, the speedup
changes by +0.2% (batch 32) and +1.3% (batch 64). Modules that never read the prompt save 0.34 s
of prefill and 0.75 GiB at batch 32; their guesses attend over the generated tokens only, which
raises the speedup by 2.1% (batch 32) and 2.6% (batch 64). Two transformer layers per module lower
the speedup by about 5%. In a fixed batch of 32 or 64 sequences, the slowest one needs 10% to 18%
more rounds than the average the model uses.

## Checks

`pytest -q` runs the upstream tests plus `tests/test_mtp.py`: input validation, the round
arithmetic (checked against a simulation of the acceptance process), the shapes for q tokens per
call, the round model end to end, and the memory formula against hand-counted parameters. One test
checks that `guesses: 0` gives exactly the numbers of normal decode.

Not part of the reproduction, and not needed for it: `python project4/regress.py` runs the shipped
configs through the code as it was before this project and through this code with MTP off, and
reports any difference in the output. Its 24 cases are byte-identical.

## What was changed

| File | Change |
|---|---|
| `mtp.py` (new) | Everything specific to MTP: inputs, tokens per round, the price of a guess, prefill overhead, extra memory, the printed summary. Its docstring defines the model. |
| `llm_util.py` | `autoregressive_decoder_gemm`: the literal 1 token per call becomes `query_tokens`. Memory-only path: decode memory for q tokens. |
| `inference_timing.py` | Decode step for q tokens; output-head rows; MTP prefill overhead; decode memory for the check; time to first token; the MTP summary. |
| `simulate_inference_graph.py` | `_build_mtp_decode_graph`: prices normal step, check and guess at each sampled position and combines them into a round. |
| `memory_estimation.py` | Weights and KV cache of the MTP modules. |
| `run_perf.py` | Writes the MTP summary into `LLM_inference_results.txt` when MTP is on. |
| `configs/model-config/course_project/mimo_7b_mtp_inf.yaml` (new) | Example MTP config. The shipped model and hardware configs are not edited. |
| `tests/test_mtp.py` (new) | Tests for all of the above. |
| `project4/` (new) | `required_eval.py`, `validation.py`, `case_studies.py`, `plots.py`, `common.py`, `run_case.py`, the generated `results/`, and the optional check `regress.py`. |
| `reproduce.py` (new) | One-shot reproduction. |
| `requirements.txt` | Adds matplotlib for the figures. |

---

# RAPID-LLM (course branch)

RAPID-LLM estimates how long a large language model takes to run on given hardware, and how much
GPU memory it needs. It does not run the model. It turns the model shape (layers, hidden size,
heads, experts) into matrix multiplications and other operations, prices each one from the GPU's
compute rate and memory bandwidth, adds communication time when several GPUs work together, and
adds everything up.

This course branch runs on the analytical backend. This file covers setup, running a config and
how RAPID-LLM prices a decode step. For the course projects, read
[COURSE_README.md](COURSE_README.md): the helpers we added and where to start in the code.

## Setup (Python 3.12)

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt pytest
pytest -q                           # should pass
```

## Running one config

```bash
python run_perf.py --hardware_config configs/hardware-config/course_project/a100_80GB_1gpu.yaml \
                   --model_config configs/model-config/course_project/Llama3.1-8B_inf.yaml
```

Results go to `output/LLM/`: `LLM_inference_results.txt` repeats the summary, and
`memory-summary/memory_capacity_comparison.txt` gives the prefill, decode and maximum peak memory
per GPU. The lines that matter on screen:

```
[decode] sample step 0: seq_len=1025, time=0.0121s
[decode] sample step 1023: seq_len=2048, time=0.0122s
[prefill] time: 0.0661s, [decode] time: 12.4618s, [total] time: 12.5279s
[kv-cache] prefill_store=0.1 GiB, decode_store=0.1 GiB, decode_fetch=192.0 GiB
LLM time to first token: 0.08s
Aggregate decode throughput tok/s (batch=1, replica_count=1): start=82.40, mid(token 512)=82.17, end=81.94
```

- `sample step`: one decode step (one new token for every sequence) at that context length.
- `prefill` processes the prompt once; `decode` generates all output tokens; time to first token
  is prefill plus the first decode step.
- `kv-cache`: key/value bytes written in prefill and decode and read in decode. `tok/s`: tokens
  per second over the whole batch at the start, middle and end of decoding.

## Configs

Put all your settings in the model config. The hardware configs are shared: do not edit them.

`configs/model-config/course_project/` holds the four project models, and
`configs/hardware-config/course_project/` the GPUs used in the course.

| Model config | What it is |
|---|---|
| `course_project/qwen3_30b_a3b_inf.yaml` | Qwen3-30B-A3B, mixture of experts (Project 1) |
| `course_project/gemma_3_4b_inf.yaml` | Gemma 3 4B text model with sliding window (Project 2) |
| `course_project/Llama3.1-8B_inf.yaml` | Llama-3.1-8B, dense (Project 3) |
| `course_project/mimo_7b_inf.yaml` | MiMo-7B base model, dense (Project 4) |
| `Llama3.1-70B_inf.yaml`, `Llama3.1-405B_inf.yaml` | larger dense Llama models |
| `DeepSeekV3_inf.yaml`, `GLM4.7_358B_inf.yaml` | large mixture-of-experts models |
| `minicpm3_4b_inf.yaml` | a small dense model with MLA attention |

| Hardware config | What it is |
|---|---|
| `course_project/a100_80GB_1gpu.yaml` | one A100 80 GB (all project evaluations) |
| `course_project/a100_80GB.yaml` | two A100 80 GB, tensor parallel (tp: 2) |
| `course_project/H100_SXM5_80GB.yaml` | one H100 SXM5 80 GB |
| `waferscale_20v100_80hbm.yaml` | 20 V100-class GPUs in one node, tensor parallel |

The Gemma file is refused until Project 2 is done; delete its `window:` block to run it as a dense
model. Units: in the YAML files `GB` means 2^30 bytes (as a bandwidth, 2^30 bytes per second);
latencies are in seconds.

## Changing the inputs

In the model YAML, under `model_param`: `global_batch_size` is the number of sequences served
together (B), `decode_len` the decode (output) tokens per sequence, and `seq_len` the prefill plus
decode tokens; to change only the output length, change both by the same amount. Under
`inference_param`, `sample_every: -1` (the default) prices only the first and last decode step;
`sample_every: N` also prices every Nth step.

Your own inputs (link bandwidth and latency, window size, block size, number of guesses, and so
on) go in a `project_param:` block in the model YAML; see H1 in [COURSE_README.md](COURSE_README.md).

## How a decode step is priced

1. `TimeCalculationLLMInference.calc_total_inference_time` (inference_timing.py) runs prefill
   and peak memory in `calc_time`, then decode in `calc_decode_time`, which hands over to
   `DecodeGraph.build_decode_graph` (simulate_inference_graph.py).
2. `build_decode_graph` picks the sampled steps (`_generate_sample_points`; by default only the
   first and last step), computes the GEMM shapes for the current context length
   (`llm_util.process_decode_gemm_shapes`, which calls `autoregressive_decoder_gemm`) and calls
   `_execute_decode_step`.
3. `_execute_decode_step` makes a fresh timing object and calls `prepare_decode_graphs`
   (inference_timing.py).
4. `prepare_decode_graphs` calls `_build_decode_transformer_results` for a dense layer and, for
   MoE models, an MoE layer. Each call returns a table of operations (`qkv_proj`, `attention`,
   `ffn1`, ...) and a `node_breakdown` holding the per-layer time `transformer_time_f` and the
   output-head time `linear_softmax_f`.
5. `_prepare_execution_graphs` (train_timing.py) turns these into a graph of layers
   (simulate_train_graph.py), and `LLMExecutionDispatcher.run` (llm_execution.py) returns the
   step time.
6. `_integrate_decode_samples` joins the sampled steps with straight lines (trapezoid rule) to
   get the total decode time.

Peak memory: `calc_time` calls `MemoryEstimator.build_memory_data` (memory_estimation.py) for
weights, KV cache and activations, then `simulate_peak`, which replays the layer graph
(simulate_train_graph.py). Going over the GPU's memory prints a warning; it does not stop the run.
