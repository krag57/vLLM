# vLLM and LLM Optimization Exploration

This repository documents an end-to-end experiment with a small language model:

1. Quantize `Qwen3-0.6B` with GPTQ.
2. Serve the model through vLLM.
3. Measure serving latency and throughput.
4. Evaluate answer quality and compare the quantized model with the base model.

The recorded environment is macOS on Apple Silicon (`macOS-26.6.2-arm64-arm-64bit`) with Python 3.12. The repository also includes Linux CPU serving commands for the laptop or VM setup described in [`notes.txt`](notes.txt).

## What I explored

| Area | Notebook | Result |
|---|---|---|
| Model quantization | [`01_llm_compressor.ipynb`](01_llm_compressor.ipynb) | Created a W4A16 GPTQ model with `llm-compressor` |
| vLLM serving | [`02_vLLM.ipynb`](02_vLLM.ipynb) | Connected to an OpenAI-compatible local server and examined Prometheus metrics |
| Serving performance | [`03_eval_vllm.ipynb`](03_eval_vllm.ipynb) | Ran GuideLLM against 10 synchronous requests |
| Model quality | [`03_eval_vllm.ipynb`](03_eval_vllm.ipynb) | Ran a small 20-example HellaSwag evaluation |

### Quantization

The first notebook uses GPTQ to convert the model weights to `W4A16`:

- Base model: `./models/Qwen3-0.6B`
- Quantized model: `./models/Qwen3-0.6B-W8A16-GPTQ`
- Quantizer: `llm-compressor`
- Calibration dataset: WikiText-2
- Calibration samples: 64
- Maximum calibration sequence length: 512
- Pipeline: basic
- Output dtype: bfloat16

The output directory keeps the name `W8A16-GPTQ` from an earlier experiment. Its [`recipe.yaml`](models/Qwen3-0.6B-W8A16-GPTQ/recipe.yaml) confirms that the saved model uses the active `W4A16` GPTQ scheme.

The quantized directory is approximately 524 MB, compared with approximately 1.4 GB for the original model directory. This is roughly a 64% disk-size reduction.

The notebook also compares perplexity and generates text from both models using the same prompt.

### vLLM serving

The notebook connects to vLLM at `http://localhost:8000` and queries:

- `/v1/models`
- `/v1/chat/completions`
- `/metrics`

It explores continuous batching, request metrics, KV cache usage, and prefix caching. With five repeated questions and the same system prompt, the prefix-cache query counter increased, confirming that vLLM checked the cached KV blocks for reuse.

Saved runtime snapshots are available in:

- [`outputs/metrics_snapshot.json`](outputs/metrics_snapshot.json)
- [`outputs/benchmarks.json`](outputs/benchmarks.json)

### Performance benchmark

GuideLLM was run with 10 synchronous requests, 32 prompt tokens, and 16 output tokens per request.

| Metric | Mean | p50 | p95 |
|---|---:|---:|---:|
| Time to first token | 84.36 ms | 27.43 ms | 543.78 ms |
| Inter-token latency | 12.25 ms | 11.83 ms | 15.21 ms |
| End-to-end latency | 268.24 ms | 204.13 ms | 732.28 ms |
| Throughput | 3.72 requests/s | - | - |
| Output throughput | 59.48 tokens/s | - | - |

This run is intentionally small and should be treated as a laptop smoke benchmark, not a production capacity result.

### Quality evaluation

A limited HellaSwag evaluation was run through the vLLM OpenAI-compatible completions endpoint:

- Task: `hellaswag`
- Examples: 20
- Accuracy: 30%
- Normalized accuracy: 30%

Published W4A16 data for the same model family shows approximately 95.8% recovery on the OpenLLM v1 average, with some variation by benchmark. Performance and quality are therefore separate decisions; the important comparison is between the model's accuracy on the tasks that matter and the deployment's latency and throughput.

## Laptop and environment changes

These are the practical adjustments made while adapting the notebooks and setup to a laptop environment.

### Native macOS terminal setup

For an isolated Apple Silicon environment, install vLLM Metal and serve Qwen3 locally:

```bash
## on terminal

# Keep it isolated in a virtual environment. The stable installer is selected below.
curl -fsSL https://raw.githubusercontent.com/vllm-project/vllm-metal/main/install.sh | bash -s -- --stable
source /Users/ramesh/.venv-vllm-metal/bin/activate

vllm serve Qwen/Qwen3-0.6B --gpu-memory-utilization 0.5 --dtype=bfloat16 --max-model-len 4096
```

This macOS route uses the Metal-specific vLLM installation and limits GPU memory utilization to 50%. It is separate from the Linux CPU wheel documented in `notes.txt`.

### 1. Forced CPU-safe model loading for quantization

The notebook leaves `device_map="cpu"` disabled and loads the base and quantized models normally with `torch_dtype="bfloat16"`. CPU and sequential offloading options in `oneshot` are commented out. This avoids laptop memory and accelerator assumptions that are not present in every environment.

The full quantization run was left in a `#skip this, this is the full run` block. The executable run reuses the quantized model when `models/Qwen3-0.6B-W8A16-GPTQ` already exists instead of automatically repeating a costly calibration.

### 2. Reduced the experiment to laptop-safe workloads

- Calibration: 64 samples instead of a large dataset run.
- Calibration length: 512 tokens.
- GuideLLM: 10 requests.
- HellaSwag: 20 examples.
- Synthetic benchmark: 32 prompt-token and 16 output-token requests.

These limits make the notebooks suitable for interactive testing. Larger workloads can be used after checking memory and desired latency.

### 3. Disabled thinking mode for stable notebook responses

Chat completion requests pass:

```python
extra_body={"chat_template_kwargs": {"enable_thinking": False}}
```

This keeps responses predictable and is especially useful for short benchmark and demonstration prompts.

### 4. Used explicit local endpoints

The notebooks use `http://localhost:8000` consistently for:

- vLLM model discovery
- Chat completions
- Completions used by `lm_eval`
- Prometheus metrics

The benchmark subprocess uses the same model ID and endpoint returned from `/v1/models`.

### 5. Saved outputs beside the repository

The notebooks create and update:

- `outputs/benchmarks.json`
- `outputs/metrics_snapshot.json`

Output directories are created programmatically before metrics or benchmark results are written.

### 6. Added a Linux CPU serving route

[`notes.txt`](notes.txt) contains a CPU-oriented vLLM setup using Python 3.12 and `uv`:

- Python virtual environment: `~/vllm-env`
- vLLM CPU wheel, version 0.18.0
- Intel OpenMP library and TCMalloc preloading
- 1 GB CPU KV-cache space
- bfloat16 serving
- 4096-token maximum model length

The wheel and Linux library names in `notes.txt` are not native macOS installation commands. They describe the Linux CPU laptop/VM path used by this exploration.

## Repository layout

```text
01_llm_compressor.ipynb         Quantization experiment
02_vLLM.ipynb                   vLLM serving and metrics experiment
03_eval_vllm.ipynb              GuideLLM and lm_eval benchmark
models/                         Base and quantized model files
outputs/                        Benchmark and metrics results
notes.txt                       Linux CPU vLLM setup commands
requirements.txt                Python dependencies
sources.pdf                     Reference material
```

## Setup

Create a Python environment and install the project dependencies:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Then start Jupyter or open the notebooks in VS Code.

For the Linux CPU vLLM setup, follow [`notes.txt`](notes.txt). Before running the serving notebooks, start vLLM on port 8000 and confirm that the server is reachable:

```bash
curl http://localhost:8000/v1/models
```

## Reproduce the experiments

Run the notebooks in order:

1. [`01_llm_compressor.ipynb`](01_llm_compressor.ipynb) — quantize and compare the model.
2. [`02_vLLM.ipynb`](02_vLLM.ipynb) — start or connect to vLLM and inspect metrics.
3. [`03_eval_vllm.ipynb`](03_eval_vllm.ipynb) — benchmark and evaluate the running server.

The quantized model can take significant disk space and calibration time even though it is smaller than the base model. The benchmark and quality results are both recorded snapshots and may vary with laptop hardware, server configuration, and software versions.

## Dependencies

The Python dependencies are listed in [`requirements.txt`](requirements.txt):

- `transformers`
- `llmcompressor`
- `compressed-tensors`
- `datasets`
- `torch`
- `openai`
- `guidellm`
- `lm_eval`
- `requests`
