# Scalable Merging of Specialized Agents into a Generalist LLM: RAM-SVD


## Requirements

You can either install the dependencies manually or create the provided conda environment.

### Option 1: Conda

```bash
conda env create -f environment.yml
conda activate ram-svd
```

The provided `environment.yml` is CPU-first so it stays lightweight. If you later want a GPU-specific environment, keep the same Python package set and swap in the matching CUDA-enabled `pytorch` build for your machine.

### Option 2: Pip

```bash
pip install torch transformers safetensors accelerate sentencepiece protobuf
```
## Run RAM Merging

To execute the **RAM+** merging strategy, run the following command. This will merge the default coding, tool-use, and memory agents into the base model.

```bash
python ram-main.py \
    --merge_mode "arm-r-v2" \
    --rescale_factor 1.2 \
    --threshold 1e-5 \
    --output_dir "./MergedModel"
```
To execute the **RAM** merging strategy, set rescale_factor=1.0.

```bash
python ram-main.py \
    --merge_mode "arm-r-v2" \
    --rescale_factor 1.0 \
    --threshold 1e-5 \
    --output_dir "./MergedModel"
```

To execute the new **ARM-SVD** strategy, run:

```bash
python ram-main.py \
    --merge_mode "arm-svd" \
    --svd_energy 0.95 \
    --svd_max_rank 8 \
    --subspace_sim_threshold 0.85 \
    --private_scale 0.5 \
    --output_dir "./MergedModel"
```

## Evaluation

We evaluate RAM across three distinct agentic domains: **Tool Using**, **Coding**, and **Memory**. To reproduce the results, please refer to the respective repositories linked below for environment setup and evaluation scripts.

### 1. Tool Using
We utilize the **Berkeley Function Call Leaderboard (BFCL)** to assess tool-use capabilities.
- **Benchmark & Setup:** [Berkeley Function Call Leaderboard](https://github.com/ShishirPatil/gorilla/blob/main/berkeley-function-call-leaderboard/README.md#installation--setup)

### 2. Coding
We employ **CURE** to evaluate code generation and reasoning performance.
- **Benchmark & Setup:** [CURE Repository](https://github.com/Gen-Verse/CURE?tab=readme-ov-file)

### 3. Memory
We use **MemAgent** to test long-context retention and retrieval capabilities.
- **Benchmark & Setup:** [MemAgent Repository](https://github.com/BytedTsinghua-SIA/MemAgent)

For cluster-side orchestration, see `eval.slurm`. It can:
- optionally build full `RAM`, `RAM+`, and shortlisted `ARM-SVD` checkpoints before evaluation
- register the base model, three specialist RL agents, and merged candidates in one run
- dispatch them to README-aligned benchmark slots (`BFCL`, `CURE`, `MemAgent`) via configurable command templates

`eval.slurm` expects the benchmark entry commands to be provided through environment variables such as `BFCL_CMD_TEMPLATE`, `CURE_CMD_TEMPLATE`, and `MEMAGENT_CMD_TEMPLATE`, because each external benchmark repository has its own setup and invocation pattern.

## Overview of RAM

<img src="intro.png" width="150%" alt="RAM Framework">
