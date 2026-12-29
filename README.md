# Sequential Functional Structured Tucker Compression

Code for [Sequential Functional Structured Tucker Compression for Large Language Model
Attentions](https://arxiv.org/abs/2610.00717).

FTC compresses the attention projections of a language model without training. For
each layer it

1. stacks Q, K and V into one tensor with a slot per head, which works for
   multi-head and grouped-query attention alike;
2. whitens it with the input statistics of the partly compressed model, so that
   errors are measured on activations instead of weights;
3. factors it into two shared bases and a sparse core, with ranks and core size
   chosen by an energy-based allocator;
4. compresses W_O separately, fitted to the output of the dense model.

Compressed layers feed the next ones, so later layers adapt to earlier errors.

## Install

```bash
pip install -r requirements.txt
export HF_HOME=/path/to/cache     # optional
```

You need one GPU. Use 40 GB for the 7-8B models. Mistral-7B-v0.3 is gated on
Hugging Face.

## Run

```bash
python compress.py --method ftc --model llama3 --ratio 0.2 --save
python eval_tasks.py --model llama3 --weights outputs/ftc_llama3_0.2.pt
```

`--ratio` is the fraction of attention parameters to keep. Results go to `outputs/`.

| `--model` | checkpoint |
|---|---|
| `gptj`, `llama2` | GPT-J-6B, Llama-2-13B (multi-head) |
| `mistral`, `llama3`, `qwen`, `qwen3` | Mistral-7B-v0.3, Llama-3-8B, Qwen2.5-7B, Qwen3-8B-Base (grouped-query) |
| `qwen32` | Qwen3-32B; add `--offload` |

| `--method` | |
|---|---|
| `ftc` | the method above |
| `seq-svd` | FTC with one SVD per matrix instead of the joint tensor |
| `enh-lestd` | LeSTD extended to grouped-query attention |
| `tllm-gen` | TensorLLM-style shared bases with a dense core |
| `lestd` | original LeSTD, multi-head models only |
| `svd-llm`, `basis`, `mpifa` | SVD-LLM, Basis Sharing, MPIFA |
| `dense` | the uncompressed model |

```bash
bash scripts/run_model.sh llama3        # all methods, all ratios
bash scripts/run_ablations.sh llama3    # FTC components
python compress.py --help               # every setting
```

## Settings

- **Layout.** By default FTC fits each layer twice, once with K/V heads stored once
  and once with K/V heads repeated to match Q, and keeps the fit with the lower
  whitened error. `--layout head-concat` fixes the first.
- **Budget.** FTC counts the index of its sparse core. `enh-lestd` and `--core 2:4`
  count values only; `--charge-index` turns counting on for `enh-lestd`.
  `ratio_values` in the output counts values only for every method.
- **Calibration.** FTC, Seq-SVD, SVD-LLM, Basis Sharing and the MPIFA initialisation use
  256 WikiText-2 windows of 2048 tokens. `enh-lestd`, `tllm-gen` and the MPIFA
  reconstruction use 128. `--windows`, `--mpifa-windows` and `--corpus c4` change this.
- **LeSTD and TensorLLM variants.** `enh-lestd` and `tllm-gen` fit Q/K/V in weight space
  without data. Their W_O uses the same calibrated fit as FTC, with `--mu 0.1` and no
  anchoring. `enh-lestd` defaults to `--alpha 0.02`; the paper's runs on the 7-8B
  grouped-query models at ratios of 0.4 and above used `--alpha 0.05`.
- **Native LeSTD ranks.** Set `--r1` and `--r2`; the default is full rank, which suits
  ratios of 0.6 and above.

## Code

| file | contents |
|---|---|
| `ftc/compress.py` | head tensor, allocator, per-layer fit, sequential pipeline |
| `ftc/tucker.py` | HOOI, core pruning and refitting, 2:4 core, basis rotation |
| `ftc/metric.py` | Gram matrices, whitening, dense-output target |
| `ftc/baselines.py`, `ftc/lestd.py` | baselines |
| `ftc/data.py`, `ftc/tasks.py` | perplexity and downstream evaluation |

`python -m pytest tests` runs every method on a tiny random model without a GPU.

## Citation

```bibtex
@article{chen2026ftc,
  title   = {Sequential Functional Structured Tucker Compression for Large Language Model Attentions},
  author  = {Chen, Jiangfeng and Wang, Xinyu and Yan, Tianshuo and Wu, Hanwei and Chang, Xiao-Wen and Zhang, Yang and Ding, Lei},
  journal = {arXiv preprint arXiv:2610.00717},
  year    = {2026}
}
```
