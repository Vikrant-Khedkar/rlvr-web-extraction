# RLVR for structured web extraction

This repo trains SmolLM3-3B (LoRA) to extract schema fields from raw web pages as JSON, using a programmatic verifier as the reward. Four training methods are compared on SWDE: SFT, DPO (APO-zero), GRPO, and SFT→GRPO, each with 3 seeds. The test set is 8 websites never seen during training and was run once.

Full write-up: [docs/report.pdf](docs/report.pdf).

## Results: test set (1,984 pages, 8 unseen sites)

**Strict** means a field scores 0 unless it is a list of strings, which is the output format the prompt asks for.

| Method | Strict, seeds 0 / 1 / 2 | Strict mean | Lenient mean |
|---|---|---|---|
| Base SmolLM3-3B | — | 0.698 | 0.700 |
| DPO (APO-zero) | 0.850 / 0.835 / 0.807 | 0.831 | 0.869 |
| SFT | 0.898 / 0.884 / 0.894 | 0.892 | 0.892 |
| GRPO, lenient reward | 0.002 / 0.000 / 0.020 | 0.007 | 0.919 |
| SFT→GRPO, lenient reward | 0.866 / 0.004 / 0.938 | 0.603 | 0.916 |
| GRPO, strict reward | 0.912 / 0.000 / 0.885 | 0.599 | 0.599 |
| **SFT→GRPO, strict reward** | **0.893 / 0.920 / 0.944** | **0.919** | **0.919** |

What the table shows:
- **Lenient reward gets hacked.** The lenient grader quietly wraps bare strings into lists. GRPO learned to drop the required list format on all 3 seeds: high reward, broken output.
- **Strict reward has a cliff.** It closes the hack, but one GRPO seed trained from the base model collapsed. All 8 samples in a group scored 0, so the advantage was 0, so the gradient was 0. There is no KL term (β=0), so nothing pulled it back.
- **SFT→GRPO with the strict reward avoids both.** All 3 seeds hit 100% format compliance, and it is the best strict mean.
  - Against SFT: +0.027, 95% CI [−0.011, +0.073] (a tie).
  - Against DPO: +0.088, 95% CI [+0.013, +0.214].
  - Both CIs come from a paired bootstrap that resamples websites.

## Layout

| Path | Purpose |
|---|---|
| `data.py` | Builds train/val/test JSONL from `tasksource/swde`, split by website (64 / 8 / 8 sites) |
| `grader.py`, `grader_idf.json`, `test_grader.py` | Verifier v3/v4: typed fields, ordered number matching, IDF-weighted tokens, strict mode. 47 tests |
| `eval.py` | Greedy vLLM evaluation, rejection sampling, GRPO premise probe |
| `train_sft.py`, `train_dpo.py`, `train_grpo.py` | TRL trainers (LoRA r32/α64). GRPO logs every rollout and has kill switches |
| `build_pairs.py` | DPO pairs: best vs worst of 8 samples per page |
| `score_test.py`, `site_ci.py`, `format_check.py` | Test scoring (lenient and strict), site-level paired bootstrap, format-compliance check |
| `modal_app.py` | Modal H100 runner for training, eval, test evals, and release (merge + verify) |
| `launch.py`, `preflight.py`, `setup_check.py` | Colab launcher with cost cap, plus the pre-GPU sanity gate |
| `hub/swde_extraction/` | `verifiers` environment (Prime Intellect Hub format) |
| `configs/` | Every training config used |
| `decisions.tsv` | Every decision, with its reason and evidence |
| `results/**/metrics*.json` | Aggregate metrics from the runs |

## Reproduce

```bash
uv pip install "trl>=1.19" peft vllm datasets modal pytest
python data.py --out data
pytest -q test_grader.py
modal run modal_app.py --script train_sft.py --config sft_v1.json --seeds 0,1,2 --prefix sft
modal run modal_app.py --script train_grpo.py --config full_grpo_v4strict.json --seeds 0,1,2 --prefix sftgrpo4 --init "sft_s{seed}/train_s{seed}/final_adapter"
modal run modal_app.py::tests --names base,sft_s0,sftgrpo4_s2
```

To run the Hub environment, first copy the data in:

```bash
mkdir -p hub/swde_extraction/swde_extraction/data
for s in train val test; do gzip -c data/$s.jsonl > hub/swde_extraction/swde_extraction/data/$s.jsonl.gz; done
```

See [hub/swde_extraction/README.md](hub/swde_extraction/README.md) for usage.

## Data

SWDE comes from Hao et al., *From One Tree to a Forest: a Unified Solution for Structured Web Data Extraction*, SIGIR 2011. Data is not included in this repo; `data.py` downloads it.
