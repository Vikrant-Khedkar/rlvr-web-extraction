# swde-extraction

Schema-guided field extraction from real web pages. The model gets a page's visible text and a list of fields (`author, title, isbn_13, ...`) and must return a JSON object mapping each field to a list of strings copied from the page.

- **Data:** SWDE (via [`tasksource/swde`](https://huggingface.co/datasets/tasksource/swde)), 8 verticals (auto, book, camera, job, movie, nbaplayer, restaurant, university), 80 sites. Splits are **by site**, so val and test pages come from websites never seen in training.
  - train: 4,000 pages (64 sites)
  - val: 400 pages (8 sites)
  - test: 1,984 pages (8 sites)
- **Format:** single turn, no tools.
- **Reward:** per-field token F1 (IDF-weighted, numbers must match exactly), averaged over the schema, with a small penalty for extra keys. Fully deterministic; no judge model.

## Usage

```bash
prime env install swde-extraction
```

Evaluate a model served by any OpenAI-compatible endpoint (e.g. `vllm serve`). The task runs no code, so a local subprocess runtime is enough:

```bash
vf-run swde-extraction -m <model> -n 400 \
  --client.base-url http://localhost:8000/v1 \
  --env.agent.runtime.type subprocess \
  --env.agent.sampling.temperature 0 --env.agent.sampling.max-tokens 512
```

The env ships its own harness: a single chat turn with no tools. For SmolLM3, serve with `--default-chat-template-kwargs '{"enable_thinking": false}'` to match the reported numbers.

Config (`SWDEConfig`):

| Field | Default | Meaning |
|---|---|---|
| `split` | `val` | `train`, `val` or `test` |
| `strict` | `true` | a field scores 0 unless its value is a list of strings |
| `verticals` | all | restrict to some verticals |

The reward is `extraction`. Metrics: `exact` (normalized exact match) and `format_ok` (share of fields with a well-typed value).

## Why `strict=true` is the default: a reward hack this env closes

The prompt asks for lists, but a lenient grader wraps a bare string into a one-element list, so `"price": "$54.99"` scores the same as `"price": ["$54.99"]`. GRPO finds this out:

| SmolLM3-3B + LoRA, val, seed 0 | lenient reward | strict reward | strict format |
|---|---|---|---|
| base | 0.686 | | 0.904 |
| SFT (rejection-sampled) | 0.952 | 0.944 | 0.992 |
| GRPO, lenient reward | 0.928 | **0.001** | **0.001** |

Under the lenient reward, most GRPO prompt groups have zero reward variance. The output format is then free to random-walk, and across seeds it drifted from lists to bare strings at different points: 3 of 3 GRPO seeds and 1 of 3 SFT→GRPO seeds ended almost entirely on strings. On msn's auto pages, which split a combined fuel-economy string into separate gold values, the bare-string habit costs real reward, so seed-to-seed spread looked like noise when it was format drift. `strict=true` makes format part of the reward: trained on it, GRPO reached 100% list format by step ~40 (but see the collapse below).

Train with `strict=true`. Use `strict=false` only to reproduce the hack.

## Baselines (SmolLM3-3B + LoRA r32, 3 seeds each, test split, `strict=true`)

| Method | Per seed | Mean |
|---|---|---|
| Base, no training | — | 0.698 |
| DPO (APO-zero) | 0.850 / 0.835 / 0.807 | 0.831 |
| SFT (rejection-sampled) | 0.898 / 0.884 / 0.894 | 0.892 |
| GRPO, trained with `strict=false` | 0.002 / 0.000 / 0.020 | 0.007 |
| GRPO, trained with `strict=true` | 0.912 / 0.000 / 0.885 | 0.599 |
| **SFT → GRPO, trained with `strict=true`** | **0.893 / 0.920 / 0.944** | **0.919** |

GRPO used TRL 1.19 (DAPO loss, β=0, 8 generations, 200 steps). The 0.000 seed under `strict=true` is a training collapse: once every sample in a group scores 0 there is no gradient to recover, and with no KL anchor the run never comes back. Starting GRPO from the SFT checkpoint avoided both the format hack and the collapse on all 3 seeds.
