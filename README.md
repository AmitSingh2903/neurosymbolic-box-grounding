# Neurosymbolic box grounding

Can low-dimensional box embeddings keep incompatible concepts separate while preserving subclass relations? Can the same geometry correct a language model's answers?

On a synthetic geography and policy benchmark, adding a disjointness penalty separated **32 of 32 disjoint pairs** at every tested dimension. The containment-only baseline separated none. In a live evaluation of 25 questions, the 32-dimensional guardrail raised Mistral's accuracy from **68% to 96%**.

This experiment explores the question of restricted dimensionality raised by [Leemhuis and Kutz (NeSy 2025)](https://openreview.net/pdf/4ac19cab5e623f78d23f1426a6c81e40d37bf845.pdf).

## Results

### Geometric audit

The [audit CSV](results/metrics_table.csv) reports the percentage of satisfied relations for 87 direct subclass rules, 32 disjoint pairs and 20 held-out multi-hop implications. Both modes started from identical boxes at each dimension.

| Dimensions | Training mode | Containment consistency | Disjoint faithfulness | Held-out multi-hop accuracy |
| ---: | :--- | ---: | ---: | ---: |
| 8 | Baseline | 100.00% | 0.00% | 100.00% |
| 8 | Debiased | 100.00% | 100.00% | 100.00% |
| 16 | Baseline | 100.00% | 0.00% | 100.00% |
| 16 | Debiased | 100.00% | 100.00% | 100.00% |
| 32 | Baseline | 100.00% | 0.00% | 100.00% |
| 32 | Debiased | 96.55% | 100.00% | 100.00% |
| 64 | Baseline | 100.00% | 0.00% | 100.00% |
| 64 | Debiased | 100.00% | 100.00% | 100.00% |

![Baseline and debiased box embeddings across 8, 16, 32 and 64 dimensions. Both modes satisfy all held-out implications. Only the debiased models separate the disjoint pairs.](results/dimension_comparison.png)

### Live Mistral benchmark

LM Studio served `mistralai/mistral-7b-instruct-v0.3` at temperature 0. Each question included the same rule set. The 25 yes/no questions covered 5 direct inclusions, 8 held-out multi-hop implications and 12 disjoint pairs.

| Measure | Live result |
| :--- | ---: |
| Raw Mistral accuracy | 68% (17/25) |
| Box-guarded accuracy | 96% (24/25) |
| Accuracy improvement | **+28 percentage points** |
| Detected contradictions corrected | 7/7 |
| Invalid yes/no responses | 1/25 |

For example, Mistral answered **Yes** when asked whether every mountain is a valley. The benchmark declares the two classes disjoint. Their boxes were separated, so the guard changed the answer to **No**.

## Method

1. **Benchmark.** The [taxonomy](data/rules.json) defines 85 nonempty classes. The [tests](tests/test_logic.py) check that the hierarchy is acyclic, that no class inherits disjoint ancestors and that every held-out inclusion follows from at least two training edges.
2. **Training.** The [PyTorch model](src/model.py) assigns each class a closed box with upper corner `z_min + softplus(raw_delta) + 1e-4`. The baseline penalizes child boundaries outside the parent. The debiased model adds a penalty of `max(0, 0.05 - gap)` per disjoint pair, where `gap` is the largest signed separation across axes and directions. Each loss is averaged over its own pairs.
3. **Audit.** The [geometric checks](src/audit.py) require containment on every axis, allowing equal boundaries. Disjointness requires a strictly positive gap on at least one axis. Touching boxes intersect. The audit uses no training margin.
4. **Guardrail.** The [guard](src/llm_guard.py) uses the debiased 32-dimensional checkpoint. Containment supports Yes and separation supports No. A conflicting answer triggers `CAUGHT_BY_SYMBOLIC_BOX` and is replaced. For partial overlap the guard keeps the original answer. Benchmark labels score both outputs independently.

## Limitations

- **Single seed.** This run used seed 42. Multi-seed runs are needed to estimate variability and assess whether any differences persist across dimensions.
- **Containment trade-off.** At d=32 the debiased model missed 3 of 87 direct rules, yielding 96.55% containment. All 20 held-out implications still passed. These checks cover selected consequences of known rules and cannot establish full logical faithfulness.
- **Response format.** One response (1/25) failed the yes/no format check and counted as incorrect in both scores. A follow-up experiment should test constrained decoding on the same prompts.

## Reproduce the experiment

Use an activated Python 3.10 environment from the repository root. The reported run used Python 3.10.11 and PyTorch 2.7.1 on CPU for box training.

```sh
pip install -r requirements.txt
pytest
python src/train.py
python src/audit.py
```

The [training script](src/train.py) uses full-batch Adam, a cosine learning rate schedule and one CPU thread. Defaults are `--seed 42 --epochs 600 --lr 0.03 --lambda 1`. Training stops early at zero loss. Save a copy of `results/` before rerunning, as training and auditing replace the eight checkpoints, CSV and chart.

For the live benchmark, load `mistralai/mistral-7b-instruct-v0.3` in [LM Studio](https://lmstudio.ai/docs/developer/openai-compat) and start the local server on port 1234. Set `LM_API_TOKEN` if authentication is enabled.

```sh
python src/llm_guard.py --model mistralai/mistral-7b-instruct-v0.3
```

The client sends requests to `http://localhost:1234/v1/chat/completions`. Live responses may vary with the model file, runtime and prompt template.
