# KAN-LoRA for Text-to-SQL

This course project compares three ways to adapt **Qwen2.5-Coder-0.5B-Instruct** to generate SQL from a database schema and a natural-language question. It asks whether a small, trainable spline layer inside a low-rank adapter can improve query correctness within the training memory budget of a GTX 1080 Ti.

**KAN-LoRA achieved the highest execution accuracy in the reported runs** at **53.09% on Spider** and **38.66% on PAUQ**. It tied LoRA on Spider Exact Match and led on both metrics on PAUQ. KAN-LoRA used 4.51 million trainable parameters and 3.30 GiB of peak training memory. The comparison used one training seed.

## Why this project exists

Text-to-SQL lets people query relational data without writing SQL themselves. A useful prediction must ground table and column names in the supplied schema and capture what the question asks. An executable query can still give the wrong answer, so the benchmark checks both SQL structure and the returned rows.

Low-rank adapters make it possible to specialize a language model while keeping its pretrained weights frozen. LoRA learns a linear correction. KAN-LoRA adds trainable nonlinear functions within the low-dimensional part of that correction. This project tests whether the added capacity translates into better predictions under a shared training and evaluation protocol. DoRA provides a second adapter baseline, and the original model shows how much each adapter improves on zero-shot prompting.

## Adapter design

| Method | What changes |
| --- | --- |
| Zero-shot | The original checkpoint is evaluated directly with the shared prompt. |
| LoRA | Two trainable matrices project down to rank $r$ and then back to the layer’s output width. The resulting linear correction can be merged into the frozen weight. |
| DoRA | Trainable magnitudes and a low-rank directional update adapt the weight. The resulting linear transform can be merged for inference. |
| KAN-LoRA | A rank-to-rank Kolmogorov–Arnold layer sits between the two low-rank projections. Its input-dependent nonlinear correction runs alongside the base layer at inference. |

```mermaid
flowchart LR
    X["Input x"] --> W["Frozen base projection"]
    X --> A["A: project down to rank r"]
    A --> K["KAN: rank-to-rank spline layer"]
    K --> B["B: project to output width"]
    B --> S["Scale by alpha / r"]
    W --> Y["Add and return output"]
    S --> Y
```

For KAN-LoRA, the correction is $\frac{\alpha}{r}B\phi(Ax)$, where $\phi$ is the KAN layer. Each connection in $\phi$ combines a weighted SiLU term with a trainable cubic B-spline. Five grid intervals on $[-1,1]$ give eight basis functions per connection. Trainable input scales adjust where each channel falls on the grid.

The spline layer starts as the identity on the working grid. The up-projection $B$ starts at zero, so the initial correction vanishes even for inputs outside that grid. All three adapter methods share the same injection mechanism and target the four attention projections and the three feed-forward projections in each transformer block.

## Experiment protocol

```mermaid
flowchart TD
    D["Spider or PAUQ"] --> T["Fixed train and validation subsets"]
    D --> V["Full dev split"]
    T --> Q["Train adapter on schema, question and gold SQL"]
    M["Frozen Qwen checkpoint"] --> Q
    M --> G["Generate SQL from schema and question"]
    Q --> G
    V --> G
    G --> E["Structural Exact Match"]
    G --> R["Read-only SQLite execution"]
    E --> C["Result card and saved predictions"]
    R --> C
```

Each dataset contributes four cells to the matrix, with one zero-shot evaluation and three adapter runs. Spider supplies English questions and 1,034 dev examples. PAUQ supplies Russian-localized questions, SQL and databases, with 1,076 dev examples.

| Setting | Final matrix |
| --- | --- |
| Hardware and precision | GTX 1080 Ti, FP32 |
| Training data per dataset | 2,500 examples and 200 disjoint validation examples sampled from train |
| Seeds | Subsampling seed 12345 and training seed 0 |
| Adapter settings | Rank 8, alpha 16 |
| Training | AdamW at $2 \times 10^{-4}$, two epochs, final-epoch weights |
| Batch and sequence length | Batch size 1, accumulate 8 steps, maximum length 768 tokens |
| Evaluation | Full dev, greedy decoding, up to 128 new tokens |

Training uses the question and a serialized database schema as context. The training loss applies to the target SQL tokens. The zero-shot model and all trained adapters receive the same prompt format at evaluation time.

- **Exact Match (EM)** compares parsed SQL components with the gold query using the Spider evaluator. It measures structural agreement under that evaluator’s rules.
- **Execution Accuracy (EA)** compares the query results on the dataset’s SQLite database. An unexecutable prediction counts as incorrect. Row order is required when the gold query has a top-level `ORDER BY`. Otherwise the comparison preserves row multiplicity and ignores order.

## Results

The figures and table use Table 2 and the paired outcomes from Section 7.2 of the course report. They correspond to the final coursework matrix (#17) at experiment revision `43c56e37e8453e8512f0f2230a891b5c8419118d`. The repository’s results notes also document an earlier matrix with different Spider scores. [Results and experiment provenance](docs/final-results.md)

![Grouped bar charts for Exact Match and Execution Accuracy across four methods on Spider and PAUQ](docs/figures/final-accuracy.png)

| Dataset | Method | EM | EA | Trainable parameters | Peak training memory |
| --- | --- | ---: | ---: | ---: | ---: |
| Spider | Zero-shot | 26.40% | 35.40% | — | — |
| Spider | LoRA | **48.55%** | 51.26% | 4,399,104 | 3.29 GiB |
| Spider | DoRA | 48.26% | 50.10% | 4,703,232 | 3.30 GiB |
| Spider | KAN-LoRA | **48.55%** | **53.09%** | 4,507,968 | 3.30 GiB |
| PAUQ | Zero-shot | 14.59% | 17.75% | — | — |
| PAUQ | LoRA | 35.78% | 36.34% | 4,399,104 | 3.29 GiB |
| PAUQ | DoRA | 35.69% | 36.62% | 4,703,232 | 3.30 GiB |
| PAUQ | KAN-LoRA | **37.83%** | **38.66%** | 4,507,968 | 3.30 GiB |

All three adapters improved both metrics over the zero-shot model in both datasets. On Spider, KAN-LoRA matched LoRA on EM and gained **1.84 percentage points** in EA. On PAUQ, KAN-LoRA gained **2.04 points** in EM and **2.32 points** in EA over LoRA. These differences use unrounded scores.

### Where KAN-LoRA and LoRA differ

![Paired execution outcomes: Spider 494 both, 55 KAN-LoRA only, 36 LoRA only, 449 neither. PAUQ 345 both, 71 KAN-LoRA only, 46 LoRA only, 614 neither.](docs/figures/paired-execution.png)

On Spider, KAN-LoRA answered 55 examples that LoRA missed, while LoRA answered 36 that KAN-LoRA missed. The net gain was 19 correct executions. On PAUQ, the corresponding counts were 71 and 46, for a net gain of 25. The two adapters therefore made different errors even on Spider, where their aggregate EM was identical.

KAN-LoRA added **108,864 trainable parameters** over LoRA, about **2.47%**, at the same rank. Peak training memory differed by **0.01 GiB** at the reported precision. These measurements describe the cost of training under the shared batch size, sequence length and precision.

## What the results establish

The study shows that a spline-based adapter can be trained on the same consumer GPU and can improve execution accuracy over LoRA in this setup. The comparison has four main limits:

- **Run-to-run variability.** The final matrix uses one seed, so the stability and statistical significance of the ranking are unknown.
- **Adapter capacity.** Equal rank gives different parameter counts. The experiment did not measure learned nonlinearity or ablate input scaling, so it leaves the cause of the accuracy gains open.
- **Metric scope.** EM can reject structurally different SQL that answers the same question. EA on one database instance can credit distinct queries that happen to return the same rows.
- **Generalization and inference cost.** Spider and PAUQ differ in data and databases as well as language, so their scores do not isolate a language effect. Generation latency and the effect of merging adapters were outside the measured protocol.

## Run the project

Use Python 3.12 and `uv`. Place both datasets under `data/` with their split JSON files, schema definitions and dataset-specific SQLite databases. PAUQ’s SQLite files come in a separate archive. [Dataset layout](docs/data.md)

```bash
uv sync --extra dev
uv run python -m nltk.downloader punkt_tab
uv run python scripts/check_environment.py --data-root data
uv run python scripts/run_experiment.py --config configs/smoke.yaml --method kan_lora --dataset spider --seed 0
```

The smoke configuration checks the pipeline on a small subset and can run on CPU. For GPU training, run the environment check on the GTX 1080 Ti to verify compute capability 6.1 and an actual FP32 forward/backward pass. [Environment checks](docs/environment-check.md)

To run all eight cells with the current checkout, use a fresh output directory so the results stay separate from the earlier tracked artifacts.

```bash
output_dir="$(mktemp -d results/v2/issue-16.XXXXXX)"
for dataset in spider pauq; do
  for method in none lora dora kan_lora; do
    uv run python scripts/run_experiment.py --config configs/base.yaml \
      --dataset "$dataset" --method "$method" --seed 0 \
      --output "$output_dir" || exit 1
  done
done
uv run python scripts/make_tables.py --results "$output_dir/final" --output "$output_dir/tables"
```

For the reported experiment, use the revision and protocol recorded in the results notes. Each run stores a JSON card with the effective configuration, code and data provenance, metrics and resource measurements. Predictions are saved separately, along with adapter tensors for trained methods. [Experiment runner](docs/experiment-runner.md) · [Results and provenance](docs/final-results.md)

## Documentation and license

- [Technical documentation index (Russian)](docs/README.md)
- [Adapter implementation](docs/adapters.md)
- [Structural evaluation](docs/exact_match.md) and [SQLite execution evaluation](docs/execution.md)
- [MIT License](LICENSE)

The primary source for this README is Mikhail Vokhrameev’s course report, `rpz/РПЗ_Вохрамеев_ИУ6-75Б.docx`, particularly Sections 2–7 and the conclusion. The report is kept in the local coursework directory.
