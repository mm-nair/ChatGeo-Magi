# ChatGeo-Magi Evaluation

This folder holds the data, scripts and results for the evaluation in the revised manuscript. The evaluated system is the agentic ChatGeo-Magi (`agentic/`) running GPT-OSS 20B through Ollama, with retrieval over a 15-document corpus and NOAA calculator tools. There are two benchmarks:

- **RAG benchmark:** 50 questions, experiment version `balanced_50q_v2`.
- **Tool-calling benchmark:** 20 NOAA prompts, 16 valid and 4 deliberately invalid.

## Results

| Measure | Result |
|---|---|
| Retrieval Hit@4 | 40/50 (0.80) |
| Retrieval Recall@4 | 0.73 |
| No-RAG correctness | 0.682 (95% CI 0.594–0.764) |
| 15-document RAG correctness | 0.836 (95% CI 0.770–0.892) |
| Paired difference, RAG minus no-RAG | +0.154 (95% CI +0.058 to +0.256) |
| Questions improved / unchanged / worse | 25 / 13 / 12 |
| Paired difference without the 6 pairs that contain an empty answer | +0.102 (95% CI +0.032 to +0.177, n = 44) |
| Paired difference without the 11 pairs that contain a token-limited answer | +0.097 (95% CI +0.026 to +0.174, n = 39) |
| Tool selection / execution / numerical agreement | 16/16 / 16/16 / 16/16 |
| Exact parameters and call order | 12/16 |
| Reference numbers / returned model in final answer | 15/16 / 16/16 |
| Plot data agreement | 1/1 |
| Invalid requests rejected (manual label) | 3/4 |

## Configuration

**Benchmark.**
- **Questions:** 50, from all 15 corpus documents, at most 6 per document.
- **Generation:** GPT-4.1 (temperature 0, seed 20261208), working from six-chunk excerpts of each document ([`goldens.py`](goldens.py)).
- **Acceptance checks:** a question was kept only if its supporting quote matched the source chunk verbatim, it was not a duplicate, and a second GPT-4.1 pass accepted it. Q39 was replaced before inference.
- **Relevance labels:** GPT-4.1 judged the top-20 retrieval pool plus the source chunk and its neighbours.
- Questions, answers and relevance labels are model-generated and not expert-verified.

**Retrieval.** NovaSearch/stella_en_1.5B_v5 (revision `7817065102fd9e1b031fe874e910c01f40b2f001`), 1024-dimensional normalized embeddings, cosine distance, s2p query prompt, 1000/200 character chunks, 8,863 chunks, top-4 results. Chunk IDs are SHA-256 hashes of chunk text, source file, page and start index ([`public_retrieval.py`](public_retrieval.py)).

**Answering.**
- **Model:** GPT-OSS 20B, Ollama digest `17052f91a42e97930aa6e28a6c6c06a983e6a58dbb00434885a0cf5313e376f7`.
- **Settings:** temperature 0, seed 20261115, 8192-token context, 2048-token output limit.
- **Conditions:** each question was answered once with and once without the retriever, each in a fresh session. The calculator and plotting tools were available in both conditions.
- **App settings differ:** the interactive app uses Ollama's default generation settings instead of these.

**Judging.**
- **Judge:** GPT-4o-mini (`gpt-4o-mini-2024-07-18`) scored each response 0–10 against the reference answer, using the rubric and five calibration cases in [`openai_reference_judge.py`](openai_reference_judge.py).
- **Scores:** normalized to 0–1. Empty responses score 0.
- **Confidence intervals:** percentile bootstraps over question pairs, 100,000 resamples, seed 20261115 ([`benchmark_metrics.py`](benchmark_metrics.py)).
- A geomagnetism expert independently scored all 100 model responses.

**Tool calling.**
- **Run:** same model and settings, with calculator and plotting tools only.
- **Code revision:** the traces were recorded at an earlier revision, commit `9120ca0` with uncommitted changes, not the current code.
- **References:** collected by querying the NOAA calculator directly with the `query_without_key` parameters in `benchmarks/tool_expected.json`. Tolerances are 0.011° for angles and 0.11 nT for field values.
- **Invalid-request labels (T17–T20):** assigned by reading the traces. `score_live_tools.py` does not produce them.

## Files

| Path | Contents |
|---|---|
| `benchmarks/retrieval.json` | The 50 questions, reference answers, source documents and pages, supporting passages, relevant chunk IDs, and per-chunk relevance verdicts |
| `goldens.csv` | The same questions and answers, read by the inference script |
| `benchmarks/public_corpus_manifest.json` | The 15 corpus documents, with source URLs and SHA-256 hashes |
| `benchmarks/tool_prompts.json`, `benchmarks/tool_expected.json` | The tool-calling prompts and NOAA reference values |
| `results/*.csv`, `results/*.json` | Summary results plotted in the figures; `experimental_configuration.json` holds every model, retrieval and judge setting |
| `results/balanced_50q/generation/` | The frozen questions, the full generation log including rejected candidates, the pre-replacement set, and two rejected earlier attempts |
| `results/balanced_50q/retrieval/` | Per-question top-4 retrieval traces and metrics |
| `results/balanced_50q/inference/` | All 100 traces (messages, tool calls, final answers, model metadata), the judge inputs, and run metadata with package versions and source hashes |
| `results/balanced_50q/judge/` | Raw judge scores and reasons for all 100 responses, calibration results, and judge metadata |
| [`results/expert_review/scores.csv`](results/expert_review/scores.csv) | Independent expert scores |
| [`score_expert_review.py`](score_expert_review.py) | Reproduces expert evaluation statistics from the saved scores |
| `results/balanced_50q/index/` | Metadata of the Chroma index used (configuration hash, document hashes, chunk count, dimension) |
| `results/balanced_50q/run_pipeline.sh` | The exact commands executed on the evaluation VM |
| `results/tool_calling/` | The 20 raw tool-calling traces with run metadata and generated plots, and the raw NOAA reference responses |
| `results/london_case_study/` | The London case-study trace, response, plot and metadata |
| `plot_outputs/` | The three publication figures (PDF and PNG) |
| `archive/benchmark_v1_25q/` | The retired 25-question and 14-question held-out benchmarks and their results, kept for reference only |

Raw records keep the paths of the machine they were produced on.

The corpus documents are not included. Some need publisher access (`Encyclopedia_of_Geomagnetism.pdf`), and some manifest links point to catalogue or product pages rather than files (`geomag_chap01/03/07.pdf`, `Geomagnetism_history.pdf`, `wmm_25.txt`). Retrieval reproduces exactly only with files that match the manifest hashes.

## Reproducing

### Recompute the saved statistics

These steps need no model, API key or documents. Run them from the repository root, inside `nix develop` or after `pip install -r evaluation/requirements.txt`. `nix develop` provides only these packages. The commands write only to `/tmp/cgm-check`.

```bash
mkdir -p /tmp/cgm-check
cp evaluation/results/retrieval_per_question.csv /tmp/cgm-check/
python evaluation/openai_reference_judge.py --from-scores evaluation/results/balanced_50q/judge/all_scores.json --results-dir /tmp/cgm-check --benchmark evaluation/benchmarks/retrieval.json --traces evaluation/results/balanced_50q/inference
for name in rag_statistical_summary.json rag_question_scores.csv rag_model_scores.csv; do diff evaluation/results/$name /tmp/cgm-check/$name; done
python evaluation/score_live_tools.py --traces evaluation/results/tool_calling/traces --output /tmp/cgm-check/tools
python evaluation/plots.py --output-dir /tmp/cgm-check/figures
python -m unittest discover -s evaluation/tests
```

What to expect:

- **RAG statistics.** The judge script rebuilds them from the saved scores, and the `diff` loop should print nothing. The script reads per-question retrieval hits from `--results-dir`, which is why that file is copied first.
- **Token-limited pairs.** The 11-pair result is not written by any script. It excludes pairs where either trace's last model message has `done_reason` `length`.
- **Tool metrics.** The re-scored `tool_summary.json` matches `results/tool_summary.json` except for the manually added `invalid_request_handling` block.

Reproduce the expert evaluation statistics with `nix develop --command python evaluation/score_expert_review.py`.

### Regenerate the publication figures

`python evaluation/plots.py` overwrites `plot_outputs/`. Use `--output-dir` to write the figures elsewhere, or `--figure retrieval`, `rag` or `questions` to draw a single figure.

### Rerun retrieval, inference and judging

Rerunning these stages needs:

- the corpus files in `agentic/data/`,
- `agentic/requirements.txt` installed,
- a cached Stella model,
- Ollama with the model digest above,
- a GPU (the original run used a 40 GB A100),
- `OPENAI_API_KEY` for judging.

Identical chunk IDs require pypdf 5.1.0, langchain-community 0.3.19, langchain-text-splitters 0.3.6 and chromadb 1.0.13 under Python 3.11.2. The full package list is in `results/balanced_50q/inference/metadata.json`. The Chroma index (about 600 MB) is not stored; build it with `build_public_index.py` without `--skip-build`.

The commands are in `results/balanced_50q/run_pipeline.sh`, with the evaluation VM's paths. Some scripts write into the repository by default, so point these options at new paths to keep the committed files:

- `goldens.py` writes `benchmarks/retrieval.json` and `goldens.csv` unless `--benchmark` and `--goldens` are given.
- `build_public_index.py` and `openai_reference_judge.py` write summaries into `--results-dir`.

`run_revision_inference.py` refuses to write into an existing output directory.

### Recreate the NOAA reference values

The collection script is not part of the current tree. Recreating the references needs `CALC_API_KEY` and `GEOCODE_API_KEY`, and means querying the calculator with the `query_without_key` parameters in `benchmarks/tool_expected.json`. The live service may return different values from the saved responses (calculator version 1.2.1).
