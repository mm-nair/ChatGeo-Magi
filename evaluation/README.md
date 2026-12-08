# ChatGeo-Magi Evaluation

This folder holds the evaluation reported in the revised manuscript. The final system is the agentic ChatGeo-Magi (`agentic/`) running GPT-OSS 20B through Ollama, with retrieval over a 15-document public corpus and NOAA calculator tools. All headline results come from the balanced 50-question benchmark (experiment version `balanced_50q_v2`) and the 20-prompt NOAA tool-calling benchmark (16 valid requests, 4 deliberately invalid).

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

Tool-calling results are in `results/tool_summary.json`.

## Methods

**Benchmark.** One 50-question benchmark is used for both retrieval and answer correctness. Questions were allocated across all 15 corpus documents (at most 6 per document). [`goldens.py`](goldens.py) gave GPT-4.1 (temperature 0, seed 20261208) six-chunk excerpts spread evenly through each document, never a truncated concatenation of the corpus. A question was accepted only if:

- its supporting quote matched the source chunk verbatim,
- it did not refer to the source text,
- it did not duplicate an earlier question, and
- a separate GPT-4.1 pass judged the answer supported, self-contained, non-trivial and accurate.

The two-page NCEI overview supports one question rather than two. One near-duplicate (Q39) was replaced before inference. The set was frozen before any model was run.

**Relevance.** For each question, GPT-4.1 judged which chunks in the top-20 retrieval pool, plus the source chunk and its neighbours, alone give sufficient evidence for the answer. The pool is deeper than k = 4, so every chunk that can count toward Hit@4 was judged. These labels are model-generated and not expert-verified.

**Retrieval.** NovaSearch/stella_en_1.5B_v5 (revision `7817065102fd9e1b031fe874e910c01f40b2f001`), 1024-dimensional normalized embeddings, cosine distance, s2p query prompt, 1000/200 character chunks, 8,863 chunks, top-4 results. Chunk IDs are SHA-256 hashes of chunk text, source file, page and start index ([`public_retrieval.py`](public_retrieval.py)).

**Answer correctness.**

- GPT-OSS 20B (Ollama digest `17052f91a42e97930aa6e28a6c6c06a983e6a58dbb00434885a0cf5313e376f7`; temperature 0, seed 20261115, 8192-token context, 2048-token output limit) answered every question with and without the retrieval tool, giving 100 responses in fresh sessions.
- GPT-4o-mini (`gpt-4o-mini-2024-07-18`) scored each response 0–10 against the reference with the rubric in [`openai_reference_judge.py`](openai_reference_judge.py), after passing five calibration cases. Scores were normalized to 0–1.
- Confidence intervals are percentile bootstraps over question pairs (100,000 resamples, seed 20261115; [`benchmark_metrics.py`](benchmark_metrics.py)).
- Empty responses are kept and score 0.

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
| `results/balanced_50q/index/` | Metadata of the Chroma index used (configuration hash, document hashes, chunk count, dimension) |
| `results/balanced_50q/run_pipeline.sh` | The exact commands executed on the evaluation VM |
| `results/tool_calling/` | The 20 raw tool-calling traces and the NOAA reference responses |
| `plot_outputs/` | The three publication figures (PDF and PNG) |
| `archive/benchmark_v1_25q/` | The retired 25-question and 14-question held-out benchmarks and their results, kept for reference only |

Raw records keep the paths of the machine they were produced on.

## Reproducing

From the repository root, inside `nix develop` or with `evaluation/requirements.txt` installed:

```bash
python evaluation/openai_reference_judge.py --from-scores evaluation/results/balanced_50q/judge/all_scores.json --results-dir evaluation/results --benchmark evaluation/benchmarks/retrieval.json --traces evaluation/results/balanced_50q/inference
python evaluation/score_live_tools.py --traces evaluation/results/tool_calling/traces --output tool_rescored
python evaluation/plots.py
```

The first command rebuilds the RAG statistics from the saved judge scores, the second re-scores the tool traces, and the third regenerates the figures. None of them needs a model or API key.

Rerunning retrieval needs the corpus PDFs and a cached Stella model, with `agentic/requirements.txt` installed. Building the index with `build_public_index.py` (omit `--skip-build`) takes a GPU. Identical chunk IDs require the same text extraction as the original run: pypdf 5.1.0, langchain-community 0.3.19, langchain-text-splitters 0.3.6 and chromadb 1.0.13 under Python 3.11.2. The full package list is in `results/balanced_50q/inference/metadata.json`. The Chroma index itself (about 600 MB) is not stored in the repository.

New inference uses `run_revision_inference.py` with the model digest above, and judging uses `openai_reference_judge.py` with `OPENAI_API_KEY`. The commands are in `results/balanced_50q/run_pipeline.sh`.

## Limitations

- Questions, reference answers and relevance labels were generated and checked by GPT-4.1 and have not been reviewed by a geomagnetism expert.
- GPT-4o-mini is the only correctness judge.
- Seven responses are empty because the model reached its 2048-token output limit: Q15 RAG, Q31 both conditions, and Q44, Q46, Q47 and Q50 without RAG.
- The RAG agent called the retriever on 31 of 50 questions, so the RAG condition measures the agent as deployed.
- Three questions concern a December 2023 report and are time-dependent.
