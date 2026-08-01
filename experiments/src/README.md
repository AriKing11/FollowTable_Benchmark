# FollowTable Table Retrieval Evaluation

This directory contains the retrieval, instruction-following retrieval,
reranking, and metric code used by FollowTable Benchmark. It operates on the
released dataset layout described below.

## Data layout

Pass the directory that contains the four released datasets as `--data-root`:

```text
data/
├── TArX/
│   ├── query_instruction.json
│   └── tables/*.txt
├── IndusTR/
├── WQT/
└── WTR/
```

`arxiv` and `industry` are accepted as backward-compatible aliases for `TArX`
and `IndusTR`. Result files always contain table filenames such as `123.txt`,
never absolute filesystem paths.

Validate a release before running models:

```bash
followtable-eval validate-data \
  --data-root data \
  --datasets TArX IndusTR WQT WTR
```

## Installation

The core retrieval environment is defined in `envs/retrieval.yml`:

```bash
conda env create -f envs/retrieval.yml
conda activate followtable-retrieval
pip install -e .
```

Qwen3 and ReasonIR use `envs/modern.yml` because Qwen3 requires Transformers
4.51 or newer. NV-Embed-v2 uses the model-author compatibility versions in
`envs/nvembed.yml`. Instructor-XL uses `envs/instructor.yml` because
InstructorEmbedding 1.0.1 is incompatible with Sentence-Transformers 3.x.
RankZephyr and Rank1 have separate environments in `envs/rankzephyr.yml` and
`envs/rank1.yml`; their vLLM/rank-llm constraints should not be mixed with the
embedding environments. The Rank1 adapter attribution is documented in
`THIRD_PARTY_NOTICES.md`.

Create any of the specialized environments with the same pattern:

```bash
conda env create -f envs/modern.yml       # Qwen3 and ReasonIR
conda env create -f envs/nvembed.yml      # NV-Embed-v2
conda env create -f envs/instructor.yml   # Instructor-XL
conda env create -f envs/rank1.yml        # Rank1
conda env create -f envs/rankzephyr.yml   # RankZephyr
```

Install this package after activating each environment that you plan to use:

```bash
pip install -e .
```

List all model keys, public model sources, and recommended environments:

```bash
followtable-eval list-models
```

## Retrieval

One command can run multiple models. Model registry keys select the correct
adapter automatically:

```bash
followtable-eval retrieve \
  --data-root data \
  --output-root outputs/retrieval \
  --datasets TArX IndusTR WQT WTR \
  --models bm25 e5-large-v2 bge-large-en-v1.5
```

Instruction-following retrievers use the same runner:

```bash
followtable-eval retrieve \
  --data-root data \
  --output-root outputs/retrieval \
  --datasets TArX IndusTR WQT WTR \
  --models nv-embed-v2 gritlm-7b reasonir-8b \
           e5-mistral-7b-instruct qwen3-embedding-8b instructor-xl \
           promptriever-llama2-7b-v1
```

By default, retrieval saves the full ranking required to reproduce exact
Group-NWRD. Use `--top-k N` only when full-rank metrics are not needed.

To use an existing local checkpoint, provide `--model-source` with exactly one
model. The local path is used at runtime but is not written to result metadata.
`--model-path` remains a backward-compatible alias:

```bash
followtable-eval retrieve \
  --models e5-large-v2 \
  --model-source LOCAL_CHECKPOINT \
  --data-root data --datasets WTR --output-root outputs/retrieval
```

For the OpenAI baseline, credentials are read from the environment:

```bash
export OPENAI_API_KEY="..."
# Optional for an OpenAI-compatible service:
export OPENAI_BASE_URL="https://example.invalid/v1"
followtable-eval retrieve ... --models openai-v3-large
```

API failures are retried and then terminate the run. Failed calls are never
replaced with zero embeddings.

NV-Embed-v2 is access-restricted on Hugging Face. Authenticate with the
Hugging Face CLI before using its public model ID; do not put access tokens in
commands, configuration files, or source code.

## Reranking

The final experiments rerank the real pre-sort top 100. Ground-truth tables are
not inserted into the candidate pool:

```bash
followtable-eval rerank \
  --data-root data \
  --datasets TArX IndusTR WQT WTR \
  --models followir-7b \
  --pre-sort-root outputs/retrieval \
  --pre-sort-model qwen3-embedding-0.6b-instruct \
  --output-root outputs/reranking \
  --top-n 100
```

Use `rank1-7b` in the Rank1 environment and `rank-zephyr-7b` in the RankZephyr
environment.

## Metrics

```bash
followtable-eval metrics \
  --input outputs/retrieval/WTR/e5-large-v2/final_version/retrieval_scores.json \
  --k-values 10 50 100
```

The metric command writes `metrics.json`, `metrics_report.txt`,
`metrics_by_type.csv`, and `relevance_labels.json`. The normalized group metric
is exposed under the single name `group_nwrd`.

## Output layout

```text
outputs/retrieval/<dataset>/<model-key>/<run-name>/
├── retrieval_scores.json
├── run_config.json
└── retrieval_metrics/
```

`run_config.json` records only public model identifiers and reproducibility
settings. Secrets, local model paths, data roots, GPU IDs, caches, and logs are
excluded.

## Tests and release check

```bash
pytest
bash scripts/check_release.sh
```

The test suite covers released-data validation, path rejection, model registry
coverage, candidate-pool integrity, and the final Group-NWRD naming. The release
check also scans source files for credentials and private absolute paths.

## Full reproduction

The reproduction script is split into dependency-compatible groups. Activate
the corresponding environment, then run one group at a time:

```bash
# followtable-retrieval
FOLLOWTABLE_MODEL_GROUP=core bash scripts/reproduce_paper.sh

# followtable-modern
FOLLOWTABLE_MODEL_GROUP=modern bash scripts/reproduce_paper.sh

# followtable-nvembed (requires Hugging Face authentication)
FOLLOWTABLE_MODEL_GROUP=nvembed bash scripts/reproduce_paper.sh

# followtable-instructor
FOLLOWTABLE_MODEL_GROUP=instructor bash scripts/reproduce_paper.sh

# Any environment with the OpenAI optional dependency; this group incurs API cost.
FOLLOWTABLE_MODEL_GROUP=openai bash scripts/reproduce_paper.sh
```

Set `FOLLOWTABLE_DATA_ROOT` and `FOLLOWTABLE_OUTPUT_ROOT` to override the
release-data and output directories. Rerankers remain opt-in because each has a
separate runtime profile; the example in `scripts/reproduce_paper.sh` shows the
required variables.
