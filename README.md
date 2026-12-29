## Retrieval data

Run `git lfs pull` after cloning. Keep the sample shards and `data/corpus/`
from the same revision together. The JSONL evaluation files are unchanged.

Each task stores its repository ID and target path. The preprocessing
script loads a shared mapping from `corpus/files.parquet` (repository, path,
content ID) and `corpus/contents.parquet` (content ID, source text). Workers
iterate over the repository in path order and exclude the target file.
This can change BM25 tie breaks. Regenerate retrieval caches for new runs.

To migrate a legacy data tree, run the following from the project root.
Supply all legacy shards together and a new destination directory.

```bash
python -m dataset.convert /path/to/legacy/data /path/to/new/data
python -m unittest discover -s tests
```

The converter writes only Parquet files. Keep the original JSONL files
alongside the converted shards. Repository IDs come from the task ID up to
the final slash. Conversion fails on conflicting file versions or any
change to a task's candidate set. Use the output only after a successful exit.

## DataProcess
retrieve the first time
```bash
bash preprocess.sh
```

## Local Stage Generation
The local decoder searches for up to four distinct continuations at each
verification round. It uses the original cursor prefix plus confirmed output,
prefers strict matches, and fills open slots with relaxed matches. It verifies
the candidates together with tree attention and keeps only the accepted KV
path. Static routing uses the first three generated tokens (or fewer if the
completion ends early). Use `--without_sp` for greedy decoding without lookup.
Use a fresh output directory when switching methods.
Here, we use the Qwen2.5-Coder-0.5B as example since we couldn't release our small model.
```bash
python main.py \
    --model_name_or_path Qwen/Qwen2.5-Coder-0.5B \
    --input_dir preprocessed/ \
    --output_dir outputs/SLM_static_routing \
    --generation_type 1st \
    --model_type qwen \
    --static_routing
```

## Cloud Stage Generation

Both stages use the same BM25 cache. The cloud stage reads local predictions
by task ID from `--local_output_dir`. Statically routed tasks have no draft.
Use fresh output directories for each experiment to avoid reusing old predictions.

```bash
python main.py \
    --model_name_or_path Qwen/Qwen2.5-Coder-7B \
    --input_dir preprocessed/ \
    --local_output_dir outputs/SLM_static_routing \
    --output_dir outputs/MCCom_qwen \
    --generation_type 2nd \
    --model_type qwen
```

## Evaluation

Run the large-only baseline below before aggregating. A local prediction
is accepted only if it passes static routing and matches the target.
Confidence uses up to three greedy tokens, including the stopping token
for shorter completions. Latency includes local generation and, for cloud
calls, network and cloud generation. Initial BM25 preprocessing is offline.

EM compares Python tokens in prefix context. It preserves case, comment
text, string contents and block structure. If tokenization fails, only
identical text matches. ES uses 100 × (1 − Levenshtein distance / longer
length) independently of EM. Both empty strings score 100. Twice uses
the same similarity for oracle selection.

```bash
python filter_result.py \
    -S outputs/SLM_static_routing \
    -M outputs/MCCom_qwen \
    -L outputs/qwen
```

The evaluation command prints the metrics and writes one row per dataset to
`<mccom_result_path>/summary.csv`. Use `--output_csv PATH` to change the destination.
Times are in seconds, EM is a fraction, and ES ranges from 0 to 100.
Cloud calls are counts. `local_task` counts tasks that passed static routing.

## Baselines
SLM and LLM
```bash
python main.py \
    --model_name_or_path Qwen/Qwen2.5-Coder-0.5B \
    --input_dir preprocessed \
    --output_dir outputs/SLM \
    --generation_type simple \
    --model_type qwen \
    --relevant_code_num 1

python main.py \
    --model_name_or_path Qwen/Qwen2.5-Coder-7B \
    --input_dir preprocessed \
    --output_dir outputs/qwen \
    --generation_type simple \
    --model_type qwen
```

SLM twice and LLM twice
```bash
python main.py \
    --model_name_or_path Qwen/Qwen2.5-Coder-0.5B \
    --input_dir preprocessed \
    --output_dir outputs/SLM_twice \
    --generation_type twice \
    --model_type qwen \
    --relevant_code_num 1

python main.py \
    --model_name_or_path Qwen/Qwen2.5-Coder-7B \
    --input_dir preprocessed \
    --output_dir outputs/qwen_twice \
    --generation_type twice \
    --model_type qwen
```

