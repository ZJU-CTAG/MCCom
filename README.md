## Retrieval data

Run `git lfs pull` after cloning. Keep the sample shards and `data/corpus/`
from the same revision together. The JSONL evaluation files are unchanged.

Each task stores its repository ID and target path. The two preprocessing
scripts load a shared mapping from `corpus/files.parquet` (repository, path,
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
Before running, it is necessary to ensure that the corresponding FIMs format for the model type has been added to the dual_decoring.py, first_SD.py and single_decoding.py files.
Here, we use the Qwen2.5-Coder-0.5B as example since we couldn't release our small model.
```bash
python main.py \
    --model_name_or_path Qwen/Qwen2.5-Coder-0.5B \
    --input_dir preprocessed/ \
    --output_dir outputs/SLM_static_routing \
    --generation_type 1st \
    --retrieval_type simple \
    --model_type qwen \
    --static_routing
```

## Iterative retrieve
retrieve based on the small model's outputs
```bash
bash preprocess_twice.sh outputs/SLM_static_routing/ preprocessed_retrieval_twice/SLM
```

## Cloud Stage Generation
```bash
python main.py \
    --model_name_or_path Qwen/Qwen2.5-Coder-7B \
    --input_dir preprocessed_retrieval_twice/SLM/ \
    --output_dir outputs/MCCom_qwen \
    --generation_type 2nd \
    --retrieval_type resort \
    --model_type qwen
```

## Evaluation
```bash
python main.py \
    -S outputs/SLM_static_routing \
    -M outputs/MCCom_qwen \
    -L outputs/qwen
```

## Baselines
SLM and LLM
```bash
python main.py \
    --model_name_or_path Qwen/Qwen2.5-Coder-0.5B \
    --input_dir preprocessed \
    --output_dir outputs/SLM \
    --generation_type simple \
    --retrieval_type simple \
    --model_type qwen
    --relevant_code_num 1

python main.py \
    --model_name_or_path Qwen/Qwen2.5-Coder-7B \
    --input_dir preprocessed \
    --output_dir outputs/qwen \
    --generation_type simple \
    --retrieval_type simple \
    --model_type qwen
```

SLM twice and LLM twice
```bash
python main.py \
    --model_name_or_path Qwen/Qwen2.5-Coder-0.5B \
    --input_dir preprocessed \
    --output_dir outputs/SLM_twice \
    --generation_type twice \
    --retrieval_type simple \
    --model_type qwen \
    --relevant_code_num 1

python main.py \
    --model_name_or_path Qwen/Qwen2.5-Coder-7B \
    --input_dir preprocessed \
    --output_dir outputs/qwen_twice \
    --generation_type twice \
    --retrieval_type simple \
    --model_type qwen
```

