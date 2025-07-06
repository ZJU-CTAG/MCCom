## DataProcess
retrieve the first time
```bash
bash preprocess.sh
```

## Local Stage Generation
Before running, it is necessary to ensure that the corresponding FIMs format for the model type has been added to the dual_decoring.py and single_decoding.py files.
Here, we use the Qwen2.5-Coder-0.5B as example since we couldn't release our small model.
```bash
python main.py \
    --model_name_or_path Qwen/Qwen2.5-Coder-0.5B \
    --output_dir outputs/small \
    --repo_percent 1 \
    --one_model \
    --model_type qwen \
    --relevant_code_num 1 \
    --retrieve_draft
```

## Iterative retrieve
retrieve based on the small model's outputs
```bash
bash preprocess_twice.sh
```

## Cloud Stage Generation
```bash
python main.py \
    --model_name_or_path Qwen/Qwen2.5-Coder-7B \
    --output_dir outputs/MCCom-0.3
    --repo_percent 0.7 \
    --full \
    --model_type qwen
```

## Evaluation
Written in the combination.ipynb

## Baselines
SLM and LLM
```bash
python main.py \
    --model_name_or_path Qwen/Qwen2.5-Coder-0.5B \
    --output_dir outputs/small \
    --repo_percent 1 \
    --one_model \
    --model_type qwen \
    --relevant_code_num 5

python main.py \
    --model_name_or_path Qwen/Qwen2.5-Coder-7B \
    --output_dir outputs/qwen \
    --repo_percent 1 \
    --one_model \
    --model_type qwen
```

SLM twice and LLM twice
```bash
python main.py \
    --model_name_or_path Qwen/Qwen2.5-Coder-0.5B \
    --output_dir outputs/small-twice \
    --repo_percent 1 \
    --one_model \
    --twice \
    --model_type qwen

python main.py \
    --model_name_or_path Qwen/Qwen2.5-Coder-7B \
    --output_dir outputs/qwen-twice \
    --repo_percent 1 \
    --one_model \
    --twice \
    --model_type qwen
```

