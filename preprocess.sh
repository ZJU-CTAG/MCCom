.venv/bin/python preprocess.py \
    --dataset_path data/repoeval/line_level/test_0.parquet,data/repoeval/line_level/test_1.parquet \
    --dataset_name repoeval_line \
    --relevant_code_num 20 \
    --output_dir preprocessed/ \
&& \
.venv/bin/python preprocess.py \
    --dataset_path data/repoeval/api_level/test_0.parquet,data/repoeval/api_level/test_1.parquet \
    --dataset_name repoeval_api \
    --relevant_code_num 20 \
    --output_dir preprocessed/ \
&& \
.venv/bin/python preprocess.py \
    --dataset_path data/stmteval/python/test_suffix.parquet \
    --dataset_name stmteval_suffix \
    --relevant_code_num 20 \
    --output_dir preprocessed/ \
&& \
.venv/bin/python preprocess.py \
    --dataset_path data/stmteval/python/test.parquet \
    --dataset_name stmteval \
    --relevant_code_num 20 \
    --output_dir preprocessed/ \
&& \
.venv/bin/python preprocess.py \
    --dataset_path data/repoeval/line_level/test_0.parquet,data/repoeval/line_level/test_1.parquet \
    --dataset_name repoeval_line_only_prefix \
    --relevant_code_num 20 \
    --only_prefix \
    --output_dir preprocessed/ \
&& \
.venv/bin/python preprocess.py \
    --dataset_path data/repoeval/api_level/test_0.parquet,data/repoeval/api_level/test_1.parquet \
    --dataset_name repoeval_api_only_prefix \
    --relevant_code_num 20 \
    --only_prefix \
    --output_dir preprocessed/ \
&& \
.venv/bin/python preprocess.py \
    --dataset_path data/stmteval/python/test.parquet \
    --dataset_name stmteval_only_prefix \
    --relevant_code_num 20 \
    --only_prefix \
    --output_dir preprocessed/ \
&& \
.venv/bin/python preprocess.py \
    --dataset_path data/stmteval/python/test_suffix.parquet \
    --dataset_name stmteval_suffix_only_prefix \
    --relevant_code_num 20 \
    --only_prefix \
    --output_dir preprocessed/

