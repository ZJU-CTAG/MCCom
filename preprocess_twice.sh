FILE_PATH=$1
OUTPUT_PATH=$2
RELEVANT_CODE_NUM=20

python preprocess_twice.py \
    --dataset_path data/stmteval/python/test_suffix.parquet \
    --dataset_name stmteval_suffix \
    --relevant_code_num $RELEVANT_CODE_NUM \
    --workers 16 \
    --generated_file ${FILE_PATH}/result/stmteval_suffix/prediction_truncated.jsonl \
    --output_dir ${OUTPUT_PATH} \
&& \
python preprocess_twice.py \
    --dataset_path data/repoeval/line_level/test_0.parquet,data/repoeval/line_level/test_1.parquet \
    --dataset_name repoeval_line \
    --relevant_code_num $RELEVANT_CODE_NUM \
    --workers 16 \
    --generated_file ${FILE_PATH}/result/repoeval_line/prediction_truncated.jsonl \
    --output_dir ${OUTPUT_PATH} \
&& \
python preprocess_twice.py \
    --dataset_path data/repoeval/api_level/test_0.parquet,data/repoeval/api_level/test_1.parquet \
    --dataset_name repoeval_api \
    --relevant_code_num $RELEVANT_CODE_NUM \
    --workers 16 \
    --generated_file ${FILE_PATH}/result/repoeval_api/prediction_truncated.jsonl \
    --output_dir ${OUTPUT_PATH} \
&& \
python preprocess_twice.py \
    --dataset_path data/stmteval/python/test.parquet \
    --dataset_name stmteval \
    --relevant_code_num $RELEVANT_CODE_NUM \
    --workers 16 \
    --generated_file ${FILE_PATH}/result/stmteval/prediction_truncated.jsonl \
    --output_dir ${OUTPUT_PATH} \
&& \
python preprocess_twice.py \
    --dataset_path data/repoeval/line_level/test_0.parquet,data/repoeval/line_level/test_1.parquet \
    --dataset_name repoeval_line_only_prefix \
    --only_prefix \
    --relevant_code_num $RELEVANT_CODE_NUM \
    --workers 16 \
    --generated_file ${FILE_PATH}/result/repoeval_line_prefix/prediction_truncated.jsonl \
    --output_dir ${OUTPUT_PATH} \
&& \
python preprocess_twice.py \
    --dataset_path data/repoeval/api_level/test_0.parquet,data/repoeval/api_level/test_1.parquet \
    --dataset_name repoeval_api_only_prefix \
    --only_prefix \
    --relevant_code_num $RELEVANT_CODE_NUM \
    --workers 16 \
    --generated_file ${FILE_PATH}/result/repoeval_api_prefix/prediction_truncated.jsonl \
    --output_dir ${OUTPUT_PATH} \
&& \
python preprocess_twice.py \
    --dataset_path data/stmteval/python/test.parquet \
    --dataset_name stmteval_only_prefix \
    --only_prefix \
    --relevant_code_num $RELEVANT_CODE_NUM \
    --workers 16 \
    --generated_file ${FILE_PATH}/result/stmteval_prefix/prediction_truncated.jsonl \
    --output_dir ${OUTPUT_PATH} \
&& \
python preprocess_twice.py \
    --dataset_path data/stmteval/python/test_suffix.parquet \
    --dataset_name stmteval_suffix_only_prefix \
    --only_prefix \
    --relevant_code_num $RELEVANT_CODE_NUM \
    --workers 16 \
    --generated_file ${FILE_PATH}/result/stmteval_suffix_prefix/prediction_truncated.jsonl \
    --output_dir ${OUTPUT_PATH}