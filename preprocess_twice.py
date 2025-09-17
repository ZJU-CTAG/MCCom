from utils.util import bm25_retrieve, split_into_smaller_blocks, Example, CodeBlock
from utils.eval_util import process_example_inline
from tqdm import tqdm
from multiprocessing import Pool
from tree_sitter import Language, Parser
import tree_sitter_python as tspython
import argparse
import pandas as pd
import numpy as np
import pickle
import os
import json
import io
import tokenize

# Global variables for multiprocessing
global_generated_completion = None
global_args = None
global_parser = None
global_skip_task_id = None
global_confience = None

def split_into_stmt(code:str):
    stack = []
    statements = []
    line_count = 0
    tokens = tokenize.generate_tokens(io.StringIO(code).readline)
    raw_lines = code.splitlines(keepends=True)
    
    try:
        for token_type, string, start, _, _ in tokens:
            if token_type == tokenize.OP:
                if string == '{' or string == '[' or string == '(':
                    stack.append(string)
                elif string == '}' or string == ']' or string == ')':
                    stack.pop()
                        
            if token_type == tokenize.NL and len(stack) == 0:
                statements.append(raw_lines[start[0] - 1])
                line_count = start[0]
            
            elif token_type == tokenize.NEWLINE:
                statements.append("".join([raw_lines[i - 1] for i in range(line_count+1, start[0]+1)]))
                line_count = start[0]
    except:
        return []
    return statements

def init_pool(args):
    """Initialize global variables for each pool worker"""
    global global_generated_completion, global_args, global_parser, global_skip_task_id, global_confience
    global_args = args
    global_generated_completion = {}
    with open(args.generated_file, 'r') as f:
        for line in f:
            js = json.loads(line)
            global_generated_completion[js["task_id"]] = js["pred"]
    skip_task_id_path = os.path.join(
        os.path.dirname(args.generated_file),
        "skip_task_id.jsonl"
    )
    confidence_path = os.path.join(
        os.path.dirname(args.generated_file),
        "confidence.jsonl"
    )
    if os.path.exists(skip_task_id_path):
        with open(skip_task_id_path, 'r') as f:
            global_skip_task_id = json.load(f)
        print(f"load skip_task_id from {confidence_path}")
    if os.path.exists(confidence_path):
        with open(confidence_path, 'r') as f:
            global_confience = json.load(f)
        print(f"load confidence from {confidence_path}")
    PY_LANGUAGE = Language(tspython.language())
    global_parser = Parser(PY_LANGUAGE)

def process_item(item):
    """Process single item with global variables"""
    task_id, path, left_context, right_context, crossfile_context, groundtruth = item
    
    if global_args.only_prefix:
        right_context = ""
        
    if global_args.dataset_name == "repoeval_line" or global_args.dataset_name == "repoeval_api" or \
            global_args.dataset_name == "repoeval_line_only_prefix" or global_args.dataset_name == "repoeval_api_only_prefix":
        left_context = left_context + "\n"
    
    # Process crossfile context
    cross_files = crossfile_context if len(crossfile_context) > 0 else []
    cross_files = [CodeBlock(x["path"], x["text"]) for x in cross_files]
    
    code_blocks = []
    for file in cross_files:
        code_blocks.extend(split_into_smaller_blocks(file, 15))
    
    # Process context windows
    prefix_line_clean = [line for line in left_context.split('\n') if line.strip()]
    suffix_line_clean = [line for line in right_context.split('\n') if line.strip()]
    if global_args.only_prefix:
        prefix_part = prefix_line_clean[-15:] if len(prefix_line_clean) >= 15 else prefix_line_clean
        suffix_part = []
    else:
        prefix_part = prefix_line_clean[-8:] if len(prefix_line_clean) >= 8 else prefix_line_clean
        remaining = 15 - len(prefix_part)
        suffix_part = suffix_line_clean[:remaining]
    query_str = "\n".join(prefix_part + suffix_part)
    
    # BM25 retrieval
    scores = bm25_retrieve(query_str, 
                            [cb.code_content for cb in code_blocks],
                            global_args.relevant_code_num)
    sorted_indices = np.argsort(scores)[::-1][:global_args.relevant_code_num]
    retrieved_codeblocks = [code_blocks[idx] for idx in sorted_indices]
    
    completion = global_generated_completion[task_id]
    _, correct = process_example_inline("python", global_parser, completion, groundtruth, left_context)
    
    repocoder_query = "\n".join(prefix_part + [completion] + suffix_part)
    repocoder_scores = bm25_retrieve(repocoder_query, [cb.code_content for cb in code_blocks], global_args.relevant_code_num)
    repocoder_sorted_indices = np.argsort(repocoder_scores)[::-1][:global_args.relevant_code_num]
    repocoder_retrieved_codeblocks = [code_blocks[idx] for idx in repocoder_sorted_indices]
    
    # Perform retrieval based on the line to be completed by the small model plus the content output by the small model
    if left_context.endswith("\n"):
        full_line_query = completion
    else:
        full_line_query = left_context.splitlines()[-1] + completion
        
    if completion.strip():
        full_line_codeblock_scores = bm25_retrieve(
            full_line_query,
            [cb.code_content for cb in code_blocks],
            global_args.relevant_code_num
        )
        full_line_codeblock_sorted_indices = np.argsort(full_line_codeblock_scores)[::-1][:global_args.relevant_code_num]
        full_line_relevant_codes = [code_blocks[idx] for idx in full_line_codeblock_sorted_indices]
    else:
        full_line_relevant_codes = retrieved_codeblocks
    
    if global_skip_task_id is None:
        resort_relevant_codes = []
    elif completion == "" or task_id in global_skip_task_id:
        resort_relevant_codes = retrieved_codeblocks
    else:
        full_line_codeblock_scores_sum = sum(full_line_codeblock_scores) + 1e-8
        scores_sum = sum(scores) + 1e-8
        resort_scores = [(global_confience[task_id] - 0.8) * 5 * (a / full_line_codeblock_scores_sum) + (b / scores_sum) for a, b in zip(full_line_codeblock_scores, scores)]
        codeblock_sorted_indices = np.argsort(resort_scores)[::-1][:global_args.relevant_code_num]
        resort_relevant_codes = [code_blocks[idx] for idx in codeblock_sorted_indices]
    
    return Example(
        task_id=task_id, 
        path=path,
        prefix=left_context, 
        suffix=right_context, 
        middle=groundtruth, 
        relevant_codes=retrieved_codeblocks, 
        small_pred=completion,
        correct=correct,
        full_line_relevant_codes=full_line_relevant_codes,
        resort_relevant_codes=resort_relevant_codes,
        repocoder_relevant_codes=repocoder_retrieved_codeblocks
    )

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_path", type=str, required=True)
    parser.add_argument("--relevant_code_num", type=int, default=5)
    parser.add_argument("--dataset_name", type=str, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--generated_file", type=str, required=True)
    parser.add_argument("--only_prefix", action="store_true")
    parser.add_argument("--step", type=int, default=7)
    parser.add_argument("--output_dir", type=str, required=True)
    args = parser.parse_args()

    if not args.only_prefix:
        assert "only-prefix" not in args.generated_file
        assert "only_prefix" not in args.generated_file
        assert "only-prefix" not in args.dataset_path
        assert "only_prefix" not in args.dataset_path
    
    # Load dataset
    dataset_paths = args.dataset_path.split(",") if "," in args.dataset_path else [args.dataset_path]
    datasets = []
    for path in dataset_paths:
        if path.endswith(".json"):
            try:
                datasets.append(pd.read_json(path))
            except ValueError as e:
                datasets.append(pd.read_json(path, lines=True))
        elif path.endswith(".parquet"):
            datasets.append(pd.read_parquet(path))
        else:
            raise RuntimeError("Unsupported file type")
    dataset = pd.concat(datasets)

    # Prepare items for multiprocessing
    items = dataset[["task_id", "path", "left_context", "right_context", 
                   "crossfile_context", "groundtruth"]].values.tolist()
    
    # Create process pool
    with Pool(processes=args.workers,
             initializer=init_pool,
             initargs=(args, )) as pool:
        
        results = list(tqdm(pool.imap(process_item, items, chunksize=10),
                      total=len(items),
                      desc=f"Processing {args.dataset_name}"))
    
    # Filter failed items and save
    processed_dataset = [r for r in results if r is not None]
    
    output_dir = args.output_dir
    
    correct = [1 for i in processed_dataset if i.correct]
    print(f"{args.dataset_name} : {len(correct) / len(processed_dataset)}")
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    output_path = os.path.join(output_dir, 
                              f"{args.dataset_name}-{args.relevant_code_num}.pkl")
    
    with open(output_path, 'wb') as f:
        pickle.dump(processed_dataset, f)

if __name__ == "__main__":
    main()