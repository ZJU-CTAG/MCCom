import argparse
import logging
import torch
import time
import json
import os
import tree_sitter_python as tspython
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from utils.util import load_dataset_from_path, Qwen_truncation, Example, CodeBlock, direct_relevant_contexts, get_draft_from_context, get_stmt_draft
from eval import compute_metric_stmt
from datetime import datetime
from single_decoding import SingleModelDecoding
from dual_decoding import SPDecoding
from first_SD import FirstSPDecoding
from tree_sitter import Language, Parser
from line_profiler import profile


def format_example(args, tokenizer, example:Example):
    prefix = example.prefix
    suffix = example.suffix

    cross_file_budget = args.max_crossfile_length
        
    if args.retrieval_type == "full_line":
        retrieval = example.full_line_relevant_codes
    elif args.retrieval_type == "repocoder":
        retrieval = example.repocoder_relevant_codes
    elif args.retrieval_type == "resort":
        retrieval = example.resort_relevant_codes
    elif args.retrieval_type == "simple":
        retrieval = example.relevant_codes
    
    repo_input = direct_relevant_contexts(retrieval[:args.relevant_code_num], tokenizer, cross_file_budget, args)
    
    prefix_tokenized_result = tokenizer(prefix, add_special_tokens=False)
    suffix_tokenized_result = tokenizer(suffix, add_special_tokens=False)
    
    left_budget = args.max_input_length - len(repo_input["input_ids"]) - 4
    prefix_length = int(left_budget / 2)
    suffix_length = int(left_budget - prefix_length)
    if len(prefix_tokenized_result["input_ids"]) < prefix_length and len(suffix_tokenized_result["input_ids"]) < suffix_length:
        prefix_ids = prefix_tokenized_result["input_ids"]
        suffix_ids = suffix_tokenized_result["input_ids"]
    elif len(prefix_tokenized_result["input_ids"]) < prefix_length:
        prefix_ids = prefix_tokenized_result["input_ids"]
        suffix_length = int(left_budget - len(prefix_ids))
        suffix_ids = suffix_tokenized_result["input_ids"][:suffix_length]
    elif len(suffix_tokenized_result["input_ids"]) < suffix_length:
        suffix_ids = suffix_tokenized_result["input_ids"]
        prefix_length = int(left_budget - len(suffix_ids))
        prefix_ids = prefix_tokenized_result["input_ids"][-prefix_length:]
    else:
        prefix_ids = prefix_tokenized_result["input_ids"][-prefix_length:]
        suffix_ids = suffix_tokenized_result["input_ids"][:suffix_length]
    
    repo_str = tokenizer.decode(repo_input["input_ids"], skip_special_tokens=True)
    
    prefix_str = tokenizer.decode(prefix_ids, skip_special_tokens=True)
    suffix_str = tokenizer.decode(suffix_ids, skip_special_tokens=True)
    return repo_str, prefix_str, suffix_str

@profile
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name_or_path",  type=str,default="/nasdata/Model/Qwen2.5-Coder-7B", help="Path to the large model.")
    parser.add_argument("--input_dir", type=str, default="preprocessed")
    parser.add_argument("--output_dir",  type=str, default='outputs', help="Path to save the generated outputs.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Device to use (cuda or cpu).")
    parser.add_argument("--max_input_length", type=int, default=2048, help="Maximum generation length.")
    parser.add_argument("--max_crossfile_length", type=int, default=512)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--generation_type", choices=["simple", "twice", "hf_SD", "1st", "2nd"], default="simple")
    parser.add_argument("--retrieval_type", choices=["full_line", "repocoder", "resort", "simple"], default="simple")
    parser.add_argument("--without_sp", action="store_true")
    parser.add_argument("--model_type", default=None, choices=["qwen", "starcoder", "deepseek", "opc", "llama"])
    parser.add_argument("--relevant_code_num", default=20, type=int)
    parser.add_argument("--static_routing", action="store_true")
    parser.add_argument("--debug", action="store_true")
    

    args = parser.parse_args()
    
    logger = logging.getLogger(__name__)
    logger.setLevel(level=logging.INFO)
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    
    os.makedirs(args.output_dir, exist_ok=True)
    log_file = os.path.join(args.output_dir, "run.log")
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    logger.info(f"Using args: {args}")
    
    assert args.model_type
    if args.static_routing:
        assert args.generation_type == "1st"

    logger.info(f"Loading large model from {args.model_name_or_path}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path, torch_dtype=torch.bfloat16).to(args.device)
    model.eval()
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # loading parser
    PY_LANGUAGE = Language(tspython.language())
    parser = Parser(PY_LANGUAGE)

    # 调试和正式评测都先预热一次，避免首次前向计算的初始化开销影响首条样本计时。
    with torch.no_grad():
        dummy_ids = torch.randint(low=0, high=model.config.vocab_size, size=(1, 8)).to(model.device)
        model(dummy_ids, use_cache=True)
    if model.device.type == "cuda":
        # 等待异步预热完成，避免 GPU 工作延续到计时区间。
        torch.cuda.synchronize(model.device)

    num = 20
    if args.debug:
        import random
        random.seed(42)
        all_eval_examples = {
            # "repoeval_line": random.choices(load_dataset_from_path(f"preprocessed/repoeval_line-{num}.pkl"), k=350)
            "repoeval_line": random.choices(load_dataset_from_path(f"{args.input_dir}/repoeval_line-{num}.pkl"), k=100),
            # "repoeval_api_prefix": load_dataset_from_path(f"preprocessed_retrieval_twice/repoeval_api_only_prefix-{num}.pkl"),
            # "stmteval_suffix": load_dataset_from_path(f"preprocessed_retrieval_twice/stmteval_suffix-{num}.pkl"),
        }
    else:
        all_eval_examples = {
            "repoeval_line": load_dataset_from_path(f"{args.input_dir}/repoeval_line-{num}.pkl"),
            "repoeval_api": load_dataset_from_path(f"{args.input_dir}/repoeval_api-{num}.pkl"),
            "stmteval": load_dataset_from_path(f"{args.input_dir}/stmteval-{num}.pkl"),
            "stmteval_suffix": load_dataset_from_path(f"{args.input_dir}/stmteval_suffix-{num}.pkl"),
            "repoeval_line_prefix": load_dataset_from_path(f"{args.input_dir}/repoeval_line_only_prefix-{num}.pkl"),
            "repoeval_api_prefix": load_dataset_from_path(f"{args.input_dir}/repoeval_api_only_prefix-{num}.pkl"),
            "stmteval_prefix": load_dataset_from_path(f"{args.input_dir}/stmteval_only_prefix-{num}.pkl"),
            "stmteval_suffix_prefix": load_dataset_from_path(f"{args.input_dir}/stmteval_suffix_only_prefix-{num}.pkl")
        }
    
    for name,examples in tqdm(all_eval_examples.items(),desc="Formatting"):
        print(name)
        for example in examples:
            example.relevant_str, example.prefix_str, example.suffix_str = format_example(args, tokenizer, example)
            
    if args.generation_type == "1st":
        decoder = FirstSPDecoding(
            model=model,
            model_type=args.model_type, # e.g., 'deepseek', 'qwen'
            tokenizer=tokenizer,
            max_new_tokens=args.max_new_tokens,
            device=args.device,
            parser=parser,
            without_sp=args.without_sp,
            static_routing=args.static_routing
        )
    elif args.generation_type in ["simple", "twice"]:
        decoder = SingleModelDecoding(
            model=model,
            model_type=args.model_type, # e.g., 'deepseek', 'qwen'
            tokenizer=tokenizer,
            max_new_tokens=args.max_new_tokens,
            device=args.device,
            parser=parser,
            twice=args.generation_type=="twice"
        )
    else:
        decoder = SPDecoding(
            model=model,
            model_type=args.model_type, # e.g., 'deepseek', 'qwen'
            tokenizer=tokenizer,
            max_new_tokens=args.max_new_tokens,
            device=args.device,
            parser=parser,
            without_sp=args.without_sp
        )

    time_stats = {}
   
    for key, examples in tqdm(all_eval_examples.items(), desc="Generating"):
        if decoder.task != key:
            decoder.set_task(key)
            print(f"Switching to {key} task")

        time_stats[key] = {}
        results = []
        logger.info("Evaluating on {} dataset".format(key))
        save_path = f"{args.output_dir}/result/{key}/prediction.jsonl"
        if not os.path.exists(save_path):
            for example in tqdm(examples):
                sample_start_time = time.time()
                if args.generation_type == "1st":
                    idx, lines, prefix_last_line = get_draft_from_context(example.prefix, example.suffix, [c.code_content for c in example.relevant_codes])
                    if idx != -1:
                        if key == "repoeval_line" or key == "repoeval_line_prefix":
                            draft = get_stmt_draft(idx, lines, prefix_last_line, False)
                        else:
                            draft = get_stmt_draft(idx, lines, prefix_last_line, True)
                    else:
                        draft = ""
                    generated_code = decoder.generate(
                        prefix=example.prefix_str,
                        suffix=example.suffix_str,
                        relevant_str=example.relevant_str,
                        ground_truth=example.middle,
                        prompt=example.prefix,
                        small_output=draft,
                        path=example.path,
                        task_id=example.task_id,
                        flag="verified" if (draft != "" and not args.without_sp) else None
                    )
                elif args.generation_type in ["simple", "twice", "hf_SD"]:
                    generated_code = decoder.generate(
                        prefix=example.prefix_str,
                        suffix=example.suffix_str,
                        relevant_str=example.relevant_str,
                        prompt=example.prefix,
                        path=example.path,
                        task_id=example.task_id,
                        ground_truth=example.middle
                    )
                else:
                    generated_code = decoder.generate(
                        prefix=example.prefix_str,
                        suffix=example.suffix_str,
                        relevant_str=example.relevant_str,
                        prompt=example.prefix,
                        small_output=example.small_pred,
                        path=example.path,
                        task_id=example.task_id,
                        flag="verified" if (example.small_pred != "" and not args.without_sp) else None
                    )

                if args.model_type == "qwen":
                    generated_code = Qwen_truncation(generated_code)
                
                sample_end_time = time.time()
                    
                results.append({
                    "id": example.task_id,
                    "prefix": example.prefix,
                    "suffix": example.suffix,
                    "generated": generated_code,
                    "ground_truth":example.middle,
                    "time": sample_end_time - sample_start_time,
                    "small_output":example.small_pred
                }) 

            total_time = sum(result["time"] for result in results)
            avg_time_per_sample = total_time / len(results)

            time_stats[key] = {
                "total_time": total_time,
                "samples": len(examples),
                "avg_time_per_sample":avg_time_per_sample 
            }
            
            logger.info(f"Saving results to {args.output_dir}")
            
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            with open(save_path, "w", encoding="utf-8") as f:
                for result in tqdm(results,desc='Saving'):
                    f.write(json.dumps({"task_id": result["id"], "pred": result["generated"], "time":result['time'], \
                        'small_output':result['small_output'], 'ground_truth':result['ground_truth'], \
                        'prefix':result['prefix'], 'suffix':result['suffix']}) + "\n")
            if args.static_routing:
                with open(f"{args.output_dir}/result/{key}/skip_task_id.jsonl", 'w') as f:
                    json.dump(decoder.skip_task_id, f)
                    decoder.skip_task_id = []
                with open(f"{args.output_dir}/result/{key}/confidence.jsonl", 'w') as f:
                    json.dump(decoder.confidence, f)
                    decoder.confidence = {}
        results = compute_metric_stmt(f"{args.output_dir}/result/{key}", args)

        time_stats[key].update(results)


    # save the time couting
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    time_stats_path = f"{args.output_dir}/time_stats_{timestamp}.json"
    with open(time_stats_path, "w", encoding="utf-8") as f:
        json.dump(time_stats, f, indent=4)
    
    logger.info(f"Time statistics saved to {time_stats_path}")
    logger.info("Generation finished.")

if __name__ == "__main__":
    main()