import argparse
import logging
import torch
import time
import json
import os
import tree_sitter_python as tspython
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from utils.util import load_dataset_from_path, Qwen_truncation, Example, CodeBlock, encode_cross_file_context
from eval import compute_metric_stmt
from datetime import datetime
from single_decoding import SingleModelDecoding
from dual_decoding import SPDecoding
from first_SD import FirstSPDecoding
from tree_sitter import Language, Parser


def attach_drafts(local_output_dir, name, examples):
    """Attach local predictions as drafts by task ID, leaving skipped tasks without a draft."""
    folder = os.path.join(local_output_dir, "result", name)
    predictions = {}
    with open(os.path.join(folder, "prediction_truncated.jsonl"), encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            predictions[row["task_id"]] = row["pred"]
    skip_file = os.path.join(folder, "skip_task_id.jsonl")
    skipped = set()
    if os.path.exists(skip_file):
        with open(skip_file, encoding="utf-8") as stream:
            skipped = set(json.load(stream))
    for example in examples:
        example.small_pred = "" if example.task_id in skipped else predictions[example.task_id]


def format_example(args, tokenizer, example:Example):
    prefix = example.prefix
    suffix = example.suffix

    cross_file_budget = args.max_crossfile_length
        
    retrieval = example.relevant_codes
    repo_input = encode_cross_file_context(retrieval[:args.relevant_code_num], tokenizer, cross_file_budget, args)
    
    prefix_tokens = tokenizer(prefix, add_special_tokens=False)["input_ids"]
    suffix_tokens = tokenizer(suffix, add_special_tokens=False)["input_ids"]

    left_budget = args.max_input_length - len(repo_input["input_ids"]) - 4
    prefix_length = int(left_budget / 2)
    suffix_length = int(left_budget - prefix_length)
    if len(prefix_tokens) < prefix_length and len(suffix_tokens) < suffix_length:
        prefix_ids = prefix_tokens
        suffix_ids = suffix_tokens
    elif len(prefix_tokens) < prefix_length:
        prefix_ids = prefix_tokens
        suffix_length = int(left_budget - len(prefix_ids))
        suffix_ids = suffix_tokens[:suffix_length]
    elif len(suffix_tokens) < suffix_length:
        suffix_ids = suffix_tokens
        prefix_length = int(left_budget - len(suffix_ids))
        prefix_ids = prefix_tokens[-prefix_length:]
    else:
        prefix_ids = prefix_tokens[-prefix_length:]
        suffix_ids = suffix_tokens[:suffix_length]
    
    return {
        "relevant_str": tokenizer.decode(repo_input["input_ids"], skip_special_tokens=True),
        "prefix": tokenizer.decode(prefix_ids, skip_special_tokens=True),
        "suffix": tokenizer.decode(suffix_ids, skip_special_tokens=True),
    }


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
    parser.add_argument("--local_output_dir", help="First-stage output directory for 2nd generation")
    parser.add_argument("--without_sp", action="store_true")
    parser.add_argument("--model_type", default=None, choices=["qwen", "starcoder", "deepseek", "opc", "llama"])
    parser.add_argument("--relevant_code_num", default=20, type=int)
    parser.add_argument("--static_routing", action="store_true")
    parser.add_argument("--debug", action="store_true")
    

    args = parser.parse_args()
    if args.generation_type == "2nd" and not args.local_output_dir:
        parser.error("--generation_type 2nd requires --local_output_dir")
    if args.generation_type == "2nd" and os.path.realpath(args.local_output_dir) == os.path.realpath(args.output_dir):
        parser.error("Use separate local and cloud output directories")
    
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

    # Warm up before both debug and evaluation runs to exclude initialization from the first timing.
    with torch.no_grad():
        dummy_ids = torch.randint(low=0, high=model.config.vocab_size, size=(1, 8)).to(model.device)
        model(dummy_ids, use_cache=True)
    if model.device.type == "cuda":
        # Wait for GPU warmup to finish before starting the timer.
        torch.cuda.synchronize(model.device)

    num = 20
    if args.debug:
        import random
        random.seed(42)
        all_eval_examples = {
            "repoeval_line": random.choices(load_dataset_from_path(f"{args.input_dir}/repoeval_line-{num}.pkl"), k=100),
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
    
    progress = tqdm(all_eval_examples.items(), desc="Formatting")
    for name, examples in progress:
        progress.set_description(f"Formatting {name}")
        if args.generation_type == "2nd":
            attach_drafts(args.local_output_dir, name, examples)
        for example in examples:
            example.model_inputs = format_example(args, tokenizer, example)
            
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
   
    progress = tqdm(all_eval_examples.items(), desc="Generating")
    for key, examples in progress:
        progress.set_description(f"Generating {key}")
        if decoder.task != key:
            decoder.set_task(key)

        time_stats[key] = {}
        results = []
        logger.info("Evaluating on {} dataset".format(key))
        save_path = f"{args.output_dir}/result/{key}/prediction.jsonl"
        if not os.path.exists(save_path):
            for example in tqdm(examples):
                sample_start_time = time.time()
                if args.generation_type == "1st":
                    generated_code = decoder.generate(
                        **example.model_inputs,
                        prompt=example.prefix,
                        draft_suffix=example.suffix,
                        related_code=[c.code_content for c in example.relevant_codes],
                        path=example.path,
                        task_id=example.task_id,
                    )
                elif args.generation_type in ["simple", "twice", "hf_SD"]:
                    generated_code = decoder.generate(
                        **example.model_inputs,
                        prompt=example.prefix,
                        path=example.path,
                        task_id=example.task_id,
                        ground_truth=example.middle
                    )
                else:
                    generated_code = decoder.generate(
                        **example.model_inputs,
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