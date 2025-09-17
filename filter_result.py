import argparse
import json
import pickle

bn_names = [
    "repoeval_line", "repoeval_api", "stmteval", "stmteval_suffix",
    "repoeval_line_prefix", "repoeval_api_prefix", "stmteval_prefix", "stmteval_suffix_prefix"
]

preprocessed_names = [
    "repoeval_line", "repoeval_api", "stmteval", "stmteval_suffix",
    "repoeval_line_only_prefix", "repoeval_api_only_prefix",
    "stmteval_only_prefix", "stmteval_suffix_only_prefix"
]

retrieval_names = [
    "repoeval_line_retrieval_time.json", "repoeval_api_retrieval_time.json", "stmt_line_retrieval_time.json", "stmt_suffix_retrieval_time.json",
    "repoeval_line_retrieval_time.json", "repoeval_api_retrieval_time.json", "stmt_line_retrieval_time.json", "stmt_suffix_retrieval_time.json"
]

local_task_id = {}


def load_predictions(path, bn):
    """reading data"""
    pred_file = f"{path}/result/{bn}/prediction_truncated.jsonl"
    exact_file = f"{path}/result/{bn}/exact_match_idx.jsonl"
    detailed_file = f"{path}/result/{bn}/detailed_results.json"

    predictions = {}
    with open(pred_file, "r") as f:
        for line in f:
            js = json.loads(line)
            predictions[js["task_id"]] = {
                "pred": js["pred"],
                "time": js["time"]
            }
            
    with open(detailed_file, 'r') as f:
        for line in f:
            js = json.loads(line)
            predictions[js["task_id"]]["es"] = js["es"]

    correct = set()
    with open(exact_file, "r") as f:
        for line in f:
            correct.add(line.strip())

    return predictions, correct


def build_local_task_id(small_result_path:str):
    """Construct local_task_id: which samples will go through the small model first"""
    for dn, bn in zip(preprocessed_names, bn_names):
        with open(f"preprocessed/{dn}-20.pkl", 'rb') as f:
            examples = pickle.load(f)

        with open(f"{small_result_path}/result/{bn}/skip_task_id.jsonl", 'rb') as f:
            skip_task_id = json.load(f)
        
        save_task_id = set()
        for example in examples:
            if example.task_id not in skip_task_id:
                save_task_id.add(example.task_id)
        local_task_id[dn] = save_task_id


def evaluate(small_result_path, MCCom_result_path, large_result_path, net_latency=0.2):
    time_dict, em_dict, es_dict, cloud_call = {}, {}, {}, {}

    for bn, dn, rn in zip(bn_names, preprocessed_names, retrieval_names):
        with open(f"preprocessed/{dn}-20.pkl", "rb") as f:
            examples = pickle.load(f)
        
        with open(f"retrieval_time/{rn}", 'r') as f:
            time_record = json.load(f)

        # Result collection
        small_result, small_correct = load_predictions(small_result_path, bn)
        com_result, com_correct     = load_predictions(MCCom_result_path, bn)
        large_result, large_correct = load_predictions(large_result_path, bn)

        large_time = [v["time"] + net_latency for v in large_result.values()]

        # metrics
        total_time = filter_total_time = 0
        total_correct = filter_total_correct = 0
        com_call = filter_call = 0
        com_es = filter_es = 0

        for example in examples:
            tid = example.task_id
            # time

            if tid in small_correct:
                total_time += small_result[tid]["time"]
            else:
                com_call += 1
                total_time += small_result[tid]["time"] + net_latency + com_result[tid]["time"] + time_record[tid]

            # accuracy
            if tid in small_correct:
                total_correct += 1
                com_es += small_result[tid]["es"]
            elif tid in com_correct:
                total_correct += 1
                com_es += com_result[tid]["es"]
            else:
                com_es += com_result[tid]["es"]

        # Metrics summary
        def fmt(num, total): return f"{round(num / total, 4)}"

        em_dict[dn] = {
            "large": fmt(len(large_correct), len(large_time)),
            "com": fmt(total_correct, len(large_time)),
        }
        es_dict[dn] = {
            "large": fmt(sum(v["es"] for v in large_result.values()), len(large_time)),
            "com": fmt(com_es, len(large_time)),
        }
        cloud_call[dn] = {
            "large": str(len(large_time)),
            "com": str(com_call),
            "local_task": str(len(local_task_id[dn]))
        }
        
        time_dict[dn] = {
            "large": fmt(sum(large_time), len(large_time)),
            "com": fmt(total_time, len(large_time))
        }

    # Print the final result
    print("===\ntime")
    for dn in preprocessed_names:
        print(f'{dn.ljust(30)} | large:{time_dict[dn]["large"]} | '
              f'mccom:{time_dict[dn]["com"]} | ')
    
    print("===\nem")
    for dn in preprocessed_names:
        print(f'{dn.ljust(30)} | large:{em_dict[dn]["large"]} | '
              f'mccom:{em_dict[dn]["com"]} | ')

    print("===\nes")
    for dn in preprocessed_names:
        print(f'{dn.ljust(30)} | large:{es_dict[dn]["large"]} | '
              f'mccom:{es_dict[dn]["com"]} | ')

    print("===\ncloud call")
    for dn in preprocessed_names:
        print(f'{dn.ljust(30)} | large:{cloud_call[dn]["large"]} | '
              f'mccom:{cloud_call[dn]["com"]} | '
              f'local_task:{cloud_call[dn]["local_task"]}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-S", "--small_result_path", required=True, help="Path: Small model result folder")
    parser.add_argument("-M", "--mccom_result_path", required=True, help="Path: MCCom large model result folder")
    parser.add_argument("-L", "--large_result_path", required=True, help="Path: Large model only result folder")
    args = parser.parse_args()

    build_local_task_id(args.small_result_path)
    evaluate(args.small_result_path, args.mccom_result_path, args.large_result_path)


if __name__ == "__main__":
    main()
