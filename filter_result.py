import argparse
import csv
import logging
import json
import pickle
from pathlib import Path

bn_names = [
    "repoeval_line", "repoeval_api", "stmteval", "stmteval_suffix",
    "repoeval_line_prefix", "repoeval_api_prefix", "stmteval_prefix", "stmteval_suffix_prefix"
]

preprocessed_names = [
    "repoeval_line", "repoeval_api", "stmteval", "stmteval_suffix",
    "repoeval_line_only_prefix", "repoeval_api_only_prefix",
    "stmteval_only_prefix", "stmteval_suffix_only_prefix"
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
    rows = []

    for bn, dn in zip(bn_names, preprocessed_names):
        with open(f"preprocessed/{dn}-20.pkl", "rb") as f:
            examples = pickle.load(f)
        
        # Result collection
        small_result, small_correct = load_predictions(small_result_path, bn)
        com_result, com_correct     = load_predictions(MCCom_result_path, bn)
        large_result, large_correct = load_predictions(large_result_path, bn)

        large_time = [v["time"] + net_latency for v in large_result.values()]

        ids = {example.task_id for example in examples}
        if len(ids) != len(examples) or any(set(result) != ids for result in
                                            (small_result, com_result, large_result)):
            raise ValueError(f"Prediction IDs do not match the dataset for {dn}")
        # Static routing takes precedence over simulated user acceptance.
        accepted = local_task_id[dn] & small_correct
        cloud = ids - accepted
        com_call = len(cloud)
        total_correct = len(accepted) + len(cloud & com_correct)
        total_time = sum(small_result[tid]["time"] for tid in ids)
        total_time += sum(net_latency + com_result[tid]["time"] for tid in cloud)
        com_es = sum(small_result[tid]["es"] for tid in accepted)
        com_es += sum(com_result[tid]["es"] for tid in cloud)

        count = len(ids)
        rows.append({
            "dataset": dn,
            "large_time_s": round(sum(large_time) / count, 4),
            "mccom_time_s": round(total_time / count, 4),
            "large_em": round(len(large_correct) / count, 4),
            "mccom_em": round(total_correct / count, 4),
            "large_es": round(sum(v["es"] for v in large_result.values()) / count, 4),
            "mccom_es": round(com_es / count, 4),
            "large_cloud_calls": count,
            "mccom_cloud_calls": com_call,
            "local_task": len(local_task_id[dn]),
        })

    for title, metric in (("time", "time_s"), ("em", "em"), ("es", "es"), ("cloud call", "cloud_calls")):
        print(f"===\n{title}")
        for row in rows:
            extra = f'local_task:{row["local_task"]}' if metric == "cloud_calls" else ""
            print(f'{row["dataset"]:<30} | large:{row["large_" + metric]} | '
                  f'mccom:{row["mccom_" + metric]} | {extra}')
    return rows


def save_summary(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    logging.info("Saved evaluation summary to %s", path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-S", "--small_result_path", required=True, help="Path: Small model result folder")
    parser.add_argument("-M", "--mccom_result_path", required=True, help="Path: MCCom large model result folder")
    parser.add_argument("-L", "--large_result_path", required=True, help="Path: Large model only result folder")
    parser.add_argument("--output_csv", type=Path, help="Summary CSV (default: <mccom_result_path>/summary.csv)")
    args = parser.parse_args()

    build_local_task_id(args.small_result_path)
    rows = evaluate(args.small_result_path, args.mccom_result_path, args.large_result_path)
    save_summary(rows, args.output_csv or Path(args.mccom_result_path) / "summary.csv")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    main()
