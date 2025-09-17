import torch
import torch.nn.functional as F
import os
import json
from transformers import StoppingCriteriaList

from utils.eval_util import is_parse_valid
from utils.decoding_strategy import Decoding
from utils.stopping_criteria import QwenStoppingCriteria, PythonLineStoppingCriteria, PythonStatementStoppingCriteria

@torch.no_grad()
def greedy_generate(model, tokenizer, input_ids, max_new_tokens, past_key_values, stopping_criteria, alpha=0.6, skip=False):
    model.eval()

    generated = input_ids.clone()
    next_token = input_ids
    eos_token_id = tokenizer.eos_token_id

    all_probs = []  # Store the probability distribution at each step
    avg_prob = None

    for i in range(max_new_tokens):
        # Input only the previous token, while passing in the past_key_values
        outputs = model(next_token, use_cache=True, past_key_values=past_key_values)
        next_token_logits = outputs.logits[:, -1, :]
        past_key_values = outputs.past_key_values

        probs = F.log_softmax(next_token_logits, dim=-1)

        # Save the probability distribution of the current step
        if skip and len(all_probs) < 3:
            all_probs.append(probs[0])

        # Greedy selection
        next_token = torch.argmax(next_token_logits, dim=-1).unsqueeze(-1)
        generated = torch.cat([generated, next_token], dim=-1)

        # Stopping condition
        if (next_token == eos_token_id).any() or stopping_criteria(generated, next_token_logits):
            break
        
        if skip and len(all_probs) == 3:
            skip = False
            all_probs = torch.stack(all_probs, dim=0)
            max_log_prob, _ = torch.max(all_probs, dim=-1)
            max_prob = torch.exp(max_log_prob)
            avg_prob = max_prob.mean()
            if avg_prob < 0.8:
                generated = None
                break
    
    if skip:
        all_probs = torch.stack(all_probs, dim=0)
        max_log_prob, _ = torch.max(all_probs, dim=-1)
        max_prob = torch.exp(max_log_prob)
        avg_prob = max_prob.mean()
    
    return generated, avg_prob

class FirstSPDecoding(Decoding):
    def __init__(self, model, model_type, tokenizer, max_new_tokens, device, parser, without_sp=False, **kwargs):
        super().__init__(model, model_type, tokenizer, max_new_tokens, device, parser, without_sp)
        self.skip_task_id = []
        self.confidence = {}
        self.static_routing = kwargs["static_routing"]
        
    def save_prob_information(self, prob_information, task_id):
        save_dir = os.path.join("cache", self.task, task_id)
        os.makedirs(save_dir, exist_ok=True)

        if prob_information.get("draft_prob") is not None:
            torch.save(torch.Tensor(prob_information["draft_prob"]), os.path.join(save_dir, "draft_prob.pt"))
            mismatch_path = os.path.join(save_dir, "mismatch.json")
            with open(mismatch_path, "w") as f:
                json.dump({"mismatch": int(prob_information["mismatch"])}, f)

        if prob_information.get("generate_prob") is not None:
            torch.save(torch.Tensor(prob_information["generate_prob"]), os.path.join(save_dir, "generate_prob.pt"))
        
    def generate(self, prefix="", suffix="", relevant_str="", **kwargs):
        small_output = kwargs["small_output"]
        flag = kwargs["flag"]
        repo_name = kwargs["task_id"].split("/")[0]
        
        # Prepare the input for speculative sampling and the normal input
        large_input_ids = self.prepare_input(relevant_str, prefix, suffix, repo_name, kwargs["path"], small_output)
        origin_large_input_ids = self.prepare_input(relevant_str, prefix, suffix, repo_name, kwargs["path"])
        small_output_tokens = self.prepare_draft_tokens(small_output)
        small_output_index = origin_large_input_ids.shape[1]
        
        with torch.no_grad():
            if flag == 'verified':
                outputs = self.model(large_input_ids, use_cache=True)
                logits = outputs.logits
                
                small_end_index = small_output_index + len(small_output_tokens)
                
                kv_cache = outputs.past_key_values
                draft_cache = [
                    (k[:, :, :len(large_input_ids[0])], v[:, :, :len(large_input_ids[0])]) for k, v in kv_cache
                ]
                
                # Get the predicted token at each position
                pred_tokens = torch.argmax(logits[0, small_output_index-1:small_end_index], dim=-1)
                draft_input_ids = pred_tokens[-1:].unsqueeze(0)
                
                mismatch = (pred_tokens[:-1] != small_output_tokens).nonzero(as_tuple=True)
                if mismatch[0].numel() > 0:
                    mismatch_pos = mismatch[0][0].item()
                    large_input_ids = pred_tokens[mismatch_pos:mismatch_pos+1].unsqueeze(0)
                    kv_cache = [
                        (k[:, :, :len(origin_large_input_ids[0]) + mismatch_pos], v[:, :, :len(origin_large_input_ids[0]) + mismatch_pos]) for k, v in kv_cache
                    ]
                else:
                    mismatch_pos = len(small_output_tokens)
                    kv_cache = draft_cache
                    large_input_ids = draft_input_ids
    
                max_new_tokens = max(self.max_new_tokens - mismatch_pos, 1)
                # Verify whether it is necessary to directly call the cloud model
                probs = torch.softmax(logits[0, small_output_index-1:min(small_output_index+mismatch_pos, small_output_index+2)], dim=-1)
                max_probs = torch.max(probs, dim=-1).values
                avg_probs = max_probs.mean()
                self.confidence[kwargs["task_id"]] = avg_probs.item()
                if self.static_routing and avg_probs < 0.8:
                    self.skip_task_id.append(kwargs["task_id"])
                    return small_output
            
                valid_small_output = self.tokenizer.decode(small_output_tokens[:mismatch_pos], skip_special_tokens=True)
                if self.task == "repoeval_line" or self.task == "repoeval_line_prefix":
                    criteria_list = [PythonLineStoppingCriteria(self.tokenizer, 0, self.NL_list, self.model.device)]
                else:
                    prompt = kwargs["prompt"] + valid_small_output
                    criteria_list = [PythonStatementStoppingCriteria(self.tokenizer, prompt, 0, self.parser, self.NL_list, self.model.device)]
                if self.model_type == "qwen":
                    criteria_list.append(QwenStoppingCriteria(self.model.device))
                stopping_criteria = StoppingCriteriaList(criteria_list)
                
                # If the large model has already output the termination token, stop generating further.
                if large_input_ids.item() == self.tokenizer.eos_token_id:
                    return valid_small_output
                
                # If the content being verified already meets the stopping condition, stop generating further.
                if valid_small_output.endswith("\n"):
                    if self.task == "repoeval_line" or self.task == "repoeval_line_prefix":
                        return valid_small_output
                    else:
                        if is_parse_valid(self.parser, prompt):
                            return valid_small_output
                
                # If not satisfied, proceed to the next check.
                if stopping_criteria(large_input_ids, None):
                    # If the token from the large model that is inconsistent satisfies the condition, generation can also be skipped.
                    new_text = self.tokenizer.decode(large_input_ids[0], skip_special_tokens=True)
                    final_output = valid_small_output + new_text
                else:
                    output, _ = greedy_generate(self.model, self.tokenizer, large_input_ids, max_new_tokens - 1, kv_cache, stopping_criteria)
                    new_text = self.tokenizer.decode(output[0, :], skip_special_tokens=True)
                    final_output = valid_small_output + new_text
            else:
                if self.task == "repoeval_line" or self.task == "repoeval_line_prefix":
                    criteria_list = [PythonLineStoppingCriteria(self.tokenizer, origin_large_input_ids.shape[1], self.NL_list, self.model.device)]
                else:
                    criteria_list = [PythonStatementStoppingCriteria(self.tokenizer, kwargs["prompt"], origin_large_input_ids.shape[1], self.parser, self.NL_list, self.model.device)]
                if self.model_type == "qwen":
                    criteria_list.append(QwenStoppingCriteria(self.model.device))
                stopping_criteria = StoppingCriteriaList(criteria_list)
                outputs, avg_probs = greedy_generate(self.model, self.tokenizer, origin_large_input_ids, self.max_new_tokens, None, stopping_criteria, skip=self.static_routing)
                self.confidence[kwargs["task_id"]] = avg_probs.item()
                if outputs is not None:
                    final_output = self.tokenizer.decode(outputs[0, origin_large_input_ids.shape[-1]:], skip_special_tokens=True)
                else:
                    self.skip_task_id.append(kwargs["task_id"])
                    final_output = ""
        return final_output
