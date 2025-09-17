import torch
from transformers import StoppingCriteriaList

from utils.eval_util import is_parse_valid
from utils.util import greedy_generate
from utils.decoding_strategy import Decoding
from utils.stopping_criteria import QwenStoppingCriteria, PythonLineStoppingCriteria, PythonStatementStoppingCriteria

class SPDecoding(Decoding):
    def __init__(self, model, model_type, tokenizer, max_new_tokens, device, parser, without_sp=False):
        super().__init__(model, model_type, tokenizer, max_new_tokens, device, parser, without_sp)
    
    @torch.no_grad()
    def generate(self, prefix="", suffix="", relevant_str="", **kwargs):
        small_output = kwargs["small_output"]
        flag = kwargs["flag"]
        repo_name = kwargs["task_id"].split("/")[0]
        
        # Prepare the input for speculative sampling and the normal input
        large_input_ids = self.prepare_input(relevant_str, prefix, suffix, repo_name, kwargs["path"], small_output)
        origin_large_input_ids = self.prepare_input(relevant_str, prefix, suffix, repo_name, kwargs["path"])
        small_output_tokens = self.prepare_draft_tokens(small_output)
        small_output_index = origin_large_input_ids.shape[1]
        
        if flag == 'verified' and not self.without_sp:
            outputs = self.model(large_input_ids, use_cache=True)
            logits = outputs.logits
            kv_cache = outputs.past_key_values
            small_end_index = small_output_index + len(small_output_tokens)

            # Get the predicted token at each position
            pred_tokens = torch.argmax(logits[0, small_output_index-1:small_end_index], dim=-1)
            
            mismatch = (pred_tokens[:-1] != small_output_tokens).nonzero(as_tuple=True)
            if mismatch[0].numel() > 0:
                mismatch_pos = mismatch[0][0].item()
                large_input_ids = pred_tokens[mismatch_pos:mismatch_pos+1].unsqueeze(0)
                kv_cache = [
                    (k[:, :, :len(origin_large_input_ids[0]) + mismatch_pos], v[:, :, :len(origin_large_input_ids[0]) + mismatch_pos]) for k, v in kv_cache
                ]
            else:
                mismatch_pos = len(small_output_tokens)
                kv_cache = [
                    (k[:, :, :len(large_input_ids[0])], v[:, :, :len(large_input_ids[0])]) for k, v in kv_cache
                ]
                large_input_ids = pred_tokens[-1:].unsqueeze(0)
            
            max_new_tokens = self.max_new_tokens - mismatch_pos
            if max_new_tokens <= 0:
                max_new_tokens = 1
        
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
            if (large_input_ids == self.tokenizer.eos_token_id).any():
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
            else:
                new_text = greedy_generate(self.model, self.tokenizer, large_input_ids, max_new_tokens, kv_cache, stopping_criteria)
            final_output = valid_small_output + new_text
        else:
            if self.task == "repoeval_line" or self.task == "repoeval_line_prefix":
                criteria_list = [PythonLineStoppingCriteria(self.tokenizer, origin_large_input_ids.shape[1], self.NL_list, self.model.device)]
            else:
                criteria_list = [PythonStatementStoppingCriteria(self.tokenizer, kwargs["prompt"], large_input_ids.shape[1], self.parser, self.NL_list, self.model.device)]
            if self.model_type == "qwen":
                criteria_list.append(QwenStoppingCriteria(self.model.device))
            stopping_criteria = StoppingCriteriaList(criteria_list)
            
            attention_mask = torch.ones_like(origin_large_input_ids).to(self.device)
            outputs = self.model.generate(
                origin_large_input_ids,
                attention_mask=attention_mask,  # Add attention mask
                max_new_tokens=self.max_new_tokens,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                do_sample=False,
                tokenizer=self.tokenizer,
                stopping_criteria=stopping_criteria
            )
            generated_tokens = outputs[0]
            input_tokens = origin_large_input_ids[0]

            # Find the starting position of the generated text relative to the input text.
            new_tokens = generated_tokens[len(input_tokens):]

            # Use the tokenizer to decode only the new tokens.
            new_text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
            final_output = new_text

        return final_output
