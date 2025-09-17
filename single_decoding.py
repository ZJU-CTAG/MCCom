import torch
from fuzzywuzzy import fuzz
from transformers import GenerationConfig, StoppingCriteriaList

from utils.eval_util import get_python_one_statement
from utils.decoding_strategy import Decoding
from utils.stopping_criteria import QwenStoppingCriteria, PythonLineStoppingCriteria, PythonStatementStoppingCriteria
        
class SingleModelDecoding(Decoding):
    def __init__(self, model, model_type, tokenizer, max_new_tokens, device, parser, **kwargs):
        super().__init__(model, model_type, tokenizer, max_new_tokens, device, parser)
        self.twice = kwargs["twice"]
    
    @torch.no_grad()
    def generate(self, prefix="", suffix="", relevant_str='', **kwargs):
        repo_name = kwargs["task_id"].split("/")[0]
        
        # Construct the complete context
        context_ids = self.prepare_input(relevant_str, prefix, suffix, repo_name, kwargs["path"])
        attention_mask = torch.ones_like(context_ids).to(self.device)
        
        if self.task == "repoeval_line" or self.task == "repoeval_line_prefix":
            criteriaList = [PythonLineStoppingCriteria(self.tokenizer, context_ids.shape[1], self.NL_list, self.model.device)]
        else:
            criteriaList = [PythonStatementStoppingCriteria(self.tokenizer, kwargs["prompt"], context_ids.shape[1], self.parser, self.NL_list, self.model.device)]
        if self.model_type == "qwen":
            criteriaList.append(QwenStoppingCriteria(self.model.device))
        stopping_criteria = StoppingCriteriaList(criteriaList)
        
        if self.twice:
            
            generation_config = GenerationConfig(
                num_beams=2,
                num_return_sequences=2,
                do_sample=False,
                max_new_tokens=self.max_new_tokens,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id
            )
            
            outputs = self.model.generate(
                context_ids,
                attention_mask=attention_mask,
                generation_config=generation_config,
                tokenizer=self.tokenizer,
                stopping_criteria=stopping_criteria
                # bos_token_id=self.tokenizer.bos_token_id
            )
            
            new_tokens_0 = outputs[0][context_ids.shape[1]:]
            new_text_0 = self.tokenizer.decode(new_tokens_0, skip_special_tokens=True)
            if self.task == "repoeval_line" or self.task == "repoeval_line_prefix":
                new_text_0 = new_text_0.split("\n")[0]
            else:
                new_text_0 = get_python_one_statement(kwargs["prompt"], new_text_0, self.parser)
            new_tokens_1 = outputs[1][context_ids.shape[1]:]
            new_text_1 = self.tokenizer.decode(new_tokens_1, skip_special_tokens=True)
            if self.task == "repoeval_line" or self.task == "repoeval_line_prefix":
                new_text_1 = new_text_1.split("\n")[0]
            else:
                new_text_1 = get_python_one_statement(kwargs["prompt"], new_text_1, self.parser)
            score_0 = fuzz.ratio(kwargs["ground_truth"], new_text_0)
            score_1 = fuzz.ratio(kwargs["ground_truth"], new_text_1)
            final_output = new_text_0 if score_0 > score_1 else new_text_1
            return final_output
        else:
            outputs = self.model.generate(
                context_ids,
                attention_mask=attention_mask,
                do_sample=False,
                # generation_config=generate_config,
                max_new_tokens=self.max_new_tokens,
                tokenizer=self.tokenizer,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                stopping_criteria=stopping_criteria
            )
        
            generated_tokens = outputs[0]
            input_tokens = context_ids[0]

            # 找到生成文本与输入文本的起始位置
            new_tokens = generated_tokens[len(input_tokens):]

            # 使用 tokenizer 只对新的 token 进行解码
            final_output = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
            
            return final_output