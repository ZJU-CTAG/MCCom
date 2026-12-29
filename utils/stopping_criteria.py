import torch
from transformers import StoppingCriteria
from utils.eval_util import is_parse_valid

class PythonStatementStoppingCriteria(StoppingCriteria):
    def __init__(self, tokenizer, prompt, input_ids_len, parser, NL_list:list[int], device:str=None):
        self.tokenizer = tokenizer
        self.prompt = prompt
        self.input_ids_len = input_ids_len  # The token length of the original prompt
        self.parser = parser
        self.NL_list = torch.tensor(NL_list, device=device if device else "cuda")

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        if input_ids.shape[0] > 1:
            for seq in input_ids:
                # Get the newly generated part (excluding the prompt)
                generated_ids = seq[self.input_ids_len:]
                new_text:str = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
                
                # At least one complete line must be generated before it is accepted.
                if "\n" not in new_text:
                    return False
                
                code = self.prompt
                new_text_lines = new_text.splitlines(keepends=True)
                parse_valid = False
                for line in new_text_lines:
                    code = code + line
                    if is_parse_valid(self.parser, code):
                        parse_valid = True
                        break
                
                # This branch has still not generated a statement that can be correctly parsed and requires further generation.
                if not parse_valid:
                    return False
            
            # If exiting the loop, it indicates that all branches have produced statements that can be correctly parsed, and generation can be concluded.
            return True
        else:
            # Check whether a line break has occurred
            if not torch.isin(input_ids[0, -1], self.NL_list):
                return False
            
            generated_ids = input_ids[0, self.input_ids_len:]
            new_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)

            if is_parse_valid(self.parser, self.prompt + new_text):
                return True
            else:
                return False
        
class PythonLineStoppingCriteria(StoppingCriteria):
    def __init__(self, tokenizer, input_ids_len, NL_list:list[int], device:str=None):
        self.tokenizer = tokenizer
        self.input_ids_len = input_ids_len
        self.NL_list = torch.tensor(NL_list, device=device if device else "cuda")

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        if input_ids.shape[0] > 1:
            for seq in input_ids:
                generated_ids = seq[self.input_ids_len:]
                new_text:str = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
                
                if "\n" not in new_text:
                    return False
            
            return True        
        else:
            if not torch.isin(input_ids[0, -1], self.NL_list):
                return False
            
            return True

QWEN_STOP_IDS = (151659, 151660, 151661, 151662, 151664)


class QwenStoppingCriteria(StoppingCriteria):
    def __init__(self, device:str=None):
        super().__init__()
        self.stop_tokens_ids = torch.tensor(QWEN_STOP_IDS, device=device if device else "cuda")
    
    def __call__(self, input_ids, scores, **kwargs):
        if input_ids.shape[0] == 1 and torch.isin(input_ids[0, -1], self.stop_tokens_ids):
            return True
        else:
            return False