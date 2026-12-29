"""From-scratch ms-swift run. Use bash training/run_plain.sh smoke or train."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from swift.model import get_model_processor
from swift.template import get_template
from swift.trainers import Seq2SeqTrainer, Seq2SeqTrainingArguments
from transformers import PreTrainedTokenizerFast, set_seed

from .gated import GatedLlamaForCausalLM, architecture
from .plain_bbpe import ROOT, TAGS, SEED
from .plain_data import BUDGET, paths

STEP = 262144


class Packs(torch.utils.data.Dataset):
    """One item is one microbatch. Preserve whole documents and reset each position."""
    def __init__(self, preview, micro, budget, boundless=False):
        root, model = paths(boundless)
        folder = root / ('preview' if preview else 'train')
        meta = json.loads((folder/'manifest.json').read_text())
        assert meta['preview'] == preview and (preview or len(meta['files']) == 144)
        assert meta['sha'] == hashlib.sha256(model.read_bytes()).hexdigest()
        self.blobs = []
        rows = []
        for i, stem in enumerate(meta['files']):
            with np.load(folder/f'{stem}.npz') as data:
                assert str(data['sha']) == meta['sha']
                sizes = data['sizes'].astype(np.int64)
            self.blobs.append(np.memmap(folder/f'{stem}.bin', dtype='<u2', mode='r'))
            assert len(self.blobs[-1]) == sizes.sum()
            rows.append(np.column_stack([np.full_like(sizes, i), sizes.cumsum()-sizes, sizes]))
        self.rows = np.concatenate(rows)
        np.random.default_rng(SEED).shuffle(self.rows)
        cumulative = np.cumsum(self.rows[:, 2]-1)
        assert cumulative[-1] == meta['targets'] >= budget
        # Evenly distribute the final partial update across all ranks.
        count = math.ceil(budget / STEP)
        stops = np.arange(count * (STEP // micro)) * micro
        last = STEP // micro
        stops[-last:] = np.linspace((count-1)*STEP, budget, last, endpoint=False, dtype=np.int64)
        self.edges = np.r_[0, cumulative.searchsorted(np.r_[stops[1:], budget]) + 1]
        assert np.all(np.diff(self.edges) > 0)
        self.excess = int(cumulative[self.edges[-1]-1] - budget)

    def __len__(self):
        return len(self.edges)-1

    def __getitem__(self, index):
        batch = self.rows[self.edges[index]:self.edges[index+1]]
        ids = np.concatenate([self.blobs[i][s:s+n] for i,s,n in batch])
        lengths = batch[:,2]
        cu = np.r_[0, lengths.cumsum()]
        positions = np.arange(len(ids)) - np.repeat(cu[:-1], lengths)
        labels = ids.astype(np.int64)
        labels[cu[:-1]] = -100
        if index == len(self)-1 and self.excess:
            labels[-self.excess:] = -100
        offsets = torch.tensor(cu, dtype=torch.int32)
        return dict(input_ids=torch.tensor(ids[None], dtype=torch.long),
                    position_ids=torch.from_numpy(positions[None]), labels=torch.from_numpy(labels[None]),
                    cu_seq_lens_q=offsets, cu_seq_lens_k=offsets,
                    max_length_q=int(lengths.max()), max_length_k=int(lengths.max()))


class Trainer(Seq2SeqTrainer):
    def _get_data_collator(self, args, template):
        return lambda items: items[0]


def setup(boundless=False):
    root, model = paths(boundless)
    config = architecture()
    folder = root/'processor'
    config.save_pretrained(folder)
    specials = dict(unk_token=TAGS[0], bos_token=TAGS[1], eos_token=TAGS[2],
                    pad_token=TAGS[3], additional_special_tokens=TAGS[4:], model_max_length=2048)
    if boundless:
        from .boundless_tokenizer import BoundlessTokenizer
        tok = BoundlessTokenizer(str(model), **specials)
    else:
        tok = PreTrainedTokenizerFast(tokenizer_file=str(model), **specials)
    assert len(tok) == config.vocab_size
    tok.save_pretrained(folder)


def run(a):
    rank = int(os.environ.get('LOCAL_RANK', 0))
    torch.cuda.set_device(rank)
    world = int(os.environ.get('WORLD_SIZE', 1))
    micro = a.batch * 2048
    assert STEP % (world * micro) == 0
    accum = STEP // (world * micro)
    budget = STEP * a.smoke if a.smoke else BUDGET
    root, _ = paths(a.boundless)
    dataset = Packs(bool(a.smoke), micro, budget, a.boundless)
    set_seed(SEED)
    cfg = architecture()
    cfg._attn_implementation = 'flash_attention_2'
    model = GatedLlamaForCausalLM(cfg)
    params = sum(p.numel() for p in model.parameters())
    assert params == 121037568, params
    assert model.lm_head.weight is model.model.embed_tokens.weight
    _, processor = get_model_processor(str(root/'processor'), model_type='llama',
        load_model=False, download_model=False, torch_dtype=torch.float32)
    model.model_dir = str(root/'processor')
    model.model_meta, model.model_info = processor.model_meta, processor.model_info
    template = get_template(processor, template_type='llama', use_chat_template=False,
                            max_length=2048, loss_scale='default')
    template.set_mode('train')
    args = Seq2SeqTrainingArguments(
        output_dir=str(a.output), tuner_type='full', per_device_train_batch_size=1,
        gradient_accumulation_steps=accum, gradient_checkpointing=False,
        learning_rate=0. if a.smoke else 6e-4, weight_decay=.1, adam_beta1=.9, adam_beta2=.95,
        optim='adamw_torch_fused', max_grad_norm=1., bf16=True, tf32=True,
        lr_scheduler_type='cosine_with_min_lr', lr_scheduler_kwargs={'min_lr_rate': .1},
        warmup_steps=0 if a.smoke else 300, max_steps=math.ceil(budget/STEP),
        logging_steps=1 if a.smoke else 10, save_strategy='no' if a.smoke else 'steps',
        save_steps=500, save_total_limit=3, eval_strategy='no', seed=SEED, data_seed=SEED,
        train_dataloader_shuffle=False, report_to=[], check_model=False, dataloader_num_workers=0,
        ddp_find_unused_parameters=False, remove_unused_columns=False, use_logits_to_keep=False,
        average_tokens_across_devices=True, disable_tqdm=True)
    trainer = Trainer(model=model, args=args, template=template, train_dataset=dataset)
    print(f'{params=} {budget=} {micro=} {accum=} {world=}', flush=True)
    if a.smoke:
        before = [p.detach().cpu().clone() for p in model.parameters()]
    trainer.train(resume_from_checkpoint=a.resume)
    if a.smoke:
        assert all(torch.equal(w,p.detach().cpu()) for w,p in zip(before,model.parameters()))
        print('Smoke passed, unchanged weights. Peak MiB', torch.cuda.max_memory_allocated()//2**20)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resume')
    parser.add_argument('--boundless', action='store_true')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--train', action='store_true')
    mode.add_argument('--smoke', type=int, choices=range(1, 21))
    options = parser.parse_args()
    try:
        run(options)
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
