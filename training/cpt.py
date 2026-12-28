"""ms-swift middle-only SFT on already-tokenized examples. No chat formatting."""
import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np
import torch
from swift.model import get_model_processor
from swift.template import get_template
from swift.trainers import Seq2SeqTrainer, Seq2SeqTrainingArguments

from .codec import Codec, MODEL, RULES
from .prepare import FORMAT, middle_labels


class Shards(torch.utils.data.Dataset):
    def __init__(self, folder, validation=False):
        self.buffers = []
        lengths, indices, offsets = [], [], []
        for path in sorted(folder.glob('*.npz')):
            with np.load(path) as index:
                size = index['lengths']
                mask = index['validation'] == validation
                lengths.append(size[mask])
                indices.append(np.full(mask.sum(), len(self.buffers), dtype=np.uint16))
                offsets.append((np.cumsum(size, dtype=np.int64) - size)[mask])
            blob = path.with_suffix('.bin')
            assert blob.stat().st_size == 2 * int(size.sum())
            self.buffers.append(np.memmap(blob, dtype='<u2', mode='r') if blob.stat().st_size else None)
        self.lengths = np.concatenate(lengths).astype(np.int32)
        self.indices = np.concatenate(indices)
        self.offsets = np.concatenate(offsets)

    def __len__(self):
        return len(self.lengths)

    def __getitem__(self, index):
        if index == 'lengths':
            return self.lengths
        start = self.offsets[index]
        ids = self.buffers[self.indices[index]][start:start + self.lengths[index]].tolist()
        return {'input_ids': ids, 'labels': middle_labels(ids)}


class Trainer(Seq2SeqTrainer):
    def _save(self, output_dir=None, state_dict=None):
        super()._save(output_dir, state_dict)
        folder = Path(output_dir or self.args.output_dir)
        shutil.copyfile(self.rules, folder / 'extended_merges.json')
        # Preserve the exact original tokenizer bytes checked by Codec.
        shutil.copyfile(MODEL / 'tokenizer.json', folder / 'tokenizer.json')


def build(folder, rules, output, batch, accum, smoke=0):
    meta = json.loads((folder / 'metadata.json').read_text())
    if meta.get('format') != FORMAT:
        raise ValueError('Rebuild the dataset with training.prepare for middle-only SFT')
    if len(list(folder.glob('*.npz'))) != meta['shards']:
        raise ValueError('Missing prepared shards')
    if not smoke and (meta['rows_per_shard'] or meta['shards'] != 144):
        raise ValueError('Refusing to train on a preview or partial dataset')
    if meta['rules_digest'] != hashlib.sha256(rules.read_bytes()).hexdigest():
        raise ValueError('Token IDs were generated with a different vocabulary')
    train, val = Shards(folder), Shards(folder, True)
    codec = Codec(rules)
    rank = int(os.environ.get('LOCAL_RANK', 0))
    torch.cuda.set_device(rank)
    args = Seq2SeqTrainingArguments(
        output_dir=str(output), tuner_type='full', group_by_length=True,
        per_device_train_batch_size=batch, per_device_eval_batch_size=batch,
        gradient_accumulation_steps=accum, gradient_checkpointing=False,
        learning_rate=0.0 if smoke else 3e-5, weight_decay=0., adam_beta1=.9, adam_beta2=.95,
        optim='adamw_torch_fused', max_grad_norm=1., bf16=True, tf32=True,
        lr_scheduler_type='cosine_with_min_lr', lr_scheduler_kwargs={'min_lr_rate': .1},
        warmup_steps=0 if smoke else 500, num_train_epochs=1, max_steps=smoke or -1,
        logging_steps=1 if smoke else 10, save_strategy='no' if smoke else 'steps',
        save_steps=1000, save_total_limit=3, eval_strategy='no' if smoke else 'steps',
        eval_steps=1000, seed=42, data_seed=42, report_to=[], check_model=False,
        dataloader_num_workers=2, dataloader_drop_last=False, prediction_loss_only=True,
        ddp_find_unused_parameters=False, remove_unused_columns=False,
        use_logits_to_keep=False, disable_tqdm=True)
    model, processor = get_model_processor(
        str(MODEL), model_type='llama', torch_dtype=torch.float32,
        device_map={'': rank}, attn_impl='sdpa', download_model=False)
    model.config.use_cache = False
    template = get_template(processor, template_type='llama', use_chat_template=False, max_length=2048,
                            padding_side='right', loss_scale='default')
    template.set_mode('train')
    weight = model.get_input_embeddings().weight
    assert weight.shape == (16256, 768) and weight is model.get_output_embeddings().weight
    with torch.no_grad():
        # Always expand to the original IDs, regardless of merge-tree depth.
        target = weight[:codec.size].norm(dim=1).mean()
        rows = torch.stack([weight[ids].mean(0) for ids in codec.expansions[codec.size:]])
        weight[codec.size:].copy_(torch.nn.functional.normalize(rows, dim=1) * target)
    # The grouped sampler strides a global permutation by rank. Discard a
    # partial global batch here so all ranks execute the same update count.
    multiple = batch * args.world_size
    usable = len(train) // multiple * multiple
    if not usable:
        raise ValueError('Not enough training examples for one global batch')
    train.lengths = train.lengths[:usable]
    train.indices = train.indices[:usable]
    train.offsets = train.offsets[:usable]
    trainer = Trainer(model=model, args=args, template=template, train_dataset=train,
                      eval_dataset=val if len(val) else None)
    trainer.rules = rules
    return trainer


def validate_resume(checkpoint, output, rules, steps, world_size):
    if checkpoint.resolve().parent != output.resolve():
        raise ValueError('Checkpoint must belong to the training output directory')
    state = json.loads((checkpoint / 'trainer_state.json').read_text())
    step = state['global_step']
    if checkpoint.name != f'checkpoint-{step}' or not 0 < step < steps or state['max_steps'] != steps:
        raise ValueError('Checkpoint step or training schedule mismatch')
    if (checkpoint / 'extended_merges.json').read_bytes() != rules.read_bytes():
        raise ValueError('Checkpoint vocabulary mismatch')
    for name in ['model.safetensors', 'optimizer.pt', 'scheduler.pt',
                 *(f'rng_state_{rank}.pth' for rank in range(world_size))]:
        if not (checkpoint / name).stat().st_size:
            raise ValueError(f'Empty checkpoint file: {name}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--rules', type=Path, default=RULES)
    parser.add_argument('--batch', default=8, type=int)
    parser.add_argument('--accum', type=int, default=1)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--smoke', type=int, choices=range(1, 51))
    mode.add_argument('--train', action='store_true')
    parser.add_argument('--resume-from-checkpoint', type=Path)
    a = parser.parse_args()
    if a.resume_from_checkpoint and not a.train:
        parser.error('Checkpoint recovery requires --train')
    trainer = build(a.data, a.rules, a.output, a.batch, a.accum, a.smoke)
    if a.smoke:
        before = [p.detach().cpu().clone() for p in trainer.model.parameters()]
    if a.resume_from_checkpoint:
        steps = len(trainer.train_dataset) // (a.batch * trainer.args.world_size * a.accum)
        validate_resume(a.resume_from_checkpoint, a.output, a.rules, steps, trainer.args.world_size)
        print(f'Resuming training from {a.resume_from_checkpoint}', flush=True)
    trainer.train(resume_from_checkpoint=str(a.resume_from_checkpoint) if a.resume_from_checkpoint else None)
    if a.smoke:
        assert all(torch.equal(x, y.cpu()) for x, y in zip(before, trainer.model.parameters()))
        print('Unchanged weights. Peak allocated MiB:', torch.cuda.max_memory_allocated() // 2**20)


if __name__ == '__main__':
    try:
        main()
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
