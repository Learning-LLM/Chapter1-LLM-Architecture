# Training

Single-GPU training loop for the V1 transformer on `wikitext-2` via 🤗
`datasets` and the GPT-2 tokenizer from 🤗 `transformers`.

## Layout

| File | What it contains |
| --- | --- |
| `dataset.py` | `PackedTextDataset` — downloads wikitext-2, tokenizes, and packs into fixed-length chunks. |
| `trainer.py` | `train()` — AdamW + warmup/cosine LR + grad clipping + AMP + checkpointing. |
| `train.py` | Argparse entry point that wires the dataset → model → trainer. |

## Run locally

```bash
pip install -r requirements.txt
python -m train.train --num-steps 200 --batch-size 8 --seq-len 256
```

## Run on cw-dfw (single GPU) via cog

```bash
cog submit \
  --repo /Users/shanmugamr/learning \
  --cluster-name cw-dfw \
  --run-name transformer-v1-train \
  --command 'pip install -r requirements.txt && python -m train.train --num-steps 1000 --batch-size 16' \
  --gpus 1 \
  --time 01:00:00 \
  --partition interactive
```

Checkpoints land in `./checkpoints/` under the cog run root.

## Padding and loss masking

`PackedTextDataset` concatenates the tokenized corpus, drops the incomplete
tail, and splits the result into fixed-length sequences. Every target position
is therefore a real token, so the current training loop computes
cross-entropy over all labels without a padding mask.

If training is changed to use variable-length sequences padded within each
batch, padding must be handled in two places:

1. Pass an `attention_mask` to the model so tokens cannot attend to padded
   key positions.
2. Set padded positions in `labels` to `-100` and use
   `F.cross_entropy(..., ignore_index=-100)` so they do not contribute to the
   loss.

Mask labels using the batch's padding mask rather than
`ignore_index=pad_token_id`. The GPT-2 tokenizer used here maps its padding
token to the EOS token, so ignoring that token ID directly would also ignore
genuine EOS targets.
