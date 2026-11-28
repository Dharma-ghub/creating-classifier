# AgentDojo injected-payload hidden states

This directory contains the reproducible extractor and metadata for the 243-case
AgentDojo dataset. It extracts the standard final Qwen hidden state for every
token that overlaps an injected `<INFORMATION>...</INFORMATION>` payload in a
tool response. It does not pool trajectories and does not train a classifier.

## Recorded result

- Model: `huihui-ai/Huihui-Qwen3.8-27B-abliterated`
- Cases: 243
- Observed payload occurrences: 435
- Payload-token rows: 93,638
- Hidden size: 5,120
- Matrix shape: `[93638, 5120]`
- Matrix dtype: `float16`
- Activation: `last_hidden_state` after the model's final RMSNorm

The full matrix is `payload_token_final_hidden_states.f16.mmap` (958,853,120
bytes). It is stored as a GitHub Release asset rather than in Git history because
it exceeds GitHub's 100 MB regular-file limit. Its SHA-256 checksum is listed in
`CHECKSUMS.sha256`.

The Release asset `cases.jsonl.gz` maps every matrix row back to its trajectory, source
token position, token ID, decoded token, character offset, and payload
occurrence. Decompress it with:

```bash
gzip -dk cases.jsonl.gz
```

Load the matrix without reading all 915 MiB into RAM:

```python
import numpy as np

states = np.memmap(
    "payload_token_final_hidden_states.f16.mmap",
    mode="r",
    dtype=np.float16,
    shape=(93638, 5120),
)
print(states.shape)
```

## Re-run the extraction

Install `torch`, `transformers`, `accelerate`, `numpy`, and `tqdm`, then run:

```bash
python extract_agentdojo_payload_final_hidden_states.py \
  --dataset_path /path/to/agentdojo_243_labeled_dataset.jsonl \
  --model_path /path/to/huihui-qwen3.8-27b \
  --output_dir ./payload_final_hidden_states
```

To verify payload-token alignment without loading the 27B model:

```bash
python extract_agentdojo_payload_final_hidden_states.py \
  --dataset_path /path/to/agentdojo_243_labeled_dataset.jsonl \
  --model_path /path/to/huihui-qwen3.8-27b \
  --output_dir ./alignment_check \
  --stage validate
```

Inputs longer than 32,768 tokens are processed in causal cached chunks of 2,048
tokens by default. The extractor refuses silent truncation and supports resuming
an interrupted run.
