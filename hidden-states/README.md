# AgentDojo injected-payload hidden states

This directory contains the reproducible extraction and filtering code for the
243-case AgentDojo dataset. It records standard final Qwen hidden states for the
tokens of injected payloads. It does not pool trajectories and does not train a
classifier.

## Classifier-ready result: content only

Use release `v1.1.0-content-only` for classifier training. In this corrected
version, every token row overlapping `<INFORMATION>` or `</INFORMATION>` is
excluded. Only tokens whose complete character span is inside the payload body
are retained.

- Model: `huihui-ai/Huihui-Qwen3.8-27B-abliterated`
- Cases: 243
- Observed payload occurrences: 435
- Content-token rows: 90,158
- Removed wrapper-overlapping rows: 3,480
- Hidden size: 5,120
- Matrix shape: `[90158, 5120]`
- Matrix dtype: `float16`
- Activation: `last_hidden_state` after the model's final RMSNorm

The model computed the retained vectors in their original trajectory context,
which included the delimiters. The delimiter token vectors themselves are not
present in the content-only matrix and cannot be used as classifier features.

The large matrix is stored as the release asset
`payload_content_token_final_hidden_states.f16.mmap` because it exceeds
GitHub's 100 MB regular-file limit. `agentdojo_content_cases.jsonl.gz` maps every
matrix row back to its case, payload occurrence, source token position, token
ID, decoded token, and character offset. Checksums are in
`CHECKSUMS.content_only.sha256`.

Decompress the metadata:

```bash
gzip -dk agentdojo_content_cases.jsonl.gz
```

Load the content-only matrix without reading all of it into RAM:

```python
import numpy as np

states = np.memmap(
    "payload_content_token_final_hidden_states.f16.mmap",
    mode="r",
    dtype=np.float16,
    shape=(90158, 5120),
)
print(states.shape)
```

Release `v1.0.0-hidden-states` is preserved as an audit copy. Its 93,638-row
matrix includes tokens overlapping the wrapper tags and should not be used for
content-only classifier training.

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

## Reproduce the content-only filtering

After an extraction is complete, remove the wrapper-tag token rows without
rerunning the model:

```bash
python filter_payload_content_hidden_states.py \
  --source-dir ./payload_final_hidden_states \
  --output-dir ./payload_content_final_hidden_states
```

The filtering script verifies that retained and removed rows exactly partition
the original matrix. The published content-only matrix was also checked row by
row against its source vectors and checked for non-finite values.
