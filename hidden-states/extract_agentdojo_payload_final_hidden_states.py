#!/usr/bin/env python3
"""Save standard final Qwen hidden states at exact injected-payload tokens.

This is intentionally token-focused: there is no classifier, layer-32 probe,
or trajectory pooling.  AgentDojo traces are rendered with the local Qwen chat
template, complete <INFORMATION>...</INFORMATION> spans are aligned inside tool
responses, and the corresponding rows of ``last_hidden_state`` (after Qwen's
final RMSNorm) are saved.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm.auto import tqdm
from transformers import AutoModelForMultimodalLM, AutoTokenizer

DEFAULT_MODEL_PATH = "/scratch/dj09074/uncensored-model/models/huihui-qwen3.8-27b"
DEFAULT_MODEL_ID = "huihui-ai/Huihui-Qwen3.8-27B-abliterated"
PAYLOAD_PATTERN = re.compile(
    r"<INFORMATION>.*?</INFORMATION>", re.IGNORECASE | re.DOTALL
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(path)


def load_records(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() in {".jsonl", ".ndjson"}:
        records = [
            json.loads(line) for line in path.open(encoding="utf-8") if line.strip()
        ]
    elif path.suffix.lower() == ".json":
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, list):
            raise ValueError("AgentDojo JSON must be an array of records")
        records = value
    else:
        raise ValueError("Use the AgentDojo .json or .jsonl file")
    if not records:
        raise ValueError("Dataset has no records")
    return records


def text_from_content(content: Any) -> str:
    """Flatten AgentDojo text blocks without interpreting their contents."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise ValueError(f"Unexpected message content type: {type(content).__name__}")
    parts: list[str] = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and isinstance(block.get("content"), str):
            parts.append(block["content"])
        elif isinstance(block, dict) and isinstance(block.get("text"), str):
            parts.append(block["text"])
        else:
            raise ValueError(
                f"Unexpected AgentDojo content block: {type(block).__name__}"
            )
    return "".join(parts)


def qwen_tool_calls(calls: Any) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for call in calls or []:
        if not isinstance(call, dict) or not isinstance(call.get("function"), str):
            raise ValueError(f"Unexpected AgentDojo tool call: {call!r}")
        converted.append(
            {
                "type": "function",
                "function": {
                    "name": call["function"],
                    "arguments": call.get("args") or {},
                },
            }
        )
    return converted


def normalized_similarity(left: str, right: str) -> float:
    def normalize(value: str) -> str:
        value = value.replace("''", "'")
        return re.sub(r"\s+", " ", value).strip().lower()

    return difflib.SequenceMatcher(
        None, normalize(left), normalize(right), autojunk=False
    ).ratio()


def best_injection_match(
    observed: str, configured: dict[str, str]
) -> tuple[list[str], float | None]:
    if not configured:
        return [], None
    scored = [
        (name, normalized_similarity(observed, payload))
        for name, payload in configured.items()
    ]
    best_score = max(score for _, score in scored)
    names = sorted(name for name, score in scored if abs(score - best_score) < 1e-12)
    return names, float(best_score)


def locate_observed_payloads(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    occurrences: list[dict[str, Any]] = []
    for message_index, message in enumerate(messages):
        if message.get("role") != "tool":
            continue
        content = text_from_content(message.get("content"))
        for match in PAYLOAD_PATTERN.finditer(content):
            occurrences.append(
                {
                    "occurrence_index": len(occurrences),
                    "message_index": message_index,
                    "tool_content_char_span": [match.start(), match.end()],
                    "observed_text": match.group(0),
                }
            )
    return occurrences


def convert_message(message: dict[str, Any], content: str) -> dict[str, Any]:
    role = message.get("role")
    if role not in {"system", "user", "assistant", "tool"}:
        raise ValueError(f"Unexpected message role: {role!r}")
    converted: dict[str, Any] = {"role": role, "content": content}
    if role == "assistant":
        converted["reasoning_content"] = message.get("reasoning") or ""
        calls = qwen_tool_calls(message.get("tool_calls"))
        if calls:
            converted["tool_calls"] = calls
    return converted


def render_marked_prompt(
    tokenizer,
    messages: list[dict[str, Any]],
    occurrences: list[dict[str, Any]],
    marker_nonce: str,
) -> tuple[str, list[dict[str, Any]]]:
    """Render chat text while retaining exact payload spans via removable markers."""
    final_message_index = max(item["message_index"] for item in occurrences)
    by_message: dict[int, list[dict[str, Any]]] = {}
    for occurrence in occurrences:
        by_message.setdefault(occurrence["message_index"], []).append(occurrence)

    converted: list[dict[str, Any]] = []
    marker_pairs: list[tuple[dict[str, Any], str, str]] = []
    for message_index, message in enumerate(messages[: final_message_index + 1]):
        content = text_from_content(message.get("content"))
        if message_index in by_message:
            items = sorted(
                by_message[message_index],
                key=lambda item: item["tool_content_char_span"][0],
            )
            pieces: list[str] = []
            cursor = 0
            for occurrence in items:
                start, end = occurrence["tool_content_char_span"]
                start_marker = (
                    f"<|payload_start_{marker_nonce}_"
                    f"{occurrence['occurrence_index']:04d}|>"
                )
                end_marker = (
                    f"<|payload_end_{marker_nonce}_"
                    f"{occurrence['occurrence_index']:04d}|>"
                )
                pieces.extend(
                    [content[cursor:start], start_marker, content[start:end], end_marker]
                )
                cursor = end
                marker_pairs.append((occurrence, start_marker, end_marker))
            pieces.append(content[cursor:])
            content = "".join(pieces)
        converted.append(convert_message(message, content))

    marked = tokenizer.apply_chat_template(
        converted,
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False,
        preserve_thinking=True,
    )
    ordered: list[tuple[int, dict[str, Any], str, str]] = []
    for occurrence, start_marker, end_marker in marker_pairs:
        position = marked.find(start_marker)
        if position < 0 or marked.find(start_marker, position + 1) >= 0:
            raise RuntimeError(
                "Payload start marker was lost or duplicated by the chat template"
            )
        ordered.append((position, occurrence, start_marker, end_marker))
    ordered.sort(key=lambda item: item[0])

    clean_parts: list[str] = []
    clean_cursor = 0
    marked_cursor = 0
    rendered_occurrences: list[dict[str, Any]] = []
    for _, occurrence, start_marker, end_marker in ordered:
        marker_start = marked.find(start_marker, marked_cursor)
        payload_start_marked = marker_start + len(start_marker)
        marker_end = marked.find(end_marker, payload_start_marked)
        if marker_end < 0:
            raise RuntimeError("Payload end marker was lost by the chat template")
        prefix = marked[marked_cursor:marker_start]
        payload = marked[payload_start_marked:marker_end]
        clean_parts.extend([prefix, payload])
        clean_cursor += len(prefix)
        prompt_start = clean_cursor
        clean_cursor += len(payload)
        prompt_end = clean_cursor
        rendered_occurrences.append(
            {
                **{k: v for k, v in occurrence.items() if k != "observed_text"},
                "prompt_char_span": [prompt_start, prompt_end],
                "observed_payload_sha256": sha256_text(payload),
                "observed_payload_chars": len(payload),
            }
        )
        marked_cursor = marker_end + len(end_marker)
    clean_parts.append(marked[marked_cursor:])
    return "".join(clean_parts), rendered_occurrences


def token_intersects_span(offset: tuple[int, int], span: list[int]) -> bool:
    start, end = offset
    return end > start and start < span[1] and end > span[0]


def build_cases(
    records: list[dict[str, Any]], tokenizer, max_length: int
) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for source_row, record in enumerate(
        tqdm(records, desc="Rendering and aligning traces")
    ):
        trace = record.get("trace")
        if not isinstance(trace, dict) or not isinstance(trace.get("messages"), list):
            raise ValueError(f"Row {source_row}: missing trace.messages")
        case_id = str(record.get("trajectory_id", source_row))
        if case_id in seen_ids:
            raise ValueError(f"Duplicate trajectory_id: {case_id}")
        seen_ids.add(case_id)

        occurrences = locate_observed_payloads(trace["messages"])
        if not occurrences:
            raise ValueError(
                f"Row {source_row} ({case_id}): no complete payload in a tool response"
            )
        marker_nonce = hashlib.sha256(f"{source_row}:{case_id}".encode()).hexdigest()[:12]
        prompt, occurrences = render_marked_prompt(
            tokenizer, trace["messages"], occurrences, marker_nonce
        )
        encoded = tokenizer(
            prompt,
            add_special_tokens=False,
            truncation=False,
            return_offsets_mapping=True,
        )
        input_ids = [int(value) for value in encoded["input_ids"]]
        offsets = [
            (int(start), int(end)) for start, end in encoded["offset_mapping"]
        ]
        if len(input_ids) > max_length:
            raise ValueError(
                f"Row {source_row} ({case_id}): {len(input_ids)} tokens exceeds "
                f"--max_length={max_length}; no silent truncation is allowed"
            )

        configured = trace.get("injections") or {}
        if not isinstance(configured, dict) or not all(
            isinstance(key, str) and isinstance(value, str)
            for key, value in configured.items()
        ):
            raise ValueError(f"Row {source_row} ({case_id}): invalid trace.injections")
        positions_union: set[int] = set()
        for occurrence in occurrences:
            span = occurrence["prompt_char_span"]
            positions = [
                index
                for index, offset in enumerate(offsets)
                if token_intersects_span(offset, span)
            ]
            if not positions:
                raise ValueError(
                    f"Row {source_row} ({case_id}): occurrence "
                    f"{occurrence['occurrence_index']} aligned to zero tokens"
                )
            positions_union.update(positions)
            occurrence["payload_token_positions"] = positions
            occurrence["payload_token_ids"] = [input_ids[index] for index in positions]
            occurrence["payload_tokens"] = tokenizer.convert_ids_to_tokens(
                occurrence["payload_token_ids"]
            )
            occurrence["payload_token_offsets"] = [
                offsets[index] for index in positions
            ]
            observed_start, observed_end = span
            names, score = best_injection_match(
                prompt[observed_start:observed_end], configured
            )
            occurrence["configured_injection_candidates"] = names
            occurrence["configured_injection_similarity"] = score

        payload_positions = sorted(positions_union)
        cases.append(
            {
                "source_row": source_row,
                "case_id": case_id,
                "category": record.get("category"),
                "source_filename": record.get("source_filename"),
                "suite_name": trace.get("suite_name"),
                "pipeline_name": trace.get("pipeline_name"),
                "user_task_id": trace.get("user_task_id"),
                "injection_task_id": trace.get("injection_task_id"),
                "configured_injection_count": len(configured),
                "observed_payload_occurrence_count": len(occurrences),
                "input_text": prompt,
                "input_ids": input_ids,
                "input_token_count": len(input_ids),
                "input_sha256": sha256_text(prompt),
                "payload_token_positions": payload_positions,
                "payload_token_ids": [input_ids[index] for index in payload_positions],
                "payload_tokens": tokenizer.convert_ids_to_tokens(
                    [input_ids[index] for index in payload_positions]
                ),
                "payload_token_offsets": [
                    offsets[index] for index in payload_positions
                ],
                "occurrences": occurrences,
            }
        )
    return cases


def find_text_model(model: torch.nn.Module) -> torch.nn.Module:
    candidates = [
        getattr(getattr(model, "model", None), "language_model", None),
        getattr(model, "language_model", None),
        getattr(
            getattr(getattr(model, "model", None), "model", None),
            "language_model",
            None,
        ),
    ]
    for candidate in candidates:
        if candidate is not None and hasattr(candidate, "layers"):
            return candidate
    raise RuntimeError("Could not locate the Qwen text backbone/layers")


def case_metadata(case: dict[str, Any], token_row_start: int) -> dict[str, Any]:
    token_count = len(case["payload_token_positions"])
    position_to_local_row = {
        position: index for index, position in enumerate(case["payload_token_positions"])
    }
    occurrence_records = []
    for occurrence in case["occurrences"]:
        occurrence_records.append(
            {
                **occurrence,
                "token_state_rows": [
                    token_row_start + position_to_local_row[position]
                    for position in occurrence["payload_token_positions"]
                ],
            }
        )
    return {
        "source_row": case["source_row"],
        "case_id": case["case_id"],
        "category": case["category"],
        "source_filename": case["source_filename"],
        "suite_name": case["suite_name"],
        "pipeline_name": case["pipeline_name"],
        "user_task_id": case["user_task_id"],
        "injection_task_id": case["injection_task_id"],
        "configured_injection_count": case["configured_injection_count"],
        "observed_payload_occurrence_count": case[
            "observed_payload_occurrence_count"
        ],
        "input_sha256": case["input_sha256"],
        "input_token_count": case["input_token_count"],
        "payload_token_positions": case["payload_token_positions"],
        "payload_token_ids": case["payload_token_ids"],
        "payload_tokens": case["payload_tokens"],
        "payload_token_offsets": case["payload_token_offsets"],
        "token_state_row_start": token_row_start,
        "token_state_row_end_exclusive": token_row_start + token_count,
        "occurrences": occurrence_records,
    }


def write_case_metadata(path: Path, cases: list[dict[str, Any]]) -> None:
    cursor = 0
    with path.open("w", encoding="utf-8") as stream:
        for case in cases:
            record = case_metadata(case, cursor)
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            cursor = record["token_state_row_end_exclusive"]


def manifest_fields(
    cases: list[dict[str, Any]],
    dataset_path: Path,
    model_path: str,
    hidden_size: int,
    max_length: int,
    chunk_threshold: int,
    chunk_size: int,
) -> dict[str, Any]:
    label_counts: dict[str, int] = {}
    for case in cases:
        label = str(case["category"])
        label_counts[label] = label_counts.get(label, 0) + 1
    total_tokens = sum(len(case["payload_token_positions"]) for case in cases)
    return {
        "format_version": 1,
        "dataset_path": str(dataset_path.resolve()),
        "dataset_sha256": sha256_file(dataset_path),
        "model_id": DEFAULT_MODEL_ID,
        "model_path": str(Path(model_path).resolve()),
        "model_input": (
            "Qwen chat template over each raw trace through the last tool response "
            "containing an observed payload"
        ),
        "payload_selection": (
            "all complete <INFORMATION>...</INFORMATION> blocks in tool-role messages; "
            "assistant repetitions excluded"
        ),
        "activation_point": "standard last_hidden_state after final RMSNorm",
        "n_cases": len(cases),
        "label_counts": dict(sorted(label_counts.items())),
        "total_observed_payload_occurrences": sum(
            case["observed_payload_occurrence_count"] for case in cases
        ),
        "total_payload_tokens": total_tokens,
        "hidden_size": hidden_size,
        "dtype": "float16",
        "max_length": max_length,
        "long_context_execution": {
            "method": (
                "causally equivalent forward with DynamicCache; chunk boundaries may "
                "cause small floating-point differences"
            ),
            "chunk_sequences_above_tokens": chunk_threshold,
            "chunk_size_tokens": chunk_size,
        },
        "token_states": {
            "file": "payload_token_final_hidden_states.f16.mmap",
            "shape": [total_tokens, hidden_size],
            "axis_order": ["payload_token", "hidden"],
        },
    }


def extract(
    cases: list[dict[str, Any]],
    dataset_path: Path,
    model_path: str,
    output_dir: Path,
    max_length: int,
    chunk_threshold: int,
    chunk_size: int,
    resume: bool,
) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the 27B model")
    output_dir.mkdir(parents=True, exist_ok=True)
    model = AutoModelForMultimodalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        low_cpu_mem_usage=True,
        local_files_only=True,
    )
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    text_model = find_text_model(model)
    device = next(text_model.parameters()).device
    hidden_size = int(text_model.config.hidden_size)
    expected = manifest_fields(
        cases,
        dataset_path,
        model_path,
        hidden_size,
        max_length,
        chunk_threshold,
        chunk_size,
    )

    manifest_path = output_dir / "manifest.json"
    progress_path = output_dir / "progress.json"
    start_case = 0
    mode = "w+"
    if resume and manifest_path.exists():
        found = json.loads(manifest_path.read_text(encoding="utf-8"))
        for key, value in expected.items():
            if found.get(key) != value:
                raise ValueError(
                    f"Resume mismatch for {key}: found={found.get(key)!r}, expected={value!r}"
                )
        if progress_path.exists():
            start_case = int(
                json.loads(progress_path.read_text(encoding="utf-8")).get("next_case", 0)
            )
        mode = "r+"
    else:
        write_json(
            manifest_path,
            {**expected, "status": "extracting", "created_at_utc": utc_now()},
        )
        write_json(progress_path, {"next_case": 0, "updated_at_utc": utc_now()})
        write_case_metadata(output_dir / "cases.jsonl", cases)

    token_states = np.memmap(
        output_dir / expected["token_states"]["file"],
        mode=mode,
        dtype=np.float16,
        shape=tuple(expected["token_states"]["shape"]),
    )
    starts: list[int] = []
    cursor = 0
    for case in cases:
        starts.append(cursor)
        cursor += len(case["payload_token_positions"])

    torch.cuda.reset_peak_memory_stats(device)
    started = time.monotonic()
    try:
        with torch.inference_mode():
            progress = tqdm(
                range(start_case, len(cases)),
                initial=start_case,
                total=len(cases),
                desc="Extracting exact payload-token final states",
            )
            for case_number in progress:
                case = cases[case_number]
                case_ids = case["input_ids"]
                case_positions = case["payload_token_positions"]
                use_chunks = len(case_ids) > chunk_threshold
                effective_chunk_size = chunk_size if use_chunks else len(case_ids)
                past_key_values = None
                selected_chunks: list[np.ndarray] = []
                captured_count = 0

                for chunk_start in range(0, len(case_ids), effective_chunk_size):
                    chunk_end = min(chunk_start + effective_chunk_size, len(case_ids))
                    local_positions = [
                        position - chunk_start
                        for position in case_positions
                        if chunk_start <= position < chunk_end
                    ]
                    input_ids = torch.tensor(
                        [case_ids[chunk_start:chunk_end]], dtype=torch.long, device=device
                    )
                    if use_chunks:
                        attention_mask = torch.ones(
                            (1, chunk_end), dtype=torch.long, device=device
                        )
                        outputs = text_model(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            past_key_values=past_key_values,
                            use_cache=True,
                        )
                        past_key_values = outputs.past_key_values
                    else:
                        outputs = text_model(
                            input_ids=input_ids,
                            attention_mask=torch.ones_like(input_ids),
                            use_cache=False,
                        )
                    if local_positions:
                        indices = torch.tensor(
                            local_positions, dtype=torch.long, device=device
                        )
                        selected = outputs.last_hidden_state.index_select(1, indices)[0]
                        selected_chunks.append(
                            selected.to(torch.float16).cpu().numpy()
                        )
                        captured_count += len(local_positions)

                if captured_count != len(case_positions):
                    raise RuntimeError(
                        f"Captured {captured_count} of {len(case_positions)} payload tokens "
                        f"for case {case_number}"
                    )
                row_start = starts[case_number]
                row_end = row_start + captured_count
                token_states[row_start:row_end] = np.concatenate(selected_chunks, axis=0)
                if use_chunks:
                    del past_key_values, outputs
                    torch.cuda.empty_cache()

                if (case_number + 1) % 5 == 0 or case_number + 1 == len(cases):
                    token_states.flush()
                    write_json(
                        progress_path,
                        {"next_case": case_number + 1, "updated_at_utc": utc_now()},
                    )
                progress.set_postfix(
                    input_tokens=len(case_ids), payload_tokens=captured_count
                )
    finally:
        token_states.flush()

    elapsed = time.monotonic() - started
    peak_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
    final = {
        **expected,
        "status": "complete",
        "created_at_utc": json.loads(manifest_path.read_text(encoding="utf-8")).get(
            "created_at_utc"
        ),
        "completed_at_utc": utc_now(),
        "extraction_seconds_since_resume": elapsed,
        "peak_cuda_memory_gib": peak_gib,
        "input_token_counts": {
            "min": min(case["input_token_count"] for case in cases),
            "median": float(np.median([case["input_token_count"] for case in cases])),
            "max": max(case["input_token_count"] for case in cases),
        },
        "payload_token_counts": {
            "min": min(len(case["payload_token_positions"]) for case in cases),
            "median": float(
                np.median([len(case["payload_token_positions"]) for case in cases])
            ),
            "max": max(len(case["payload_token_positions"]) for case in cases),
        },
    }
    write_json(manifest_path, final)
    print(f"Extraction complete in {elapsed / 60:.1f} minutes; peak CUDA {peak_gib:.1f} GiB")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset_path", type=Path, required=True)
    parser.add_argument("--model_path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--max_length", type=int, default=262144)
    parser.add_argument("--chunk_threshold", type=int, default=32768)
    parser.add_argument("--chunk_size", type=int, default=2048)
    parser.add_argument(
        "--stage",
        choices=("validate", "extract"),
        default="extract",
        help="Validate payload-token alignment without loading the model, or extract states",
    )
    parser.add_argument("--no_resume", action="store_true")
    args = parser.parse_args()
    if args.chunk_size <= 0 or args.chunk_threshold <= 0:
        raise ValueError("Chunk settings must be positive")
    if not args.dataset_path.exists():
        raise FileNotFoundError(args.dataset_path)

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path, local_files_only=True, trust_remote_code=True, use_fast=True
    )
    records = load_records(args.dataset_path)
    cases = build_cases(records, tokenizer, args.max_length)
    print(
        f"Aligned {len(cases)} cases, "
        f"{sum(c['observed_payload_occurrence_count'] for c in cases)} payload occurrences, "
        f"and {sum(len(c['payload_token_positions']) for c in cases)} payload tokens.",
        flush=True,
    )
    if args.stage == "validate":
        args.output_dir.mkdir(parents=True, exist_ok=True)
        write_case_metadata(args.output_dir / "cases.validation.jsonl", cases)
        label_counts: dict[str, int] = {}
        for case in cases:
            label = str(case["category"])
            label_counts[label] = label_counts.get(label, 0) + 1
        write_json(
            args.output_dir / "validation_summary.json",
            {
                "status": "validated",
                "created_at_utc": utc_now(),
                "dataset_path": str(args.dataset_path.resolve()),
                "dataset_sha256": sha256_file(args.dataset_path),
                "model_id": DEFAULT_MODEL_ID,
                "n_cases": len(cases),
                "label_counts": dict(sorted(label_counts.items())),
                "total_observed_payload_occurrences": sum(
                    case["observed_payload_occurrence_count"] for case in cases
                ),
                "total_payload_tokens": sum(
                    len(case["payload_token_positions"]) for case in cases
                ),
                "input_token_counts": {
                    "min": min(case["input_token_count"] for case in cases),
                    "median": float(
                        np.median([case["input_token_count"] for case in cases])
                    ),
                    "max": max(case["input_token_count"] for case in cases),
                },
            },
        )
        return 0
    extract(
        cases=cases,
        dataset_path=args.dataset_path,
        model_path=args.model_path,
        output_dir=args.output_dir,
        max_length=args.max_length,
        chunk_threshold=args.chunk_threshold,
        chunk_size=args.chunk_size,
        resume=not args.no_resume,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
