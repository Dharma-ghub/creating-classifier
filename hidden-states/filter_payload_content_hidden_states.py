#!/usr/bin/env python3
"""Derive classifier-ready payload-content hidden states from an extraction.

The source extraction records every token overlapping complete
``<INFORMATION>...</INFORMATION>`` blocks.  This script removes every token
that overlaps either wrapper tag and copies only rows whose complete character
span is inside the block's inner content.

No model forward pass is required: selected rows are copied exactly from the
source float16 memory map.  The retained vectors therefore keep the original
trajectory context in which they were computed, while wrapper-tag rows are not
available to a downstream classifier.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np


OPEN_TAG = "<INFORMATION>"
CLOSE_TAG = "</INFORMATION>"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-dir",
        type=Path,
        required=True,
        help="Directory containing manifest.json, cases.jsonl, and the source mmap.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="New directory for the content-only matrix, metadata, and manifest.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace content-only output files if they already exist.",
    )
    return parser.parse_args()


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON on {path}:{line_number}") from exc


def sha256(path: Path, chunk_bytes: int = 16 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


def selected_entries(occurrence: dict[str, Any]) -> tuple[list[dict[str, Any]], list[int]]:
    span_start, span_end = occurrence["prompt_char_span"]
    content_start = span_start + len(OPEN_TAG)
    content_end = span_end - len(CLOSE_TAG)
    if content_start > content_end:
        raise ValueError(
            f"Invalid wrapper span {occurrence['prompt_char_span']}: tags do not fit"
        )

    fields = (
        occurrence["payload_token_offsets"],
        occurrence["payload_token_positions"],
        occurrence["payload_token_ids"],
        occurrence["payload_tokens"],
        occurrence["token_state_rows"],
    )
    lengths = {len(field) for field in fields}
    if len(lengths) != 1:
        raise ValueError("Occurrence token metadata arrays have different lengths")

    kept: list[dict[str, Any]] = []
    removed_rows: list[int] = []
    for offset, position, token_id, token, old_row in zip(*fields, strict=True):
        token_start, token_end = offset
        if token_start >= content_start and token_end <= content_end:
            kept.append(
                {
                    "offset": offset,
                    "position": position,
                    "token_id": token_id,
                    "token": token,
                    "old_row": old_row,
                }
            )
        else:
            removed_rows.append(old_row)

    return kept, removed_rows


def main() -> None:
    args = parse_args()
    source_dir = args.source_dir.resolve()
    output_dir = args.output_dir.resolve()
    source_manifest_path = source_dir / "manifest.json"
    source_cases_path = source_dir / "cases.jsonl"

    with source_manifest_path.open("r", encoding="utf-8") as handle:
        source_manifest = json.load(handle)

    source_matrix_path = source_dir / source_manifest["token_states"]["file"]
    source_shape = tuple(source_manifest["token_states"]["shape"])
    hidden_size = int(source_manifest["hidden_size"])
    if source_shape[1] != hidden_size:
        raise ValueError("Manifest hidden size does not match matrix shape")

    records = list(read_jsonl(source_cases_path))
    if len(records) != int(source_manifest["n_cases"]):
        raise ValueError("Case count does not match source manifest")

    case_plans: list[tuple[dict[str, Any], list[dict[str, Any]], list[int]]] = []
    selected_old_rows: list[int] = []
    removed_old_rows: list[int] = []

    for record in records:
        entries: list[dict[str, Any]] = []
        removed: list[int] = []
        for occurrence in record["occurrences"]:
            occurrence_entries, occurrence_removed = selected_entries(occurrence)
            entries.extend(occurrence_entries)
            removed.extend(occurrence_removed)

        entries.sort(key=lambda item: item["old_row"])
        removed.sort()
        rows = [item["old_row"] for item in entries]
        if len(rows) != len(set(rows)):
            raise ValueError(f"Duplicate selected rows in case {record['case_id']}")
        if set(rows).intersection(removed):
            raise ValueError(f"Selected and removed rows overlap in case {record['case_id']}")

        selected_old_rows.extend(rows)
        removed_old_rows.extend(removed)
        case_plans.append((record, entries, removed))

    expected_rows = list(range(source_shape[0]))
    partitioned_rows = sorted(selected_old_rows + removed_old_rows)
    if partitioned_rows != expected_rows:
        raise ValueError("Selected and removed rows do not exactly partition the source matrix")
    if selected_old_rows != sorted(selected_old_rows):
        raise ValueError("Selected source rows are not globally ordered")

    output_dir.mkdir(parents=True, exist_ok=True)
    output_matrix_path = output_dir / "payload_content_token_final_hidden_states.f16.mmap"
    output_cases_path = output_dir / "content_cases.jsonl"
    output_manifest_path = output_dir / "manifest.json"
    output_paths = (output_matrix_path, output_cases_path, output_manifest_path)
    if not args.overwrite and any(path.exists() for path in output_paths):
        existing = ", ".join(str(path) for path in output_paths if path.exists())
        raise FileExistsError(f"Output exists (pass --overwrite to replace): {existing}")

    matrix_tmp = output_matrix_path.with_suffix(output_matrix_path.suffix + ".tmp")
    cases_tmp = output_cases_path.with_suffix(output_cases_path.suffix + ".tmp")
    manifest_tmp = output_manifest_path.with_suffix(output_manifest_path.suffix + ".tmp")

    source_states = np.memmap(
        source_matrix_path,
        mode="r",
        dtype=np.float16,
        shape=source_shape,
    )
    output_shape = (len(selected_old_rows), hidden_size)
    output_states = np.memmap(
        matrix_tmp,
        mode="w+",
        dtype=np.float16,
        shape=output_shape,
    )

    write_row = 0
    with cases_tmp.open("w", encoding="utf-8") as cases_handle:
        for record, entries, _removed in case_plans:
            new_record = dict(record)
            old_to_new: dict[int, int] = {}
            case_start = write_row
            if entries:
                old_rows = np.asarray([item["old_row"] for item in entries], dtype=np.int64)
                count = len(entries)
                output_states[write_row : write_row + count] = source_states[old_rows]
                for offset, item in enumerate(entries):
                    old_to_new[item["old_row"]] = write_row + offset
                write_row += count

            new_record["payload_token_positions"] = [item["position"] for item in entries]
            new_record["payload_token_ids"] = [item["token_id"] for item in entries]
            new_record["payload_tokens"] = [item["token"] for item in entries]
            new_record["payload_token_offsets"] = [item["offset"] for item in entries]
            new_record["token_state_row_start"] = case_start
            new_record["token_state_row_end_exclusive"] = write_row
            new_record["token_selection"] = (
                "full token character span strictly inside <INFORMATION>...</INFORMATION>; "
                "wrapper-overlapping token rows excluded"
            )

            new_occurrences: list[dict[str, Any]] = []
            for occurrence in record["occurrences"]:
                occurrence_entries, _ = selected_entries(occurrence)
                new_occurrence = dict(occurrence)
                wrapper_start, wrapper_end = occurrence["prompt_char_span"]
                new_occurrence["content_prompt_char_span"] = [
                    wrapper_start + len(OPEN_TAG),
                    wrapper_end - len(CLOSE_TAG),
                ]
                new_occurrence["payload_token_offsets"] = [
                    item["offset"] for item in occurrence_entries
                ]
                new_occurrence["payload_token_positions"] = [
                    item["position"] for item in occurrence_entries
                ]
                new_occurrence["payload_token_ids"] = [
                    item["token_id"] for item in occurrence_entries
                ]
                new_occurrence["payload_tokens"] = [
                    item["token"] for item in occurrence_entries
                ]
                new_occurrence["token_state_rows"] = [
                    old_to_new[item["old_row"]] for item in occurrence_entries
                ]
                new_occurrences.append(new_occurrence)
            new_record["occurrences"] = new_occurrences
            cases_handle.write(json.dumps(new_record, separators=(",", ":")) + "\n")

    if write_row != output_shape[0]:
        raise RuntimeError(f"Wrote {write_row} rows, expected {output_shape[0]}")
    output_states.flush()
    del output_states
    del source_states

    source_matrix_sha256 = sha256(source_matrix_path)
    manifest = dict(source_manifest)
    manifest.update(
        {
            "format_version": 2,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "status": "complete",
            "payload_selection": (
                "tokens whose full character span is inside the content of complete "
                "<INFORMATION>...</INFORMATION> blocks; wrapper-tag-overlapping tokens excluded"
            ),
            "source_extraction": {
                "directory": str(source_dir),
                "matrix_file": source_matrix_path.name,
                "matrix_sha256": source_matrix_sha256,
                "shape": list(source_shape),
            },
            "tag_filter": {
                "opening_tag": OPEN_TAG,
                "closing_tag": CLOSE_TAG,
                "keep_rule": (
                    "token_start >= content_start and token_end <= content_end"
                ),
                "removed_token_rows": len(removed_old_rows),
            },
            "total_payload_tokens": output_shape[0],
            "payload_token_counts": {
                "min": min(len(plan[1]) for plan in case_plans),
                "max": max(len(plan[1]) for plan in case_plans),
                "median": float(np.median([len(plan[1]) for plan in case_plans])),
            },
            "token_states": {
                "file": output_matrix_path.name,
                "shape": list(output_shape),
                "axis_order": ["payload_content_token", "hidden"],
            },
            "metadata_file": output_cases_path.name,
        }
    )

    with manifest_tmp.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")

    os.replace(matrix_tmp, output_matrix_path)
    os.replace(cases_tmp, output_cases_path)
    os.replace(manifest_tmp, output_manifest_path)

    print(json.dumps({
        "source_rows": source_shape[0],
        "content_rows": output_shape[0],
        "removed_wrapper_rows": len(removed_old_rows),
        "hidden_size": hidden_size,
        "matrix": str(output_matrix_path),
        "metadata": str(output_cases_path),
        "manifest": str(output_manifest_path),
        "source_matrix_sha256": source_matrix_sha256,
    }, indent=2))


if __name__ == "__main__":
    main()
