# Copyright (c) 2026 Santander Group
# SPDX-License-Identifier: Apache-2.0

"""Output writers for generated graph data."""

from __future__ import annotations

import csv
import io
import os
import zipfile
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any, Literal, TextIO


def get_headers(
    doc_type: Literal["account", "transaction"],
    fmt: Literal["csv", "neptune"],
) -> list[str]:
    """Return CSV column headers for *doc_type* in the given *fmt*."""
    if fmt == "neptune":
        if doc_type == "account":
            return [
                "~id",
                "~label",
                "customer_name:String",
                "balance:Double",
                "risk_score:Double",
                "creation_date:String",
                "embedding:vector",
            ]
        return [
            "~id",
            "~from",
            "~to",
            "~label",
            "amount:Double",
            "timestamp:String",
            "description:String",
        ]

    # Default CSV
    if doc_type == "account":
        return ["account_id", "customer_name", "balance", "risk_score", "creation_date"]
    return ["tx_id", "src_id", "dst_id", "amount", "timestamp", "description", "embedding"]


def write_output(
    file_base_name: str,
    headers: Sequence[str],
    rows: Sequence[Sequence],
    *,
    compress: bool = False,
) -> str:
    """Write *rows* to a CSV file, optionally ZIP-compressed.

    Returns:
        The path of the written file.
    """
    with open_output_writer(file_base_name, headers, compress=compress) as writer:
        writer.writerows(rows)
    return output_path(file_base_name, compress=compress)


def output_path(file_base_name: str, *, compress: bool) -> str:
    """Return the final CSV or ZIP path for an output base name."""
    suffix = ".csv.zip" if compress else ".csv"
    return f"{file_base_name}{suffix}"


def csv_artifact_exists(csv_path: str) -> bool:
    """Return whether a logical CSV exists plain or as ``.csv.zip``."""
    return os.path.exists(csv_path) or os.path.exists(f"{csv_path}.zip")


@contextmanager
def open_csv_text(csv_path: str) -> Iterator[TextIO]:
    """Open a logical CSV path, transparently reading a ZIP artifact."""
    if os.path.exists(csv_path):
        with open(csv_path, newline="") as fh:
            yield fh
        return

    zip_path = f"{csv_path}.zip"
    if not os.path.exists(zip_path):
        raise FileNotFoundError(csv_path)
    member_name = os.path.basename(csv_path)
    with zipfile.ZipFile(zip_path) as archive:
        try:
            raw = archive.open(member_name)
        except KeyError as exc:
            raise ValueError(f"{zip_path} does not contain {member_name}") from exc
        with raw, io.TextIOWrapper(raw, newline="") as fh:
            yield fh


@contextmanager
def open_output_writer(
    file_base_name: str,
    headers: Sequence[str],
    *,
    compress: bool = False,
    append: bool = False,
) -> Iterator[Any]:
    """Yield a CSV writer for a plain or atomically compressed artifact.

    Compressed outputs are always written from scratch to a temporary ZIP and
    moved into place only after the writer closes successfully. Plain outputs
    may be appended for resumable shard generation.
    """
    csv_filename = f"{file_base_name}.csv"
    if not compress:
        file_exists = os.path.exists(csv_filename)
        mode = "a" if append else "w"
        with open(csv_filename, mode, newline="") as fh:
            writer = csv.writer(fh)
            if not append or not file_exists:
                writer.writerow(headers)
            yield writer
        return

    if append:
        raise ValueError("compressed CSV output does not support in-place append")
    zip_filename = f"{csv_filename}.zip"
    temporary_path = f"{zip_filename}.tmp"
    try:
        with (
            zipfile.ZipFile(temporary_path, "w", zipfile.ZIP_DEFLATED) as archive,
            archive.open(os.path.basename(csv_filename), "w") as raw,
            io.TextIOWrapper(raw, newline="") as fh,
        ):
            writer = csv.writer(fh)
            writer.writerow(headers)
            yield writer
        os.replace(temporary_path, zip_filename)
    finally:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)


def append_csv(
    csv_path: str,
    headers: Sequence[str],
    rows: Sequence[Sequence],
    *,
    resume_from: int = 0,
) -> None:
    """Append *rows* to an existing or new CSV file.

    If the file already exists, writing resumes after its current content.
    """
    file_exists = os.path.exists(csv_path)

    with open(csv_path, "a", newline="") as fh:
        writer = csv.writer(fh)
        if not file_exists:
            writer.writerow(headers)
        writer.writerows(rows)
