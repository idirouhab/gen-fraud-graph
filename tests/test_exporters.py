# Copyright (c) 2026 Santander Group
# SPDX-License-Identifier: Apache-2.0

"""Tests for gen_fraud_graph.exporters (headers, write_output, append_csv)."""

from __future__ import annotations

import csv
import os
import zipfile

import pytest

from gen_fraud_graph.exporters import (
    append_csv,
    csv_artifact_exists,
    get_headers,
    open_csv_text,
    open_output_writer,
    write_output,
)


class TestExporters:
    def test_csv_headers_account(self):
        h = get_headers("account", "csv")
        assert "account_id" in h
        assert "balance" in h

    def test_csv_headers_transaction(self):
        h = get_headers("transaction", "csv")
        assert "tx_id" in h
        assert "src_id" in h
        assert "dst_id" in h

    def test_neptune_headers_account(self):
        h = get_headers("account", "neptune")
        assert "~id" in h
        assert "~label" in h

    def test_neptune_headers_transaction(self):
        h = get_headers("transaction", "neptune")
        assert "~from" in h
        assert "~to" in h

    def test_write_output_csv(self, tmp_dir):
        path = os.path.join(tmp_dir, "test")
        write_output(path, ["a", "b"], [[1, 2], [3, 4]])
        assert os.path.exists(f"{path}.csv")

        with open(f"{path}.csv") as fh:
            reader = csv.reader(fh)
            rows = list(reader)
        assert rows[0] == ["a", "b"]
        assert len(rows) == 3

    def test_write_output_compressed(self, tmp_dir):
        path = os.path.join(tmp_dir, "test_zip")
        write_output(path, ["x"], [[1], [2]], compress=True)
        assert os.path.exists(f"{path}.csv.zip")
        assert zipfile.is_zipfile(f"{path}.csv.zip")
        with open_csv_text(f"{path}.csv") as fh:
            assert list(csv.reader(fh)) == [["x"], ["1"], ["2"]]
        assert csv_artifact_exists(f"{path}.csv")

    def test_streaming_compressed_writer(self, tmp_dir):
        path = os.path.join(tmp_dir, "streamed")
        with open_output_writer(path, ["value"], compress=True) as writer:
            for value in range(10):
                writer.writerow([value])
        with open_csv_text(f"{path}.csv") as fh:
            rows = list(csv.reader(fh))
        assert rows[0] == ["value"]
        assert rows[-1] == ["9"]
        assert not os.path.exists(f"{path}.csv.zip.tmp")

    def test_interrupted_compressed_writer_publishes_nothing(self, tmp_dir):
        path = os.path.join(tmp_dir, "interrupted")
        with (
            pytest.raises(RuntimeError, match="generation stopped"),
            open_output_writer(path, ["value"], compress=True) as writer,
        ):
            writer.writerow([1])
            raise RuntimeError("generation stopped")
        assert not os.path.exists(f"{path}.csv.zip")
        assert not os.path.exists(f"{path}.csv.zip.tmp")


class TestAppendCsv:
    def test_append_creates_file_with_header(self, tmp_dir):
        path = os.path.join(tmp_dir, "x.csv")
        append_csv(path, ["a", "b"], [[1, 2]])
        with open(path) as fh:
            rows = list(csv.reader(fh))
        assert rows[0] == ["a", "b"]
        assert rows[1] == ["1", "2"]

    def test_append_existing_file_skips_header(self, tmp_dir):
        path = os.path.join(tmp_dir, "x.csv")
        append_csv(path, ["a", "b"], [[1, 2]])
        append_csv(path, ["a", "b"], [[3, 4]])
        with open(path) as fh:
            rows = list(csv.reader(fh))
        assert rows == [["a", "b"], ["1", "2"], ["3", "4"]]
