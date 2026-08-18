# Copyright (c) 2026 Santander Group
# SPDX-License-Identifier: Apache-2.0

"""Tests for gen_fraud_graph.generator (workload planning, workers, pipeline)."""

from __future__ import annotations

import csv
import os

import pytest

from gen_fraud_graph.config import Config
from gen_fraud_graph.generator import (
    FraudGraphGenerator,
    _generate_accounts_chunk,
    _generate_transactions_chunk,
    _prepare_output_directory,
    _split_workload,
)


class TestWorkloadPlanning:
    def test_split_workload_distributes_remainder(self):
        shards = _split_workload(10, 3)
        assert shards == [(0, 4), (4, 3), (7, 3)]
        assert sum(count for _, count in shards) == 10

    def test_split_workload_handles_exact_division(self):
        shards = _split_workload(12, 4)
        assert shards == [(0, 3), (3, 3), (6, 3), (9, 3)]


class TestGeneratorWorkers:
    def test_accounts_chunk_csv(self, tmp_dir):
        msg = _generate_accounts_chunk(0, 0, 0, 20, "fake", 16, tmp_dir, "csv")
        assert "Generated" in msg
        assert os.path.exists(os.path.join(tmp_dir, "accounts", "accounts_0_0.csv"))

    def test_accounts_chunk_neptune(self, tmp_dir):
        _generate_accounts_chunk(0, 0, 0, 10, "fake", 16, tmp_dir, "neptune")
        path = os.path.join(tmp_dir, "accounts", "accounts_0_0.csv")
        with open(path) as fh:
            header = next(csv.reader(fh))
        assert "~id" in header

    def test_accounts_chunk_resume_complete(self, tmp_dir):
        _generate_accounts_chunk(0, 0, 0, 5, "fake", 16, tmp_dir, "csv")
        msg = _generate_accounts_chunk(0, 0, 0, 5, "fake", 16, tmp_dir, "csv")
        assert "Skipped" in msg

    def test_accounts_chunk_resume_partial(self, tmp_dir):
        _generate_accounts_chunk(0, 0, 0, 5, "fake", 16, tmp_dir, "csv")
        msg = _generate_accounts_chunk(0, 0, 0, 10, "fake", 16, tmp_dir, "csv")
        assert "Generated" in msg
        path = os.path.join(tmp_dir, "accounts", "accounts_0_0.csv")
        with open(path) as fh:
            rows = list(csv.reader(fh))
        # header + 10 data rows
        assert len(rows) == 11

    def test_accounts_chunk_resume_matches_clean_generation(self, tmp_dir):
        resumed = os.path.join(tmp_dir, "resumed")
        clean = os.path.join(tmp_dir, "clean")
        _generate_accounts_chunk(0, 0, 0, 5, "fake", 16, resumed, "csv", 7)
        _generate_accounts_chunk(0, 0, 0, 10, "fake", 16, resumed, "csv", 7)
        _generate_accounts_chunk(0, 0, 0, 10, "fake", 16, clean, "csv", 7)

        with open(os.path.join(resumed, "accounts", "accounts_0_0.csv")) as fh:
            resumed_rows = list(csv.reader(fh))
        with open(os.path.join(clean, "accounts", "accounts_0_0.csv")) as fh:
            clean_rows = list(csv.reader(fh))
        assert resumed_rows == clean_rows

    def test_transactions_chunk_csv(self, tmp_dir):
        msg = _generate_transactions_chunk(0, 0, 0, 20, 100, "fake", 16, tmp_dir, "csv")
        assert "Generated" in msg
        assert os.path.exists(os.path.join(tmp_dir, "transactions", "transactions_0_0.csv"))

    def test_transactions_chunk_neptune(self, tmp_dir):
        _generate_transactions_chunk(0, 0, 0, 20, 100, "fake", 16, tmp_dir, "neptune")
        path = os.path.join(tmp_dir, "transactions", "transactions_0_0.csv")
        with open(path) as fh:
            header = next(csv.reader(fh))
        assert "~from" in header

    def test_transactions_chunk_resume_complete(self, tmp_dir):
        _generate_transactions_chunk(0, 0, 0, 5, 50, "fake", 16, tmp_dir, "csv")
        msg = _generate_transactions_chunk(0, 0, 0, 5, 50, "fake", 16, tmp_dir, "csv")
        assert "Skipped" in msg

    def test_transactions_chunk_resume_partial(self, tmp_dir):
        _generate_transactions_chunk(0, 0, 0, 5, 50, "fake", 16, tmp_dir, "csv")
        msg = _generate_transactions_chunk(0, 0, 0, 10, 50, "fake", 16, tmp_dir, "csv")
        assert "Generated" in msg

    def test_transactions_chunk_resume_matches_clean_generation(self, tmp_dir):
        resumed = os.path.join(tmp_dir, "resumed")
        clean = os.path.join(tmp_dir, "clean")
        _generate_transactions_chunk(0, 0, 0, 5, 50, "fake", 16, resumed, "csv", 7)
        _generate_transactions_chunk(0, 0, 0, 10, 50, "fake", 16, resumed, "csv", 7)
        _generate_transactions_chunk(0, 0, 0, 10, 50, "fake", 16, clean, "csv", 7)

        with open(os.path.join(resumed, "transactions", "transactions_0_0.csv")) as fh:
            resumed_rows = list(csv.reader(fh))
        with open(os.path.join(clean, "transactions", "transactions_0_0.csv")) as fh:
            clean_rows = list(csv.reader(fh))
        assert resumed_rows == clean_rows

    def test_resume_rejects_mismatched_header(self, tmp_dir):
        _generate_accounts_chunk(0, 0, 0, 5, "fake", 16, tmp_dir, "csv")
        with pytest.raises(ValueError, match="header"):
            _generate_accounts_chunk(0, 0, 0, 10, "fake", 16, tmp_dir, "neptune")


class TestFraudGraphGenerator:
    def test_full_pipeline(self, small_config):
        gen = FraudGraphGenerator(small_config)
        gen.run()

        out = small_config.output_dir
        assert os.path.isdir(os.path.join(out, "accounts"))
        assert os.path.isdir(os.path.join(out, "transactions"))
        assert os.path.isdir(os.path.join(out, "fraud"))

        # Check that files are non-empty
        acc_files = os.listdir(os.path.join(out, "accounts"))
        assert len(acc_files) >= 1
        tx_files = os.listdir(os.path.join(out, "transactions"))
        assert len(tx_files) >= 1

    def test_skip_accounts(self, small_config):
        gen = FraudGraphGenerator(small_config)
        gen.run(skip_accounts=True)

        out = small_config.output_dir
        # accounts dir should not exist since we skipped
        assert not os.path.isdir(os.path.join(out, "accounts"))
        assert os.path.isdir(os.path.join(out, "transactions"))
        assert os.path.isdir(os.path.join(out, "fraud"))

    def test_manifest_rejects_incompatible_shard_plan(self, tmp_dir):
        initial = Config(
            scale_factor=0.0001,
            num_fraud_rings=0,
            workers=1,
            output_dir=tmp_dir,
        )
        _prepare_output_directory(initial)

        changed = Config(
            scale_factor=0.0001,
            num_fraud_rings=0,
            workers=2,
            output_dir=tmp_dir,
        )
        with pytest.raises(ValueError, match="workers"):
            _prepare_output_directory(changed)

    def test_manifest_rejects_legacy_output_without_manifest(self, tmp_dir):
        account_dir = os.path.join(tmp_dir, "accounts")
        os.makedirs(account_dir)
        with open(os.path.join(account_dir, "accounts_0_0.csv"), "w") as fh:
            fh.write("account_id\nacc_0\n")

        cfg = Config(scale_factor=0.0001, num_fraud_rings=0, output_dir=tmp_dir)
        with pytest.raises(ValueError, match="without generation_manifest.json"):
            _prepare_output_directory(cfg)
