# Copyright (c) 2026 Santander Group
# SPDX-License-Identifier: Apache-2.0

"""Tests for gen_fraud_graph.config."""

from __future__ import annotations

import pytest

from gen_fraud_graph.config import Config


class TestConfig:
    def test_defaults(self):
        cfg = Config()
        assert cfg.num_accounts == 10_000_000
        assert cfg.num_transactions == 90_000_000
        assert cfg.num_fraud_rings == 1000

    def test_scale_factor(self):
        cfg = Config(scale_factor=0.01)
        assert cfg.num_accounts == 100_000
        assert cfg.num_transactions == 900_000
        assert cfg.num_fraud_rings == max(10, int(1000 * 0.01))

    def test_explicit_fraud_rings(self):
        cfg = Config(num_fraud_rings=42)
        assert cfg.num_fraud_rings == 42

    def test_tiny_scale(self):
        cfg = Config(scale_factor=0.0001)
        assert cfg.num_accounts == 1_000
        assert cfg.num_transactions == 9_000
        assert cfg.num_fraud_rings >= 10

    @pytest.mark.parametrize("scale", [0, -0.1, float("inf"), float("nan"), True, "1"])
    def test_rejects_non_positive_or_non_finite_scale(self, scale):
        with pytest.raises(ValueError, match="finite and greater than zero"):
            Config(scale_factor=scale)

    @pytest.mark.parametrize(
        ("overrides", "message"),
        [
            ({"workers": 0}, "workers must be a positive integer"),
            ({"batches_per_worker": 0}, "batches_per_worker must be a positive integer"),
            ({"embedding_dim": 0}, "embedding_dim must be a positive integer"),
            ({"num_fraud_rings": -1}, "num_fraud_rings must be a non-negative integer"),
            (
                {"fraud_ring_depth_range": (4,)},
                "fraud_ring_depth_range must contain exactly two integer depths",
            ),
            ({"fraud_ring_depth_range": (1, 4)}, "minimum fraud ring depth"),
            ({"fraud_ring_depth_range": (5, 4)}, "maximum fraud ring depth"),
            ({"embedding_provider": "remote"}, "embedding_provider must be one of"),
            ({"output_format": "json"}, "output_format must be one of"),
        ],
    )
    def test_rejects_invalid_generation_boundaries(self, overrides, message):
        with pytest.raises(ValueError, match=message):
            Config(**overrides)

    def test_rejects_positive_transactions_with_one_account(self):
        with pytest.raises(ValueError, match="at least 2 accounts"):
            Config(scale_factor=0.0000001, num_fraud_rings=0)

    def test_rejects_scale_that_cannot_fit_all_configured_rings(self):
        with pytest.raises(ValueError, match="can require up to 70 distinct"):
            Config(scale_factor=0.000001, num_fraud_rings=10)

    def test_allows_an_explicit_empty_dataset(self):
        cfg = Config(scale_factor=0.00000001, num_fraud_rings=0)
        assert cfg.num_accounts == 0
        assert cfg.num_transactions == 0
