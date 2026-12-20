# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from unittest.mock import MagicMock

import pytest

from torchtitan.rl.generator.generator import Generator
from torchtitan.rl.generator.vllm.engine import _request_priority


def test_request_priority_laggard_first_orders_turns_within_group() -> None:
    # Default mode preserves group_id and maps negative validation ids to -1.
    assert _request_priority(5, 20, laggard_first=False) == 5
    assert _request_priority(-3, 0, laggard_first=False) == -1

    # Laggard-first keeps validation at -1 and older groups strictly ahead of
    # newer ones, while prioritizing lower turn indices within the same group.
    assert _request_priority(-7, 10, laggard_first=True) == -1
    g0_t5 = _request_priority(0, 5, laggard_first=True)
    g0_t25 = _request_priority(0, 25, laggard_first=True)
    g0_t150 = _request_priority(0, 150, laggard_first=True)
    g1_t0 = _request_priority(1, 0, laggard_first=True)
    assert g0_t5 < g0_t25 < g0_t150 < g1_t0
    assert g0_t150 == 99
    assert g1_t0 == 100


def test_generator_config_rejects_non_positive_interp_tuning() -> None:
    with pytest.raises(ValueError, match="gil_switch_interval_s"):
        Generator.Config(model=MagicMock(), gil_switch_interval_s=0.0)
    with pytest.raises(ValueError, match="gc_gen0_threshold"):
        Generator.Config(model=MagicMock(), gc_gen0_threshold=0)
