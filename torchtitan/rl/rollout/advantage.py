# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Advantage estimator: a post-scoring step run by the ``Rollouter``.

After a group is scored, this turns the group's rewards into per-rollout advantages
(in group order) that the trainer/loss consumes directly.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass

from torchtitan.config import Configurable
from torchtitan.rl.rollout.types import RolloutGroup


class AdvantageEstimator(Configurable):
    """Group-relative advantage: `A_i = (r_i - baseline_i) / denom_i`.

    Example, rewards [1, 0, 0, 0]:

        leave_one_out  std_normalize  advantages
        False          False          [0.75, -0.25, -0.25, -0.25]   baseline: mean of all 4
        False          True           [1.73, -0.58, -0.58, -0.58]   / population std 0.433
        True           False          [1.00, -0.33, -0.33, -0.33]   baseline: mean of the other 3
        True           True           [1.00, -0.58, -0.58, -0.58]   / sample std of the other 3
                                                                    (rollout 0's others are equal: not divided)
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        should_std_normalize: bool = False
        """Divide the centered advantage by the group reward std (+eps) — standard GRPO.
        False (default) = mean-baseline only (Dr.GRPO)."""

        use_leave_one_out_baseline: bool = False
        """Compute each rollout's baseline (and sample std when normalizing) over the
        other `G - 1` rollouts in its group."""

    def __init__(self, config: Config) -> None:
        self.should_std_normalize: bool = config.should_std_normalize
        self.use_leave_one_out_baseline: bool = config.use_leave_one_out_baseline

    def __call__(self, group: RolloutGroup) -> list[float]:
        """Return per-rollout advantages, in group order."""
        rewards = [rollout.reward for rollout in group.rollouts]

        if self.use_leave_one_out_baseline:
            advantages: list[float] = []
            for index, reward in enumerate(rewards):
                other_rewards = rewards[:index] + rewards[index + 1 :]
                if not other_rewards:
                    advantages.append(0.0)
                    continue

                advantage = reward - statistics.fmean(other_rewards)

                # Equal rewards have zero spread; normalizing would divide by float rounding noise.
                if self.should_std_normalize and min(other_rewards) != max(
                    other_rewards
                ):
                    advantage /= statistics.stdev(other_rewards) + 1e-6

                advantages.append(advantage)
            return advantages

        group_mean = sum(rewards) / len(rewards)
        denom = (
            (statistics.pstdev(rewards) + 1e-6) if self.should_std_normalize else 1.0
        )
        return [(reward - group_mean) / denom for reward in rewards]
