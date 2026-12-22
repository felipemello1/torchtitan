# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU tests for training batch builder packing (fixed-bin LPT, FFD fallback) and image microbatches."""

import dataclasses
import itertools
import math
import random
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from renderers import PlaceholderRange
from torchtitan.components.data.balancing import document_attention_cost
from torchtitan.components.data.multimodal.mrope import get_mrope_positions
from torchtitan.components.data.multimodal.vision_processor import (
    PixelBudgetResize,
    VisionProcessor,
)
from torchtitan.components.renderer import hash_image_file
from torchtitan.models.common.attention.attention import (
    create_varlen_metadata_for_document,
)
from torchtitan.models.qwen3_5 import QWEN3_5_VISION_PROCESSOR_KWARGS
from torchtitan.rl.rollout.types import PromptImage, RolloutTurnID

from torchtitan.rl.trainer import (
    training_batch_builder as training_batch_builder_module,
)
from torchtitan.rl.trainer.training_batch_builder import (
    fill_bins,
    swap_samples_between_bins,
    TrainingBatch,
    TrainingBatchBuilder,
)
from torchtitan.rl.trainer.training_sample_builder import (
    TrainingSample,
    TrainingSampleGroup,
)


def _make_samples(lengths: list[int]) -> list[TrainingSample]:
    return [
        TrainingSample(
            min_policy_version=0,
            max_policy_version=0,
            rollout_id=RolloutTurnID(group_id=0, rollout_id=index, turn_id=0),
            token_ids=np.arange(length + 1),
            loss_mask=np.array([False] + [True] * length),
            logprobs=np.zeros(length + 1, dtype=np.float32),
            advantage=np.zeros(length + 1, dtype=np.float32),
        )
        for index, length in enumerate(lengths)
    ]


def test_padding_workload_matches_existing_full_length_segments() -> None:
    training_batch_builder = TrainingBatchBuilder.Config(max_num_documents=20, rdma_min_tensor_bytes=None).build(
        num_tokens_per_microbatch_per_dp_rank=60,
        max_context_length=10,
        num_prompts_per_train_step=1,
        dp_degree=1,
        pad_id=0,
        temperature=1.0,
        num_topk_logprobs=0,
        replays_kept_sets=False,
    )
    long_samples = _make_samples([8] * 6)
    short_samples = _make_samples([1] * 20)

    assert training_batch_builder._attention_workload(long_samples) == 6 * 8**2 + 10**2 + 2**2
    assert training_batch_builder._attention_workload(short_samples) == 20 + 4 * 10**2
    assert training_batch_builder._attention_workload([]) == 6 * 10**2

    for samples in (long_samples, short_samples, []):
        microbatch = training_batch_builder._pack_training_samples(samples)
        num_padding_segments = int(
            ((microbatch.positions == 0) & microbatch.padding_mask).sum().item()
        )
        assert num_padding_segments <= 6


def test_lpt_uses_padding_workload_for_full_length_documents() -> None:
    training_batch_builder = TrainingBatchBuilder.Config(rdma_min_tensor_bytes=None).build(
        num_tokens_per_microbatch_per_dp_rank=48,
        max_context_length=8,
        num_prompts_per_train_step=1,
        dp_degree=2,
        pad_id=0,
        temperature=1.0,
        num_topk_logprobs=0,
        replays_kept_sets=False,
    )
    samples = _make_samples([8] * 3 + [2] * 16)

    assignments = training_batch_builder._assign_training_samples_to_microbatches(samples)

    assert [
        training_batch_builder._attention_workload(rank_samples)
        for row in assignments
        for rank_samples in row
    ] == [288, 264]
    assert sorted(
        sum(map(training_batch_builder.num_tokens_to_pack, rank_samples))
        for row in assignments
        for rank_samples in row
    ) == [26, 30]


def test_lpt_does_not_leave_a_full_length_document_in_an_expensive_bin() -> None:
    training_batch_builder = TrainingBatchBuilder.Config(rdma_min_tensor_bytes=None).build(
        num_tokens_per_microbatch_per_dp_rank=20,
        max_context_length=10,
        num_prompts_per_train_step=1,
        dp_degree=2,
        pad_id=0,
        temperature=1.0,
        num_topk_logprobs=0,
        replays_kept_sets=False,
    )
    samples = _make_samples([10, 5, 5, 5, 5])

    assignments = training_batch_builder._assign_training_samples_to_microbatches(samples)

    assert [
        training_batch_builder._attention_workload(rank_samples)
        for row in assignments
        for rank_samples in row
    ] == [150, 100]


def test_lpt_rebalances_ffd_bins_with_document_limit() -> None:
    training_batch_builder = TrainingBatchBuilder.Config(max_num_documents=3, rdma_min_tensor_bytes=None).build(
        num_tokens_per_microbatch_per_dp_rank=8,
        max_context_length=4,
        num_prompts_per_train_step=1,
        dp_degree=2,
        pad_id=0,
        temperature=1.0,
        num_topk_logprobs=0,
        replays_kept_sets=False,
    )
    samples = _make_samples([4, 4, 3, 3, 3, 3, 2, 2])

    assignments = training_batch_builder._assign_training_samples_to_microbatches(samples)

    assert [
        [training_batch_builder._attention_workload(rank_samples) for rank_samples in microbatch]
        for microbatch in assignments
    ] == [[26, 26], [22, 22]]
    assert all(
        len(rank_samples) <= 3
        and sum(map(training_batch_builder.num_tokens_to_pack, rank_samples)) <= 8
        for microbatch in assignments
        for rank_samples in microbatch
    )
    assert sorted(
        sample.rollout_id.rollout_id
        for microbatch in assignments
        for rank_samples in microbatch
        for sample in rank_samples
    ) == list(range(len(samples)))


def test_lpt_falls_back_when_ffd_fits_but_lpt_cannot() -> None:
    training_batch_builder = TrainingBatchBuilder.Config(max_num_documents=3, rdma_min_tensor_bytes=None).build(
        num_tokens_per_microbatch_per_dp_rank=6,
        max_context_length=3,
        num_prompts_per_train_step=1,
        dp_degree=1,
        pad_id=0,
        temperature=1.0,
        num_topk_logprobs=0,
        replays_kept_sets=False,
    )
    samples = _make_samples([3] * 8 + [2] * 9)
    assert training_batch_builder._pack_with_lpt(samples, target_num_bins=7) is None

    assignments = training_batch_builder._assign_training_samples_to_microbatches(samples)

    assert len(assignments) == 7
    assert [
        sum(training_batch_builder.num_tokens_to_pack(sample) for sample in rank_samples)
        for (rank_samples,) in assignments
    ] == [6] * 7
    assert (
        sorted(len(rank_samples) for (rank_samples,) in assignments)
        == [2] * 4 + [3] * 3
    )


def test_three_pp_microbatches_balance_rank_costs_within_step() -> None:
    training_batch_builder = TrainingBatchBuilder.Config(max_num_documents=1, rdma_min_tensor_bytes=None).build(
        num_tokens_per_microbatch_per_dp_rank=10,
        max_context_length=10,
        num_prompts_per_train_step=1,
        dp_degree=2,
        pad_id=0,
        temperature=1.0,
        num_topk_logprobs=0,
        replays_kept_sets=False,
    )
    samples = _make_samples([10, 9, 8, 7, 6, 5])

    assignments = training_batch_builder._assign_training_samples_to_microbatches(
        samples, num_pp_microbatches=3
    )

    assert len(assignments) == 3
    workloads = [
        [training_batch_builder._attention_workload(rank_samples) for rank_samples in microbatch]
        for microbatch in assignments
    ]
    assert workloads == [[100, 82], [58, 68], [50, 52]]
    assert [sum(rank_workloads) for rank_workloads in zip(*workloads)] == [208, 202]


def test_packing_preserves_all_samples_and_capacity_constraints() -> None:
    rng = random.Random(42)
    for _ in range(40):
        pad_multiple = rng.choice([1, 2, 4, 8])
        seq_len = rng.randint(3, 12) * pad_multiple
        num_rows = rng.randint(1, 3)
        dp_degree = rng.randint(1, 4)
        num_pp_microbatches = rng.choice([1, 3])
        max_num_documents = rng.choice([None, 1, 3, 6])
        training_batch_builder = TrainingBatchBuilder.Config(
            max_num_documents=max_num_documents,
            per_sample_pad_multiple=pad_multiple,
            rdma_min_tensor_bytes=None,
        ).build(
            num_tokens_per_microbatch_per_dp_rank=num_rows * seq_len,
            max_context_length=seq_len,
            num_prompts_per_train_step=1,
            dp_degree=dp_degree,
            pad_id=0,
            temperature=1.0,
            num_topk_logprobs=0,
            replays_kept_sets=False,
        )
        samples = _make_samples(
            [rng.randint(1, seq_len) for _ in range(rng.randint(1, 30))]
        )

        assignments = training_batch_builder._assign_training_samples_to_microbatches(
            samples, num_pp_microbatches=num_pp_microbatches
        )

        assert len(assignments) % num_pp_microbatches == 0
        assert all(len(row) == dp_degree for row in assignments)
        for row in assignments:
            for rank_samples in row:
                assert sum(map(training_batch_builder.num_tokens_to_pack, rank_samples)) <= (
                    num_rows * seq_len
                )
                if max_num_documents is not None:
                    assert len(rank_samples) <= max_num_documents
                microbatch = training_batch_builder._pack_training_samples(rank_samples)
                assert int((~microbatch.padding_mask).sum()) == sum(
                    len(sample.token_ids) - 1 for sample in rank_samples
                )
        assert sorted(
            sample.rollout_id.rollout_id
            for row in assignments
            for rank_samples in row
            for sample in rank_samples
        ) == list(range(len(samples)))


def test_fill_bins_leaves_no_gap_where_first_fit_needs_another_bin() -> None:
    assert fill_bins([4, 4, 3, 3, 3, 3], [10, 10]) == [[0, 2, 3], [1, 4, 5]]
    # One token over capacity, or a sample longer than every bin.
    assert fill_bins([4, 4, 4, 3, 3, 3], [10, 10]) is None
    assert fill_bins([7], [6, 6]) is None


def test_fill_bins_stops_at_the_sample_limit() -> None:
    assert fill_bins([2] * 6, [12, 12]) == [[0, 1, 2, 3, 4, 5], []]
    assert fill_bins([2] * 6, [12, 12], max_samples_per_bin=3) == [
        [0, 1, 2],
        [3, 4, 5],
    ]
    assert fill_bins([2] * 7, [12, 12], max_samples_per_bin=3) is None


# About 4 and 60 samples per bin.
@pytest.mark.parametrize("large_capacity", [2048, 32768])
def test_fill_bins_places_every_sample_of_a_nearly_full_batch(large_capacity) -> None:
    rng = random.Random(0)
    sample_lens = sorted((rng.randint(100, 1000) for _ in range(400)), reverse=True)
    # 4 bins of 1,024 tokens, and as few large ones as leave at least 1% spare.
    num_large_bins = math.ceil((1.01 * sum(sample_lens) - 4 * 1024) / large_capacity)
    bin_capacities = [1024] * 4 + [large_capacity] * num_large_bins

    bins = fill_bins(sample_lens, bin_capacities)

    assert bins is not None
    assert sorted(index for bin_ in bins for index in bin_) == list(range(400))
    for bin_, capacity in zip(bins, bin_capacities, strict=True):
        assert sum(sample_lens[index] for index in bin_) <= capacity


def _trained_samples(batch: TrainingBatch) -> list[list[tuple[float, ...]]]:
    """Each packed sample's non-padding (input, label, logprob, advantage, is_loss) rows, sorted."""
    samples = []
    for row in itertools.chain.from_iterable(batch.microbatch_groups):
        for microbatch in row:
            fields = torch.stack(
                [
                    microbatch.input,
                    microbatch.labels,
                    microbatch.generator_logprobs,
                    microbatch.advantages,
                    microbatch.loss_mask,
                ],
                dim=-1,
            )
            starts = (microbatch.positions == 0).nonzero()[1:].flatten().tolist()
            for sample, is_padding in zip(
                fields.tensor_split(starts),
                microbatch.padding_mask.tensor_split(starts),
                strict=True,
            ):
                if not is_padding.all():
                    samples.append(
                        [tuple(token) for token in sample[~is_padding].tolist()]
                    )
    return sorted(samples)


@pytest.mark.parametrize(
    ("lengths", "dp_degree", "config", "full_lens", "padded_lens"),
    [
        pytest.param(
            [13, 11, 10, 9, 7, 6, 5, 3, 3],
            2,
            {},
            [16] * 3,
            [16, 16, 4],
            id="last_smaller",
        ),
        pytest.param([8, 8] + [4] * 4, 1, {}, [16] * 2, [16, 16], id="no_padding"),
        pytest.param(
            [7, 7, 6, 6, 3, 3], 1, {}, [16] * 3, [16, 16], id="one_microbatch_fewer"
        ),
        pytest.param([16, 16, 16, 5, 3], 3, {}, [16] * 2, [16, 8], id="idle_rank"),
        pytest.param([5], 2, {}, [16], [8], id="short_sample"),
        pytest.param([15], 2, {}, [16], [16], id="sample_near_capacity"),
        pytest.param(
            [4] * 6, 1, {"max_num_documents": 2}, [16] * 3, [8] * 3, id="document_limit"
        ),
        pytest.param(
            [5, 5, 3],
            1,
            {"per_sample_pad_multiple": 4},
            [16] * 2,
            [8, 12],
            id="padded_samples",
        ),
    ],
)
def test_microbatch_pad_multiple_trains_the_same_samples_with_less_padding(
    lengths, dp_degree, config, full_lens, padded_lens
) -> None:
    samples = _make_samples(lengths)
    for index, sample in enumerate(samples):
        num_tokens = len(sample.token_ids)
        sample.token_ids = 100 * index + np.arange(num_tokens)
        sample.logprobs = -np.arange(num_tokens, dtype=np.float32)
        sample.advantage = np.full(num_tokens, index + 1, dtype=np.float32)
        sample.loss_mask[1] = False
    batches = []
    for microbatch_pad_multiple in (None, 4):
        training_batch_builder = TrainingBatchBuilder.Config(
            microbatch_pad_multiple=microbatch_pad_multiple,
            rdma_min_tensor_bytes=None,
            **config,
        ).build(
            num_tokens_per_microbatch_per_dp_rank=16,
            max_context_length=16,
            num_prompts_per_train_step=1,
            dp_degree=dp_degree,
            pad_id=0,
            temperature=1.0,
            num_topk_logprobs=0,
            replays_kept_sets=False,
        )
        # A group whose samples were all filtered out rides along with the next one.
        for group_id, group_samples in enumerate([[], samples]):
            batch, _ = training_batch_builder.add_training_samples(
                training_sample_group=TrainingSampleGroup(
                    group_id=group_id, training_samples=group_samples, metrics=[]
                )
            )
        batches.append(batch)

    full, padded = batches
    for batch, microbatch_lens in ((full, full_lens), (padded, padded_lens)):
        assert [
            [len(microbatch.input) for microbatch in row]
            for [row] in batch.microbatch_groups
        ] == [[num_tokens] * dp_degree for num_tokens in microbatch_lens]
        [padding_frac] = [
            metric.value.value
            for metric in batch.metrics
            if metric.key == "train_batch/padding_frac"
        ]
        assert padding_frac == pytest.approx(
            1 - sum(lengths) / (dp_degree * sum(microbatch_lens))
        )
        assert batch.group_ids == [0, 1]
    assert _trained_samples(padded) == _trained_samples(full)
    assert len(_trained_samples(padded)) == len(lengths)
    assert torch.equal(padded.global_loss_token_counts, full.global_loss_token_counts)


@pytest.mark.parametrize(
    ("config", "num_pp_microbatches", "error"),
    [
        ({"microbatch_pad_multiple": 5}, 1, r"\(5\) must divide"),
        ({"microbatch_pad_multiple": 4}, 2, "needs num_pp_microbatches=1, got 2"),
        ({"microbatch_pad_multiple": 1, "num_mtp_layers": 2}, 1, "at least num_mtp"),
    ],
)
def test_microbatch_pad_multiple_rejects_lengths_that_cannot_train(
    config, num_pp_microbatches, error
) -> None:
    with pytest.raises(ValueError, match=error):
        TrainingBatchBuilder.Config(rdma_min_tensor_bytes=None, **config).build(
            num_tokens_per_microbatch_per_dp_rank=16,
            max_context_length=16,
            num_prompts_per_train_step=1,
            dp_degree=1,
            num_pp_microbatches=num_pp_microbatches,
            pad_id=0,
            temperature=1.0,
            num_topk_logprobs=0,
            replays_kept_sets=False,
        )


def test_ranks_take_turns_at_the_heaviest_repacked_bin() -> None:
    training_batch_builder = TrainingBatchBuilder.Config(
        microbatch_pad_multiple=4, rdma_min_tensor_bytes=None
    ).build(
        num_tokens_per_microbatch_per_dp_rank=16,
        max_context_length=16,
        num_prompts_per_train_step=1,
        dp_degree=2,
        pad_id=0,
        temperature=1.0,
        num_topk_logprobs=0,
        replays_kept_sets=False,
    )

    grid = training_batch_builder._assign_training_samples_to_microbatches(
        _make_samples([13, 11, 10, 9, 7, 6, 5, 3, 3])
    )

    assert [
        [[len(sample.token_ids) - 1 for sample in samples] for samples in row]
        for row in grid
    ] == [[[13], [11, 5]], [[9, 7], [10, 6]], [[3], [3]]]
    full_bin_workloads = [
        [training_batch_builder._attention_workload(samples) for samples in row]
        for row in grid[:2]
    ]
    assert full_bin_workloads == [[178, 146], [130, 136]]


def _swap_sample_lens(
    bins: list[list[int]], *, capacity: int, dp_degree: int
) -> list[list[int]]:
    """`swap_samples_between_bins` on bins of sample lengths, longest first in each bin."""
    sample_lens = [length for bin_ in bins for length in bin_]
    indices = iter(range(len(sample_lens)))
    new_bins = swap_samples_between_bins(
        sample_lens,
        [[next(indices) for _ in bin_] for bin_ in bins],
        [capacity] * len(bins),
        dp_degree=dp_degree,
        num_pp_microbatches=1,
        max_context_length=capacity,
        can_move=[True] * len(sample_lens),
    )
    return [[sample_lens[index] for index in bin_] for bin_ in new_bins]


@pytest.mark.parametrize(
    ("bins", "dp_degree", "swapped_bins"),
    [
        pytest.param(
            [[11, 5], [10, 6], [8, 4, 2], [9, 7]],
            2,
            [[11, 4], [10, 6], [9, 5, 2], [8, 7]],
            id="docstring_example",
        ),
        pytest.param(
            [[11, 5], [10, 6], [8, 5, 2], [9, 7]],
            2,
            [[11, 5], [10, 6], [9, 5, 2], [8, 7]],
            id="only_the_second_microbatch_can_improve",
        ),
        pytest.param(
            [[8, 8], [8, 8], [], []], 4, [[8], [8], [8], [8]], id="two_empty_ranks"
        ),
        pytest.param([[4, 4, 4, 4], []], 2, [[4, 4], [4, 4]], id="two_moves_to_a_bin"),
        pytest.param([[16], [16], [16], []], 2, [[16], [16], [16], []], id="no_swap"),
    ],
)
def test_swap_samples_between_bins(bins, dp_degree, swapped_bins) -> None:
    assert _swap_sample_lens(bins, capacity=16, dp_degree=dp_degree) == swapped_bins


def test_swap_limit_stops_after_the_best_first_swap(monkeypatch) -> None:
    monkeypatch.setattr(training_batch_builder_module, "_MAX_SWAPS_TRIED", 1)

    # The docstring's example, without its second swap.
    assert _swap_sample_lens(
        [[11, 5], [10, 6], [8, 4, 2], [9, 7]], capacity=16, dp_degree=2
    ) == [[11, 4], [10, 6], [8, 5, 2], [9, 7]]
    # Costs 74, 72 and 86, padding included. Swapping 7 and 2 also lowers the first rank: 54, 72, 66.
    assert _swap_sample_lens([[7, 5], [6], [2, 1]], capacity=12, dp_degree=3) == [
        [5, 2],
        [6],
        [7, 1],
    ]


def _pack_with_and_without_balancing(
    samples: list[TrainingSample],
    *,
    num_tokens: int,
    max_context_length: int,
    dp_degree: int,
    num_pp_microbatches: int = 1,
    **config,
) -> tuple[TrainingBatch, TrainingBatch]:
    """The samples' TrainingBatch by default, then with balance_attention_across_dp_ranks."""
    batches = []
    for balancing_config in ({}, {"balance_attention_across_dp_ranks": True}):
        training_batch_builder = TrainingBatchBuilder.Config(
            rdma_min_tensor_bytes=None,
            **balancing_config,
            **config,
        ).build(
            num_tokens_per_microbatch_per_dp_rank=num_tokens,
            max_context_length=max_context_length,
            num_prompts_per_train_step=1,
            dp_degree=dp_degree,
            num_pp_microbatches=num_pp_microbatches,
            pad_id=0,
            temperature=1.0,
            num_topk_logprobs=0,
            replays_kept_sets=False,
        )
        batch, _ = training_batch_builder.add_training_samples(
            training_sample_group=TrainingSampleGroup(
                group_id=0, training_samples=samples, metrics=[]
            )
        )
        batches.append(batch)
    return batches[0], batches[1]


def _slowest_rank_costs(batch: TrainingBatch) -> list[int]:
    """Each microbatch group's highest attention cost of a DP rank, padding included."""
    return [
        max(
            sum(int(document_attention_cost(microbatch)) for microbatch in rank)
            for rank in zip(*group, strict=True)
        )
        for group in batch.microbatch_groups
    ]


def test_balancing_attention_compares_ranks_over_a_pipeline_group() -> None:
    batches = _pack_with_and_without_balancing(
        _make_samples([13, 12, 10, 8, 6, 5]),
        num_tokens=16,
        max_context_length=16,
        dp_degree=2,
        num_pp_microbatches=2,
    )

    # [13] [8, 5] | [12] [10, 6] costs 276 | 296. Swapping 6 and 5 leaves 282 | 286. Balancing each
    # microbatch alone would give 304 | 264.
    assert [_slowest_rank_costs(batch) for batch in batches] == [[296], [286]]


def test_balancing_attention_keeps_every_token_and_never_raises_the_cost() -> None:
    rng = random.Random(0)
    num_lowered = 0
    for _ in range(150):
        pad_multiple = rng.choice([1, 2, 4])
        max_context_length = rng.randint(2, 40) * pad_multiple
        num_tokens = max_context_length + rng.randint(0, 80) * pad_multiple
        num_pp_microbatches = rng.choice([1, 1, 3])
        max_num_documents = rng.choice([None, None, None, 1, 4])
        # Any lengths, only short samples, or only samples without room for padding.
        min_len, max_len = rng.choice(
            [(1, max_context_length)] * 2
            + [(1, max(1, max_context_length // 4))]
            + [(max_context_length, max_context_length)]
        )
        # One sample leaves the other ranks with only padding.
        samples = _make_samples(
            [rng.randint(min_len, max_len) for _ in range(rng.choice([1, 20, 60]))]
        )
        for index, sample in enumerate(samples):
            # Distinct values, so that a token that swaps a field with another one is caught.
            values = 100 * index + np.arange(len(sample.token_ids))
            sample.token_ids = values
            sample.logprobs = -values.astype(np.float32)
            sample.advantage = values.astype(np.float32) / 2

        off, on = _pack_with_and_without_balancing(
            samples,
            num_tokens=num_tokens,
            max_context_length=max_context_length,
            dp_degree=rng.randint(1, 5),
            num_pp_microbatches=num_pp_microbatches,
            per_sample_pad_multiple=rng.choice([1, pad_multiple]),
            max_num_documents=max_num_documents,
            microbatch_pad_multiple=(
                rng.choice([None, pad_multiple]) if num_pp_microbatches == 1 else None
            ),
        )

        assert _trained_samples(on) == _trained_samples(off)
        assert torch.equal(on.global_loss_token_counts, off.global_loss_token_counts)
        for group_on, group_off in zip(
            on.microbatch_groups, off.microbatch_groups, strict=True
        ):
            for row_on, row_off in zip(group_on, group_off, strict=True):
                assert len({len(microbatch.input) for microbatch in row_on}) == 1
                assert len(row_on[0].input) <= len(row_off[0].input)
                for microbatch in row_on:
                    is_start = (microbatch.positions == 0) & ~microbatch.padding_mask
                    assert max_num_documents is None or (
                        int(is_start.sum()) <= max_num_documents
                    )
        cost_on, cost_off = (sum(_slowest_rank_costs(batch)) for batch in (on, off))
        assert cost_on <= cost_off
        num_lowered += cost_on < cost_off
    # The other batches leave nothing to swap, for example a single sample.
    assert num_lowered > 20


def _skewed_samples(num_samples: int, sigma: float) -> list[TrainingSample]:
    lens = np.random.default_rng(3).lognormal(np.log(160), sigma, num_samples)
    return _make_samples(np.clip(lens, 10, 768).astype(int).tolist())


@pytest.mark.parametrize(
    ("num_samples", "sigma", "num_tokens", "dp_degree"),
    [
        pytest.param(64, 1.0, 2048, 8, id="few_samples"),
        pytest.param(512, 0.3, 768, 16, id="many_ranks"),
        pytest.param(1024, 0.8, 8192, 4, id="long_microbatches"),
    ],
)
def test_balancing_attention_of_skewed_batches_lowers_the_cost(
    num_samples, sigma, num_tokens, dp_degree
) -> None:
    off, on = _pack_with_and_without_balancing(
        _skewed_samples(num_samples, sigma),
        num_tokens=num_tokens,
        max_context_length=768,
        dp_degree=dp_degree,
    )

    assert sum(_slowest_rank_costs(on)) < sum(_slowest_rank_costs(off))


def test_repacking_does_not_leave_a_rank_with_only_padding() -> None:
    batches = [
        _pack_with_and_without_balancing(
            _skewed_samples(512, 0.3),
            num_tokens=768,
            max_context_length=768,
            dp_degree=16,
            microbatch_pad_multiple=microbatch_pad_multiple,
        )[0]
        for microbatch_pad_multiple in (None, 96)
    ]

    # `fill_bins` alone leaves one of the 16 ranks without samples here.
    for [row] in batches[1].microbatch_groups:
        assert not any(microbatch.padding_mask.all() for microbatch in row)
    full_cost, repacked_cost = (sum(_slowest_rank_costs(batch)) for batch in batches)
    assert repacked_cost < full_cost


@pytest.mark.parametrize("pad_multiple", [1, 4, 8])
def test_per_sample_padding_preserves_shifted_fields(pad_multiple) -> None:
    """Padding after the label shift must mask every padded RL target and field."""
    samples = _make_samples([5, 3])
    samples[0].token_ids = np.arange(10, 16)
    samples[1].token_ids = np.arange(20, 24)
    samples[0].logprobs = np.array([0, -1, -2, -np.inf, -4, -5], dtype=np.float64)
    samples[0].advantage = np.arange(6, dtype=np.float32)
    samples[0].loss_mask[1] = False
    training_batch_builder = TrainingBatchBuilder.Config(
        per_sample_pad_multiple=pad_multiple, rdma_min_tensor_bytes=None
    ).build(
        num_tokens_per_microbatch_per_dp_rank=24,
        max_context_length=24,
        num_prompts_per_train_step=1,
        dp_degree=1,
        pad_id=99,
        temperature=1.0,
        num_topk_logprobs=0,
        replays_kept_sets=False,
    )
    microbatch = training_batch_builder._pack_training_samples(samples)
    valid = ~microbatch.padding_mask
    assert microbatch.input[valid].tolist() == [10, 11, 12, 13, 14, 20, 21, 22]
    assert microbatch.labels[valid].tolist() == [11, 12, 13, 14, 15, 21, 22, 23]
    expected_logprobs = [-1, -2, -torch.inf, -4, -5, 0, 0, 0]
    assert microbatch.generator_logprobs[valid].tolist() == expected_logprobs
    assert microbatch.advantages[valid].tolist() == [1, 2, 3, 4, 5, 0, 0, 0]
    assert microbatch.loss_mask[valid].tolist() == [False] + [True] * 7
    assert (microbatch.input[~valid] == 99).all()
    assert (microbatch.labels[~valid] == 99).all()
    assert not microbatch.loss_mask[~valid].any()
    assert not microbatch.generator_logprobs[~valid].any()
    assert not microbatch.advantages[~valid].any()
    assert microbatch.loss_token_counts.tolist() == 6
    assert microbatch.routing_token_counts.tolist() == [8]
    lengths = {1: [5, 3], 4: [8, 4], 8: [8, 8]}[pad_multiple]
    assert [training_batch_builder.num_tokens_to_pack(sample) for sample in samples] == lengths
    assert microbatch.positions.tolist() == [
        position
        for length in (*lengths, 24 - sum(lengths))
        for position in range(length)
    ]
    # Equal total lengths can still shift advantages across sample boundaries.
    samples[0].advantage = samples[0].advantage[:-1]
    samples[1].advantage = np.pad(samples[1].advantage, (0, 1))
    with pytest.raises(ValueError, match="Segment fields must share one length"):
        training_batch_builder._pack_training_samples(samples)


def test_microbatch_carries_the_sampling_temperature_into_the_loss() -> None:
    training_batch_builder = TrainingBatchBuilder.Config(rdma_min_tensor_bytes=None).build(
        num_tokens_per_microbatch_per_dp_rank=8,
        max_context_length=8,
        num_prompts_per_train_step=1,
        dp_degree=1,
        pad_id=0,
        temperature=0.5,
        num_topk_logprobs=0,
        replays_kept_sets=False,
    )
    microbatch = training_batch_builder._pack_training_samples(_make_samples([3]))

    temperature = microbatch.as_input_dict()["loss_kwargs"]["temperature"]
    assert temperature.dtype == torch.float32
    assert temperature.tolist() == [0.5] * 8


def test_microbatch_moves_loss_kwargs_with_the_model_inputs() -> None:
    training_batch_builder = TrainingBatchBuilder.Config(rdma_min_tensor_bytes=None).build(
        num_tokens_per_microbatch_per_dp_rank=8,
        max_context_length=8,
        num_prompts_per_train_step=1,
        dp_degree=1,
        pad_id=0,
        temperature=1.0,
        num_topk_logprobs=0,
        replays_kept_sets=False,
    )
    microbatch = training_batch_builder._pack_training_samples(_make_samples([3]))

    input_dict = microbatch.to_input_dict("meta")

    assert input_dict["input"].device.type == "meta"
    assert set(input_dict["loss_kwargs"]) == {
        "generator_logprobs",
        "temperature",
        "loss_mask",
        "advantages",
    }
    for value in input_dict["loss_kwargs"].values():
        assert value.device.type == "meta"


_VISION_PROCESSOR = dataclasses.replace(
    VisionProcessor.Config(**QWEN3_5_VISION_PROCESSOR_KWARGS),
    resize=PixelBudgetResize.Config(min_pixels=32 * 32, max_pixels=64 * 64),
)


@pytest.fixture
def image_paths(tmp_path) -> list[str]:
    rng = np.random.default_rng(0)
    paths = []
    for name, (width, height) in (("a.png", (64, 32)), ("b.png", (32, 64))):
        path = tmp_path / name
        Image.fromarray(
            rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
        ).save(path)
        paths.append(str(path))
    return paths


def _prompt_image(path: str, offset: int) -> tuple[PromptImage, PlaceholderRange]:
    """The image and placeholders the image-reference renderer gives the file at ``path``."""
    processor = _VISION_PROCESSOR.build()
    data = Path(path).read_bytes()
    width, height = Image.open(path).size
    grid_thw = processor.grid_thw(height, width)
    image = PromptImage(
        hash_value=hash_image_file(data),
        source_path=path,
        grid_thw=grid_thw,
        data=data,
    )
    length = processor.num_placeholder_tokens(grid_thw)
    return image, PlaceholderRange(offset=offset, length=length)


def _token_grid(image: PromptImage) -> tuple[int, int, int]:
    """``image``'s grid after the 2x2 spatial merge, as `get_mrope_positions` takes it."""
    t, h, w = image.grid_thw
    return t, h // 2, w // 2


def _image_sample(
    index: int, images: list[tuple[PromptImage, PlaceholderRange]], length: int
) -> TrainingSample:
    [sample] = _make_samples([length])
    return dataclasses.replace(
        sample,
        rollout_id=RolloutTurnID(group_id=0, rollout_id=index, turn_id=0),
        images=tuple(image for image, _ in images),
        image_placeholders=tuple(placeholder for _, placeholder in images),
    )


def test_microbatch_encodes_each_distinct_image_once(image_paths) -> None:
    training_batch_builder = TrainingBatchBuilder.Config(rdma_min_tensor_bytes=None).build(
        build_mrope_positions=True,
        num_tokens_per_microbatch_per_dp_rank=64,
        max_context_length=32,
        num_prompts_per_train_step=1,
        dp_degree=1,
        pad_id=0,
        temperature=1.0,
        num_topk_logprobs=0,
        replays_kept_sets=False,
        vision_processor=_VISION_PROCESSOR,
    )
    image_a, placeholder_a = _prompt_image(image_paths[0], offset=1)
    image_b, placeholder_b = _prompt_image(
        image_paths[1], offset=2 + placeholder_a.length
    )
    # Two samples of one group show image a; the second also shows image b; a third is text.
    samples = [
        _image_sample(0, [(image_a, placeholder_a)], 12),
        _image_sample(1, [(image_a, placeholder_a), (image_b, placeholder_b)], 16),
        _image_sample(2, [], 5),
    ]

    microbatch = training_batch_builder._pack_training_samples(samples)
    kwargs = microbatch.model_kwargs

    # The training batch builder ships the image files once each; moving the inputs to the trainer's
    # device turns them into the model's pixel_values.
    processor = _VISION_PROCESSOR.build()
    pixel_values = torch.cat(
        [
            processor.patchify(processor.resize_and_normalize(image.data)[0])[0]
            for image in (image_a, image_b)
        ]
    )
    grid_thw = torch.tensor([image_a.grid_thw, image_b.grid_thw])
    assert bytes(kwargs["image_files"].numpy()) == image_a.data + image_b.data
    assert kwargs["image_file_sizes"].tolist() == [
        len(image_a.data),
        len(image_b.data),
    ]
    input_dict = microbatch.preprocess_images().as_input_dict()
    assert "image_files" not in input_dict and "image_file_sizes" not in input_dict
    assert torch.equal(input_dict["pixel_values"], pixel_values)
    assert torch.equal(kwargs["grid_thw"], grid_thw)
    rows = kwargs["image_vision_bank_indices_T"].tolist()
    a_rows = list(range(placeholder_a.length))
    b_rows = list(
        range(placeholder_a.length, placeholder_a.length + placeholder_b.length)
    )
    expected = [-1] * 64
    expected[1 : 1 + placeholder_a.length] = a_rows
    expected[13 : 13 + placeholder_a.length] = a_rows
    start_b = 12 + placeholder_b.offset
    expected[start_b : start_b + placeholder_b.length] = b_rows
    assert rows == expected
    expected_mrope = torch.cat(
        [
            get_mrope_positions(12, [(1, _token_grid(image_a))]),
            get_mrope_positions(
                16,
                [
                    (1, _token_grid(image_a)),
                    (placeholder_b.offset, _token_grid(image_b)),
                ],
            ),
            torch.arange(5).unsqueeze(1).expand(5, 3),
            (torch.arange(64 - 33) % 32).unsqueeze(1).expand(64 - 33, 3),
        ]
    )
    assert torch.equal(kwargs["mrope_positions"], expected_mrope)


def _image_training_batch_builder(
    num_tokens: int = 16, *, build_mrope_positions: bool = True
) -> TrainingBatchBuilder:
    return TrainingBatchBuilder.Config(rdma_min_tensor_bytes=None).build(
        build_mrope_positions=build_mrope_positions,
        num_tokens_per_microbatch_per_dp_rank=num_tokens,
        max_context_length=num_tokens,
        num_prompts_per_train_step=1,
        dp_degree=1,
        pad_id=0,
        temperature=1.0,
        num_topk_logprobs=0,
        replays_kept_sets=False,
        vision_processor=_VISION_PROCESSOR,
    )


def test_text_microbatch_with_a_vision_processor_has_no_image_inputs() -> None:
    training_batch_builder = _image_training_batch_builder()

    microbatch = training_batch_builder._pack_training_samples(_make_samples([5]))

    # The model uses the 1D positions and runs its dummy vision forward, as on every
    # rank without images.
    assert microbatch.model_kwargs == {}


def test_image_microbatch_without_mrope_positions(image_paths) -> None:
    """Without build_mrope_positions (a model whose image tokens take 1D positions, e.g.
    Muse Spark), an image microbatch carries no mrope_positions: the model uses positions."""
    image, placeholder = _prompt_image(image_paths[0], offset=1)
    training_batch_builder = _image_training_batch_builder(num_tokens=64, build_mrope_positions=False)

    microbatch = training_batch_builder._pack_training_samples(
        [_image_sample(0, [(image, placeholder)], 12)]
    )

    assert "mrope_positions" not in microbatch.model_kwargs
    assert "image_vision_bank_indices_T" in microbatch.model_kwargs


def test_image_grid_must_match_the_resized_image(image_paths) -> None:
    image, placeholder = _prompt_image(image_paths[0], offset=1)
    t, h, w = image.grid_thw
    # The renderer had another vision processor: another grid (and its placeholder
    # count) for the same image.
    image = dataclasses.replace(image, grid_thw=(t, h + 2, w))
    placeholder = PlaceholderRange(offset=1, length=t * (h + 2) * w // 4)
    training_batch_builder = _image_training_batch_builder(num_tokens=64)
    microbatch = training_batch_builder._pack_training_samples(
        [_image_sample(0, [(image, placeholder)], 12)]
    )

    # The trainer resizes the file and finds the training batch builder's vision processor's grid.
    with pytest.raises(ValueError, match="same vision processor"):
        microbatch.preprocess_images()


def test_placeholder_count_must_match_the_grid(image_paths) -> None:
    image, placeholder = _prompt_image(image_paths[0], offset=1)
    # Embedding rows follow the placeholder count, the vision encoder's embeddings the grid.
    placeholder = PlaceholderRange(offset=1, length=placeholder.length - 1)
    training_batch_builder = _image_training_batch_builder(num_tokens=64)

    with pytest.raises(ValueError, match="placeholders"):
        training_batch_builder._pack_training_samples([_image_sample(0, [(image, placeholder)], 12)])


@pytest.mark.parametrize("microbatch_pad_multiple", [None, 4])
def test_packing_keeps_samples_of_an_image_together(
    image_paths, microbatch_pad_multiple
) -> None:
    # Two groups of three samples, one image per group: each group fits one microbatch. Splitting
    # the groups would pad the microbatch to 56 tokens instead of 60.
    training_batch_builder = TrainingBatchBuilder.Config(
        microbatch_pad_multiple=microbatch_pad_multiple, rdma_min_tensor_bytes=None
    ).build(
        num_tokens_per_microbatch_per_dp_rank=64,
        max_context_length=64,
        num_prompts_per_train_step=1,
        dp_degree=2,
        pad_id=0,
        temperature=1.0,
        num_topk_logprobs=0,
        replays_kept_sets=False,
        vision_processor=_VISION_PROCESSOR,
    )
    images = [_prompt_image(path, offset=1) for path in image_paths]
    samples = []
    for group, image in enumerate(images):
        samples += [
            _image_sample(3 * group + index, [image], 18 + index * 2 - 4 * group)
            for index in range(3)
        ]

    [row] = training_batch_builder._assign_training_samples_to_microbatches(samples)

    hashes_per_microbatch = sorted(
        sorted({image.hash_value for sample in bin_ for image in sample.images})
        for bin_ in row
    )
    assert hashes_per_microbatch == sorted([[image.hash_value] for image, _ in images])


def test_balancing_attention_does_not_move_samples_with_images(image_paths) -> None:
    training_batch_builder = TrainingBatchBuilder.Config(
        balance_attention_across_dp_ranks=True, rdma_min_tensor_bytes=None
    ).build(
        num_tokens_per_microbatch_per_dp_rank=16,
        max_context_length=16,
        num_prompts_per_train_step=1,
        dp_degree=2,
        pad_id=0,
        temperature=1.0,
        num_topk_logprobs=0,
        replays_kept_sets=False,
        vision_processor=_VISION_PROCESSOR,
    )
    samples = _make_samples([11, 10, 9, 8, 7, 6, 5, 4, 2])
    samples[2] = _image_sample(2, [_prompt_image(image_paths[0], offset=1)], 9)
    samples[3] = _image_sample(3, [_prompt_image(image_paths[1], offset=1)], 8)

    grid = training_batch_builder._assign_training_samples_to_microbatches(samples)

    # The text samples 5 and 4 swap. Without images, 9 and 8 would swap too.
    assert [
        [sorted(len(sample.token_ids) - 1 for sample in bin_) for bin_ in row]
        for row in grid
    ] == [[[4, 11], [6, 10]], [[2, 5, 8], [7, 9]]]


def test_token_budget_need_not_be_a_multiple_of_the_context() -> None:
    """A 2.5-context budget packs whole samples; padding positions wrap at the context."""
    training_batch_builder = TrainingBatchBuilder.Config(rdma_min_tensor_bytes=None).build(
        num_tokens_per_microbatch_per_dp_rank=25,
        max_context_length=10,
        num_prompts_per_train_step=1,
        dp_degree=1,
        pad_id=0,
        temperature=1.0,
        num_topk_logprobs=0,
        replays_kept_sets=False,
    )
    samples = _make_samples([10, 10, 4])

    assignments = training_batch_builder._assign_training_samples_to_microbatches(samples)
    microbatch = training_batch_builder._pack_training_samples(samples)
    metadata = create_varlen_metadata_for_document(
        microbatch.positions,
        padding_mask=microbatch.padding_mask,
        max_num_documents=3,
        max_context_length=10,
    )

    assert [len(rank_samples) for row in assignments for rank_samples in row] == [3]
    assert microbatch.input.shape == (25,)
    assert microbatch.positions.tolist()[20:] == [0, 1, 2, 3, 0]
    assert microbatch.padding_mask.tolist()[24] is True
    assert metadata.cu_seq_q.tolist() == [0, 10, 20, 24, 25, 25, 25]


def test_token_budget_must_fit_a_full_context_sample() -> None:
    with pytest.raises(ValueError, match="must be at least max_context_length"):
        TrainingBatchBuilder.Config(rdma_min_tensor_bytes=None).build(
            num_tokens_per_microbatch_per_dp_rank=9,
            max_context_length=10,
            num_prompts_per_train_step=1,
            dp_degree=1,
            pad_id=0,
            temperature=1.0,
            num_topk_logprobs=0,
            replays_kept_sets=False,
        )


def test_microbatch_ships_topk_rows_for_loss_tokens_only() -> None:
    training_batch_builder = TrainingBatchBuilder.Config(rdma_min_tensor_bytes=None).build(
        num_tokens_per_microbatch_per_dp_rank=8,
        max_context_length=8,
        num_prompts_per_train_step=1,
        dp_degree=1,
        pad_id=0,
        temperature=1.0,
        num_topk_logprobs=2,
        replays_kept_sets=False,
    )
    first, second = _make_samples([3, 3])
    # Prompt, completion, env reply, completion: two loss tokens, so two top-k rows.
    first.loss_mask = np.array([False, True, False, True])
    first.topk_token_ids = np.array([[5, 6], [9, 4]], dtype=np.int32)
    first.topk_logprobs = np.array([[-0.1, -2.0], [-0.3, -4.0]], dtype=np.float32)
    second.loss_mask = np.array([False, False, True, True])
    second.topk_token_ids = np.array([[1, 2], [3, 7]], dtype=np.int32)
    second.topk_logprobs = np.array([[-0.5, -1.0], [-0.6, -1.1]], dtype=np.float32)

    microbatch = training_batch_builder._pack_training_samples([first, second])
    loss_kwargs = microbatch.to_input_dict("cpu")["loss_kwargs"]

    assert microbatch.generator_topk_token_ids.shape == (4, 2)
    # Shifted like generator_logprobs: row t holds the top-k that sampled labels[t].
    assert loss_kwargs["generator_topk_token_ids"].tolist() == (
        [[5, 6], [0, 0], [9, 4]] + [[0, 0], [1, 2], [3, 7]] + [[0, 0]] * 2
    )
    assert torch.equal(
        loss_kwargs["generator_topk_logprobs"],
        torch.tensor(
            [[-0.1, -2.0], [0.0, 0.0], [-0.3, -4.0]]
            + [[0.0, 0.0], [-0.5, -1.0], [-0.6, -1.1]]
            + [[0.0, 0.0]] * 2
        ),
    )
    # An empty bin ships no rows but still gives the loss [T, k], so every rank calls it alike.
    empty_microbatch = training_batch_builder._pack_training_samples([])
    assert empty_microbatch.generator_topk_token_ids.shape == (0, 2)
    empty_loss_kwargs = empty_microbatch.to_input_dict("cpu")["loss_kwargs"]
    assert empty_loss_kwargs["generator_topk_token_ids"].tolist() == [[0, 0]] * 8
    # A wrong row count shifts later rows, so packing checks each sample: 3 + 1 rows for
    # 2 + 2 loss tokens has the right total but is refused.
    first.topk_token_ids = np.array([[5, 6], [9, 4], [8, 8]], dtype=np.int32)
    first.topk_logprobs = np.zeros((3, 2), dtype=np.float32)
    second.topk_token_ids = second.topk_token_ids[:1]
    second.topk_logprobs = second.topk_logprobs[:1]
    with pytest.raises(ValueError, match="3 top-k rows for 2 loss tokens"):
        training_batch_builder._pack_training_samples([first, second])

    # With top-k/top-p sampling the rows are kept sets padded with -inf, which the loss
    # receives under its replay arguments. Labels: 1 and 3.
    training_batch_builder._replays_kept_sets = True
    first, second = _make_samples([3, 3])
    for sample in (first, second):
        sample.loss_mask = np.array([False, True, False, True])
        sample.topk_token_ids = np.array([[1, 0], [3, 4]], dtype=np.int32)
        sample.topk_logprobs = np.log(np.array([[1.0, 0.0], [0.75, 0.25]], np.float32))
    loss_kwargs = training_batch_builder._pack_training_samples([first, second]).to_input_dict("cpu")[
        "loss_kwargs"
    ]
    assert "generator_topk_logprobs" not in loss_kwargs
    assert loss_kwargs["generator_kept_logprobs"][0].tolist() == [0.0, -np.inf]
    assert loss_kwargs["generator_kept_token_ids"][2].tolist() == [3, 4]
    # A row that lost part of its kept set, or its label, would bias the replayed ratios.
    second.topk_logprobs = np.log(np.array([[1.0, 0.0], [0.75, 0.0]], np.float32))
    with pytest.raises(ValueError, match="not its token's whole kept set"):
        training_batch_builder._pack_training_samples([first, second])
    second.topk_logprobs = first.topk_logprobs
    second.topk_token_ids = np.array([[1, 0], [5, 4]], dtype=np.int32)
    with pytest.raises(ValueError, match="not its token's whole kept set"):
        training_batch_builder._pack_training_samples([first, second])
    # The loss drops a token with a non-finite generator logprob, so its row is not checked.
    second.logprobs[3] = np.nan
    training_batch_builder._pack_training_samples([first, second])
