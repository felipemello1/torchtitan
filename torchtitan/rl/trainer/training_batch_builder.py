# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Collects trainable `TrainingSample`s until a group-count training batch is ready, then packs it.
`TrainingBatchBuilder` packs a `TrainingBatch` of `[num_microbatches][dp_degree]`
`TrainingMicrobatch`es;
"""

import asyncio
import heapq
import itertools
import logging
import math
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import torch

from torchtitan.components.data.balancing import packed_attention_cost
from torchtitan.components.data.multimodal.mrope import get_mrope_positions

from torchtitan.components.data.multimodal.vision_processor import VisionProcessor
from torchtitan.components.data.padding import (
    append_padded_segment,
    pack_microbatch_fields,
)
from torchtitan.components.data.types import TokenizedTrainingMicrobatch

from torchtitan.config import Configurable
from torchtitan.models.common.mtp import get_mtp_token_counts
from torchtitan.observability import structured_logger as sl
from torchtitan.rl.observability import metrics as m
from torchtitan.rl.rollout.types import PromptImage, RolloutGroup
from torchtitan.rl.trainer.training_sample_builder import (
    TrainingSample,
    TrainingSampleBuilder,
    TrainingSampleGroup,
)
from torchtitan.rl.transport.rdma_microbatch import RDMAMicrobatch
from torchtitan.tools.utils import round_up

logger = logging.getLogger(__name__)


@dataclass(kw_only=True, slots=True)
class TrainingMicrobatch(TokenizedTrainingMicrobatch):
    """Packed training microbatch for the RL trainer.

    Each training_sample's raw tokens (length N) are split into
    ``token_ids = raw[:-1]`` and ``labels = raw[1:]`` (both length
    N-1), matching the pre-training dataloader convention.

    With images, ``model_kwargs`` holds each distinct image of the microbatch once
    (`TrainingBatchBuilder._pack_image_inputs`, whose example draws the dedup):

        from the builder         image_files, image_file_sizes   the files, concatenated
                                 grid_thw                        one row per distinct image
                                 image_vision_bank_indices_T     each token's row in the image
                                                                 embeddings, -1 for text
                                 mrope_positions                 with build_mrope_positions
        after preprocess_images  pixel_values replaces image_files and image_file_sizes
    """

    generator_logprobs: torch.Tensor  # [T]
    temperature: torch.Tensor  # [T]
    loss_mask: torch.Tensor  # [T]
    advantages: torch.Tensor  # [T]
    generator_topk_token_ids: torch.Tensor | None = None  # [num_loss_tokens, k]
    """One row per True in loss_mask; `to_input_dict` expands them to [T, k] for the loss."""
    generator_topk_logprobs: torch.Tensor | None = None  # [num_loss_tokens, k]
    replays_kept_sets: bool = False
    """Whether the top-k rows are kept sets (top-k/top-p sampling), padded with -inf, which the
    loss replays: it receives them as ``generator_kept_token_ids`` and
    ``generator_kept_logprobs``."""
    vision_processor: VisionProcessor.Config | None = None
    """How `preprocess_images` turns ``model_kwargs["image_files"]`` into
    ``pixel_values``. None without images."""

    def preprocess_images(self) -> "TrainingMicrobatch":
        """This microbatch with its image files turned into pixel values, as the generator's
        `_preprocess_images` does for a request; unchanged without images.

        The training batch builder ships each distinct image file once, concatenated into one uint8
        tensor (``image_files``, split by ``image_file_sizes``): a Geometry3K file is ~15 KB, its
        float32 pixel values ~2.4 MB. The trainer calls this on each microbatch it receives (on the
        read-ahead thread with RDMA), and each file becomes pixel values on the CPU, as in the SFT
        dataloader (`VisionProcessor.resize_and_normalize`, then `patchify_all`).
        """
        if "image_files" not in self.model_kwargs:
            return self
        assert self.vision_processor is not None
        processor = self.vision_processor.build()
        model_kwargs = dict(self.model_kwargs)
        image_files = model_kwargs.pop("image_files")
        file_sizes = model_kwargs.pop("image_file_sizes")
        pixel_values, grid_thw = processor.patchify_all(
            [
                processor.resize_and_normalize(file.numpy().tobytes())[0]
                for file in image_files.split(file_sizes.tolist())
            ]
        )
        # Placeholders and M-RoPE positions follow the prompts' grids (from the file
        # headers), the pixel values the decoded images.
        prompt_grid_thw = model_kwargs["grid_thw"]
        if not torch.equal(grid_thw, prompt_grid_thw):
            index = int((grid_thw != prompt_grid_thw).any(-1).nonzero()[0])
            raise ValueError(
                f"Image file {index} resizes to grid {grid_thw[index].tolist()}, but its "
                f"prompt has {prompt_grid_thw[index].tolist()}; the renderer and the "
                "trainer must use the same vision processor."
            )
        model_kwargs["pixel_values"] = pixel_values
        return replace(self, model_kwargs=model_kwargs)

    def as_input_dict(self) -> dict[str, Any]:
        """Return the model inputs plus the per-token RL loss arguments.

        ``preprocess_inputs`` shards ``loss_kwargs`` like the labels and
        returns them separately for the loss. Top-k rows stay one per loss
        token until ``to_input_dict``.
        """
        loss_kwargs = {
            "generator_logprobs": self.generator_logprobs,
            "temperature": self.temperature,
            "loss_mask": self.loss_mask,
            "advantages": self.advantages,
        }
        if self.generator_topk_token_ids is not None:
            token_ids_key, logprobs_key = self._row_keys()
            loss_kwargs[token_ids_key] = self.generator_topk_token_ids
            loss_kwargs[logprobs_key] = self.generator_topk_logprobs
        # Explicit base call: zero-argument super() fails in slots=True dataclasses.
        return {
            **TokenizedTrainingMicrobatch.as_input_dict(self),
            "loss_kwargs": loss_kwargs,
        }

    def to_input_dict(
        self, device: torch.device | str, *, non_blocking: bool = False
    ) -> dict[str, Any]:
        """Move the inputs to ``device``, then expand the top-k to one row per token.

        Expanding after the move copies only the loss-token rows to ``device``.

        Example:

            loss_mask                = [False, True, True, False]
            generator_topk_token_ids = [[5, 6], [7, 8]]
            # -> generator_topk_token_ids = [[0, 0], [5, 6], [7, 8], [0, 0]]
        """
        if self.generator_topk_token_ids is not None:
            # masked_scatter_ ignores surplus rows; check while the mask is on the host (no sync).
            assert self.generator_topk_token_ids.shape[0] == int(self.loss_mask.sum())
        input_dict = TokenizedTrainingMicrobatch.to_input_dict(
            self, device, non_blocking=non_blocking
        )
        if self.generator_topk_token_ids is not None:
            loss_kwargs = input_dict["loss_kwargs"]
            loss_mask = loss_kwargs["loss_mask"].unsqueeze(-1)
            for key in self._row_keys():
                loss_rows = loss_kwargs[key]
                rows = loss_rows.new_zeros(loss_mask.shape[0], loss_rows.shape[1])
                # masked_scatter_, unlike indexing with the mask, needs no host sync on CUDA.
                loss_kwargs[key] = rows.masked_scatter_(loss_mask, loss_rows)
        return input_dict

    def _row_keys(self) -> tuple[str, str]:
        """The loss's keyword arguments for the top-k rows."""
        if self.replays_kept_sets:
            return "generator_kept_token_ids", "generator_kept_logprobs"
        return "generator_topk_token_ids", "generator_topk_logprobs"


@dataclass(frozen=True, slots=True)
class TrainingBatch:
    """Packed microbatches for one optimizer step.

    Example:
        # 5 training samples, effective length 5 each; 2 rows/rank, dp_degree=1
        # next-fit rows -> [[s5, s5], [s5, s5], [s5]] = 3 rows; rows_per_microbatch = 2 * 1 = 2
        # -> 2 microbatches (3 rows padded to 4 with one pad-only row), one per
        #    group without pipeline parallelism:
        #    microbatch_groups = [[[TrainingMicrobatch(input=[20])]],
        #                         [[TrainingMicrobatch(input=[20])]]]
        # The second microbatch contains one real row and one pad row.
        # global_loss_token_counts = per-objective loss-token counts
        # global_routing_token_counts = per-depth non-padding token counts
    """

    # [num_groups][num_microbatches_per_group][dp_degree]; under PP, each group runs as one
    # pipeline step. RDMAMicrobatches unless `rdma_min_tensor_bytes` is None.
    microbatch_groups: (
        list[list[list[TrainingMicrobatch]]] | list[list[list[RDMAMicrobatch]]]
    )
    global_loss_token_counts: torch.Tensor
    global_routing_token_counts: torch.Tensor
    metrics: list[m.Metric]
    group_ids: list[int]
    """Every consumed rollout group, including metric-only groups."""
    # one per packed training_sample; trainer computes policy_age at consume time
    min_policy_versions: list[int]


_MAX_CONSECUTIVE_UNTRAINABLE_BATCHES = 10

# Limits `swap_samples_between_bins` to about 0.3 s. Most steps have no useful swap left before.
_MAX_SWAPS_TRIED = 10_000_000

# Per-field pad values + dtypes for a packed row.
_PAD_VALUES: dict[str, int | float | bool] = {
    "input_ids": 0,  # overwritten with pad_id in __init__-bound builds
    "labels": 0,
    "generator_logprobs": 0.0,
    "loss_mask": False,
    "advantages": 0.0,
}
_DTYPES: dict[str, torch.dtype] = {
    "input_ids": torch.int64,
    "labels": torch.int64,
    "generator_logprobs": torch.float32,
    "loss_mask": torch.bool,
    "advantages": torch.float32,
}


def fill_bins(
    sample_lens: list[int],
    bin_capacities: list[int],
    *,
    max_samples_per_bin: int | None = None,
) -> list[list[int]] | None:
    """Split samples over bins and leave every bin nearly full; None if some sample is left over.

    Each bin may leave a gap up to an equal share of the spare tokens (capacity minus samples), or
    its smallest reachable gap if that is larger. It takes the longest samples that keep such a gap
    reachable, because short samples are the easiest to place later.

    Args:
        sample_lens: Tokens of each sample, longest first.
        bin_capacities: Tokens each bin can hold.
        max_samples_per_bin: None for no limit.

    Returns:
        Each bin's indices into ``sample_lens``.

    Example:
        # 20 tokens for 2 bins of 10: nothing to spare, so no bin may leave a gap.
        fill_bins([4, 4, 3, 3, 3, 3], [10, 10])
        # -> [[0, 2, 3], [1, 4, 5]], both 4 + 3 + 3
        # First-fit decreasing needs a third bin: 4 + 4, 3 + 3 + 3, 3.
    """
    remaining = list(range(len(sample_lens)))
    num_spare_tokens = sum(bin_capacities) - sum(sample_lens)
    bins: list[list[int]] = []
    for bin_index, capacity in enumerate(bin_capacities):
        num_bins_left = len(bin_capacities) - bin_index
        has_too_many_samples = (
            max_samples_per_bin is not None
            and len(remaining) > num_bins_left * max_samples_per_bin
        )
        if num_spare_tokens < 0 or has_too_many_samples:
            return None
        gap_share = num_spare_tokens // num_bins_left

        # Trying every sample for every bin is slow. Offer evenly spaced ones, long and short: about
        # 32, or twice what an average bin holds if that is more.
        stride = max(1, min(math.ceil(len(remaining) / 32), num_bins_left // 2))
        candidates = remaining[::stride]

        # Bit n of reachable_sums[i] is set if some of candidates[i:] add up to n tokens.
        # Lengths [4, 3] give 0b10011001 (sums 0, 3, 4, 7), 0b1001 (0, 3) and 0b1 (0).
        reachable_sums = [1]
        for index in reversed(candidates):
            sums = reachable_sums[-1]
            sums |= sums << sample_lens[index]
            reachable_sums.append(sums & ((1 << (capacity + 1)) - 1))
        reachable_sums.reverse()

        smallest_gap = capacity - (reachable_sums[0].bit_length() - 1)
        max_gap = max(gap_share, smallest_gap)

        # Longest first, take each sample that the shorter ones can complete to a small enough gap.
        bin_: list[int] = []
        room = capacity
        for index, shorter_sums in zip(candidates, reachable_sums[1:], strict=True):
            if len(bin_) == max_samples_per_bin:
                break
            room_after = room - sample_lens[index]
            if room_after < 0:
                continue
            fitting_sums = shorter_sums & ((1 << (room_after + 1)) - 1)
            if room_after - (fitting_sums.bit_length() - 1) <= max_gap:
                bin_.append(index)
                room = room_after

        for index in bin_:
            remaining.remove(index)
        num_spare_tokens -= room
        bins.append(bin_)

    return None if remaining else bins


def swap_samples_between_bins(
    sample_lens: list[int],
    bins: list[list[int]],
    bin_capacities: list[int],
    *,
    dp_degree: int,
    num_pp_microbatches: int,
    max_context_length: int,
    can_move: list[bool],
    max_samples_per_bin: int | None = None,
) -> list[list[int]]:
    """Swap samples between bins while that lowers the attention cost of the slowest DP ranks.

    DP ranks wait for each other after every group of M microbatches (M = 1 without pipeline
    parallelism), so a group takes as long as the rank with the highest cost over its M bins. The
    sum of these highest costs never rises.

    Args:
        sample_lens: Tokens of each sample.
        bins: Each bin's indices into ``sample_lens``, for a flattened ``[G][M][D]`` grid of bins.
        bin_capacities: Tokens each bin is padded to.
        dp_degree: D, at least 2.
        num_pp_microbatches: M.
        max_context_length: The longest attention segment of padding.
        can_move: False for each sample that must stay in its bin.
        max_samples_per_bin: None for no limit.

    Returns:
        Each bin's new indices into ``sample_lens``.

    Example:
        # 2 DP ranks, 2 microbatches of 16 tokens. Rank costs: 146 and 136, then 88 and 130.
        swap_samples_between_bins(
            [11, 10, 9, 8, 7, 6, 5, 4, 2],
            [[0, 6], [1, 5], [3, 7, 8], [2, 4]],
            [16] * 4,
            dp_degree=2,
            num_pp_microbatches=1,
            max_context_length=16,
            can_move=[True] * 9,
        )
        # Microbatch 0, slowest rank [11, 5]: swap 5 with the 4 of microbatch 1.    146 -> 138
        # Microbatch 1, slowest rank [9, 7]:  swap 9 with the 8 of the other rank.  130 -> 114
        # -> [[0, 7], [1, 5], [2, 6, 8], [3, 4]]
    """

    # The padding's part of `packed_attention_cost`, for many swaps at once.
    def padding_cost(num_tokens: np.ndarray) -> np.ndarray:
        num_full, rest = np.divmod(num_tokens, max_context_length)
        return num_full * max_context_length**2 + rest**2

    # For each cost, the highest of the others in its row: [5, 9, 7] -> [9, 7, 9].
    def highest_of_others(costs: np.ndarray) -> np.ndarray:
        ordered = np.sort(costs, axis=-1)
        second_highest, highest = ordered[..., -2:-1], ordered[..., -1:]
        return np.where(costs == highest, second_highest, highest)

    # Step 1: each bin's free tokens and samples, and each rank's cost in each group, [G, D].
    bin_indices = np.arange(len(bins))
    num_groups = len(bins) // (num_pp_microbatches * dp_degree)
    grid_shape = (num_groups, num_pp_microbatches, dp_degree)
    bin_groups, _, bin_ranks = np.unravel_index(bin_indices, grid_shape)
    bin_lens = [[sample_lens[index] for index in bin_] for bin_ in bins]
    free_tokens = np.array(bin_capacities) - [sum(lens) for lens in bin_lens]
    num_samples = np.array([len(bin_) for bin_ in bins])
    max_num_samples = math.inf if max_samples_per_bin is None else max_samples_per_bin
    bin_costs = [
        packed_attention_cost(
            lens, num_tokens=capacity, max_context_length=max_context_length
        )
        for lens, capacity in zip(bin_lens, bin_capacities, strict=True)
    ]
    rank_costs = np.array(bin_costs).reshape(grid_shape).sum(axis=1)

    # Step 2: list the entries that can swap: an empty one per bin, then the samples, longest first.
    # Swapping a sample with an empty entry moves it.
    movable_samples = sorted(
        (
            (index, bin_index)
            for bin_index, bin_ in enumerate(bins)
            for index in bin_
            if can_move[index]
        ),
        key=lambda sample_and_bin: sample_lens[sample_and_bin[0]],
        reverse=True,
    )
    entry_lens = np.array(
        [0] * len(bins) + [sample_lens[index] for index, _ in movable_samples]
    )
    entry_is_sample = (np.arange(len(entry_lens)) >= len(bins)).astype(int)
    entry_bins = np.array(
        [*bin_indices, *(bin_index for _, bin_index in movable_samples)]
    )

    # Step 3: go around the groups and make the best swap for each one's slowest rank, until no
    # group has one left or `_MAX_SWAPS_TRIED` is reached.
    num_swaps_tried = 0
    num_groups_without_swap = 0
    for group in itertools.cycle(range(num_groups)):
        if num_groups_without_swap == num_groups or num_swaps_tried >= _MAX_SWAPS_TRIED:
            break

        # Entries of the slowest rank, [leaving, 1], against all entries, [entries]. Of its samples,
        # only the 4 longest: trying more takes longer and saves about the same.
        slowest_rank = rank_costs[group].argmax()
        entry_groups, entry_ranks = bin_groups[entry_bins], bin_ranks[entry_bins]
        is_on_slowest = (entry_groups == group) & (entry_ranks == slowest_rank)
        leaving = np.flatnonzero(is_on_slowest)[: num_pp_microbatches + 4, None]
        leaving_bins = entry_bins[leaving]
        num_swaps_tried += leaving.size * entry_lens.size

        # Each swap, [leaving, entries]: what the slowest rank's bin gains and the other bin loses.
        added_tokens = entry_lens - entry_lens[leaving]
        added_squares = entry_lens**2 - entry_lens[leaving] ** 2
        added_samples = entry_is_sample - entry_is_sample[leaving]
        free_after = free_tokens[leaving_bins] - added_tokens
        other_free_after = free_tokens[entry_bins] + added_tokens
        fits = (
            ~is_on_slowest
            & (free_after >= 0)
            & (other_free_after >= 0)
            & (num_samples[leaving_bins] + added_samples <= max_num_samples)
            & (num_samples[entry_bins] - added_samples <= max_num_samples)
        )

        # Both ranks' costs after the swap.
        cost = (
            rank_costs[group, slowest_rank]
            + added_squares
            + padding_cost(free_after)
            - padding_cost(free_tokens[leaving_bins])
        )
        other_cost = (
            rank_costs[entry_groups, entry_ranks]
            - added_squares
            + padding_cost(other_free_after)
            - padding_cost(free_tokens[entry_bins])
        )

        # What the swap saves: the highest costs of both groups before, minus after. Inside one
        # group, `untouched` is the highest cost of the ranks other than the two that swap.
        highest = rank_costs.max(axis=1)
        highest_without_rank = highest_of_others(rank_costs)
        costs_without_slowest = rank_costs[group].copy()
        costs_without_slowest[slowest_rank] = 0
        untouched = highest_of_others(costs_without_slowest)[entry_ranks]
        saved_inside_group = highest[group] - np.maximum(
            np.maximum(cost, other_cost), untouched
        )
        saved_between_groups = (
            highest[group]
            - np.maximum(cost, highest_without_rank[group, slowest_rank])
            + highest[entry_groups]
            - np.maximum(other_cost, highest_without_rank[entry_groups, entry_ranks])
        )
        saved = np.where(
            entry_groups == group, saved_inside_group, saved_between_groups
        )
        saved = np.where(fits, saved, 0)

        # Ranks tied for slowest: no single swap saves anything. Lower this rank's cost, with the
        # other one kept below its group's highest, so that one rank fewer has the highest cost.
        if saved.max() == 0:
            leaves_tie = fits & (other_cost < highest[entry_groups])
            saved = np.where(leaves_tie, highest[group] - cost, 0)

        best = np.unravel_index(saved.argmax(), saved.shape)
        if saved[best] <= 0:
            num_groups_without_swap += 1
            continue

        num_groups_without_swap = 0
        entry, other_entry = leaving[best[0], 0], best[1]
        bin_index, other_bin_index = entry_bins[entry], entry_bins[other_entry]
        other_group, other_rank = entry_groups[other_entry], entry_ranks[other_entry]
        rank_costs[group, slowest_rank] = cost[best]
        rank_costs[other_group, other_rank] = other_cost[best]
        free_tokens[bin_index] = free_after[best]
        free_tokens[other_bin_index] = other_free_after[best]
        num_samples[bin_index] += added_samples[best]
        num_samples[other_bin_index] -= added_samples[best]
        entry_bins[entry], entry_bins[other_entry] = other_bin_index, bin_index
        # Each bin keeps its empty entry, so that samples can still move there.
        entry_bins[: len(bins)] = bin_indices

    # Step 4: rebuild the bins, starting from the samples that had to stay.
    new_bins = [[index for index in bin_ if not can_move[index]] for bin_ in bins]
    for (index, _), bin_index in zip(
        movable_samples, entry_bins[len(bins) :], strict=True
    ):
        new_bins[bin_index].append(index)
    return new_bins


def assign_sorted_bins_to_dp_ranks(
    workloads: list[int], *, dp_degree: int, num_pp_microbatches: int
) -> list[list[int]]:
    """Assign D-wide rows of sorted bins to DP ranks within each G step.

    ``workloads`` is ordered from highest to lowest attention cost. For each
    row of D bins, give the heaviest bin to the rank with the lowest cost
    accumulated in this G step, the next to the next-lowest rank, and so on.
    Rank totals reset for the next G step; every rank receives exactly one
    bin from each of its M rows. This is a greedy heuristic: it does not
    guarantee a smaller maximum rank cost than alternating zig-zag. For M=1,
    keep the original global zig-zag rank order.

    Example:
        # D=2, M=3; the bins are already sorted by attention cost.
        assign_sorted_bins_to_dp_ranks(
            [20, 10, 9, 8, 7, 1], dp_degree=2, num_pp_microbatches=3
        )
        # -> [[0, 1], [3, 2], [5, 4]] (bin indices per rank, per row)
        # Rank totals are [29, 26], versus [35, 20] for zig-zag.
    """
    assert dp_degree > 0 and num_pp_microbatches > 0
    num_bins_per_step = dp_degree * num_pp_microbatches
    assert len(workloads) % num_bins_per_step == 0

    assignments: list[list[int]] = []
    for step_start in range(0, len(workloads), num_bins_per_step):
        rank_workloads = [0] * dp_degree
        for microbatch in range(num_pp_microbatches):
            row_start = step_start + microbatch * dp_degree
            rank_assignments = [0] * dp_degree
            # Preserve the original global zig-zag when M=1, and break ties
            # with the original within-step zig-zag when M>1.
            if num_pp_microbatches == 1:
                tie_direction = -1 if step_start // num_bins_per_step % 2 else 1
            else:
                tie_direction = -1 if microbatch % 2 else 1
            ranks_by_workload = sorted(
                range(dp_degree),
                key=lambda rank: (rank_workloads[rank], tie_direction * rank),
            )
            for offset, rank in enumerate(ranks_by_workload):
                bin_index = row_start + offset
                rank_assignments[rank] = bin_index
                rank_workloads[rank] += workloads[bin_index]
            assignments.append(rank_assignments)

    return assignments


class TrainingBatchBuilder(Configurable):
    """Accumulate `num_prompts_per_train_step` groups and packs
    `[num_microbatches][dp_degree]` flat `TrainingMicrobatch`es.

    Example:
        # num_prompts_per_train_step=2, dp_degree=2, 256 tokens/rank
        # The trigger is 2 trainable GROUPS, regardless of how many samples/tokens each contains.
        training_batch_builder = TrainingBatchBuilder.Config().build(
            num_tokens_per_microbatch_per_dp_rank=256,
            max_context_length=128,
            num_prompts_per_train_step=2,
            dp_degree=2,
            pad_id=0,
            temperature=1.0,
            num_topk_logprobs=0,
            replays_kept_sets=False,
        )
        pending, _ = training_batch_builder.add_training_samples(training_sample_group=group0)
        batch, _ = training_batch_builder.add_training_samples(training_sample_group=group1)
        # pending is None; batch.microbatch_groups: [num_groups][1][2 ranks];
        # each RDMAMicrobatch reads back a TrainingMicrobatch with input: [256 tokens]

    With `rdma_min_tensor_bytes` set, it returns `RDMAMicrobatch`es read over NIXL.

    With `vision_processor` (`Controller.Config.vision_processor`, the one the renderer and
    the generator use), it packs the samples' images as model inputs: each image token's row
    in the image embeddings, and with `build_mrope_positions` M-RoPE positions.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        num_mtp_layers: int = 0
        """Model-derived MTP depth used while preparing token counts."""
        per_sample_pad_multiple: int = 1
        """Pad each sample to this multiple after shifting labels, before packing.
        1 leaves lengths unchanged. Used by flex attention in batch-invariant mode
        so that block boundaries align regardless of batch composition."""
        microbatch_pad_multiple: int | None = None
        """Pad each microbatch to the smallest multiple of this many tokens that holds its samples on
        every DP rank. None pads every microbatch to ``num_tokens_per_microbatch_per_dp_rank`` (T).
        When set, samples without images are packed into full microbatches and one smaller one if
        that pads less, and then balanced across DP ranks: this packing can leave a rank with only
        padding, which has the highest attention cost.

            T = 8192, a step with 20,000 tokens per DP rank
            None   8192 + 8192 + 8192    24,576 tokens, 19% padding
            1024   8192 + 8192 + 4096    20,480 tokens, 2% padding

        Must divide T. Consider T / 8: smaller multiples pad little less and give the trainer more
        microbatch lengths. Compiled regions compile again at the second length and mostly reuse
        that graph for later ones."""
        balance_attention_across_dp_ranks: bool = False
        """Swap samples between DP ranks and microbatches to lower the attention cost of the slowest
        DP ranks. A cost is the sum of squared sample lengths, padding included.

            2 DP ranks, microbatches of 16 tokens, samples of 11 10 9 8 7 6 5 4 2 tokens
                     microbatch 0           microbatch 1           highest costs
            False    11 5 | 10 6            8 4 2 | 9 7
                      146 | 136                88 | 130            146 + 130 = 276
            True     11 4 | 10 6            9 5 2 | 8 7
                      138 | 136               110 | 114            138 + 114 = 252

        The number of microbatches stays the same, and none gets longer. It helps when DP ranks wait
        for each other in every microbatch and attention is a large part of the trainer's step. With
        ``storage_sharding.defer_gradient_reduction`` they wait once per step: leave it off, since a
        rank's total over the step can rise. It does nothing with one DP rank, and does not move
        samples with images. Samples that ``microbatch_pad_multiple`` repacks are always balanced."""
        max_num_documents: int | None = None
        """Maximum non-padding document segments per local trainer microbatch.

        When unset, the trainer uses the microbatch token capacity as the
        CUDA-graph-safe metadata bound without imposing a tighter packing cap.
        """
        rdma_min_tensor_bytes: int | None = 1024
        """Send microbatch tensors of at least this many bytes as RDMA buffers (`RDMAMicrobatch`),
        not in the RPC message:
            None: every tensor in the message.
            1024 (default): tensors >= 1 KiB stay in the builder actor; token counts (8 B) and empty
            tensors go in the message.
        1 KiB because a read costs far more than sending a few bytes. Requires NIXL
        (`scripts/install_rl_env.sh`)."""
        training_sample_builder: TrainingSampleBuilder.Config = field(
            default_factory=TrainingSampleBuilder.Config
        )

        def __post_init__(self) -> None:
            if self.num_mtp_layers < 0:
                raise ValueError("num_mtp_layers must be non-negative")
            if self.per_sample_pad_multiple < 1:
                raise ValueError("per_sample_pad_multiple must be positive")
            # MTP shifts a microbatch's targets by up to num_mtp_layers tokens.
            if (
                self.microbatch_pad_multiple is not None
                and self.microbatch_pad_multiple < max(1, self.num_mtp_layers)
            ):
                raise ValueError(
                    f"microbatch_pad_multiple ({self.microbatch_pad_multiple}) must be positive "
                    f"and at least num_mtp_layers ({self.num_mtp_layers})"
                )
            if self.max_num_documents is not None and self.max_num_documents <= 0:
                raise ValueError("max_num_documents must be positive")
            if (
                self.rdma_min_tensor_bytes is not None
                and self.rdma_min_tensor_bytes < 1
            ):
                raise ValueError(
                    "rdma_min_tensor_bytes must be None or >= 1 (transports reject empty tensors), "
                    f"got {self.rdma_min_tensor_bytes}"
                )

    def __init__(
        self,
        config: Config,
        *,
        num_tokens_per_microbatch_per_dp_rank: int,
        max_context_length: int,
        num_prompts_per_train_step: int,
        dp_degree: int,
        num_pp_microbatches: int = 1,
        pad_id: int,
        temperature: float,
        num_topk_logprobs: int,
        replays_kept_sets: bool,
        vision_processor: VisionProcessor.Config | None = None,
        build_mrope_positions: bool = False,
    ) -> None:
        """``build_mrope_positions``: give microbatches with images 3D M-RoPE positions
        (``mrope_positions``), for a trainer model whose image tokens take them
        (`MultimodalModel.Config.uses_mrope_positions`); the controller sets it."""
        self._training_sample_builder = config.training_sample_builder.build()
        self.seq_len = max_context_length
        if num_tokens_per_microbatch_per_dp_rank < max_context_length:
            raise ValueError(
                "num_tokens_per_microbatch_per_dp_rank "
                f"({num_tokens_per_microbatch_per_dp_rank}) must be at least "
                f"max_context_length ({max_context_length})."
            )
        if config.microbatch_pad_multiple is not None and (
            num_tokens_per_microbatch_per_dp_rank % config.microbatch_pad_multiple
            or num_pp_microbatches > 1
        ):
            raise ValueError(
                f"microbatch_pad_multiple ({config.microbatch_pad_multiple}) must divide "
                "num_tokens_per_microbatch_per_dp_rank "
                f"({num_tokens_per_microbatch_per_dp_rank}) and needs num_pp_microbatches=1, "
                f"got {num_pp_microbatches}."
            )
        self._num_tokens_per_microbatch = num_tokens_per_microbatch_per_dp_rank
        self.pad_id = pad_id
        self._temperature = temperature
        self._num_topk_logprobs = num_topk_logprobs
        self._replays_kept_sets = replays_kept_sets
        self._per_sample_pad_multiple = config.per_sample_pad_multiple
        self._microbatch_pad_multiple = config.microbatch_pad_multiple
        self._balance_attention_across_dp_ranks = (
            config.balance_attention_across_dp_ranks
        )
        self._max_num_documents = config.max_num_documents
        self._num_mtp_layers = config.num_mtp_layers
        self._build_mrope_positions = build_mrope_positions
        self._num_prompts_per_train_step = num_prompts_per_train_step
        self._dp_degree = dp_degree
        # Trainer PP runs this many consecutive microbatches per pipeline step.
        self._num_pp_microbatches = num_pp_microbatches
        self._groups_for_next_batch: list[TrainingSampleGroup] = []
        self._num_consecutive_zero_output_groups = 0
        self._rdma_min_tensor_bytes = config.rdma_min_tensor_bytes
        if self._rdma_min_tensor_bytes is not None:
            RDMAMicrobatch.start_owner()
        # Batches that trainer ranks may still read, oldest first; their pool ranges are reused only after drop().
        self._batches_being_read: deque[list[list[list[RDMAMicrobatch]]]] = deque()
        self._num_batches_registered = 0
        self._vision_processor = (
            None if vision_processor is None else vision_processor.build()
        )

    def _record_untrainable_groups(self, *, group_is_trainable: bool) -> None:
        """Fail when consecutive groups cannot contribute one training sample.

        Each ``num_prompts_per_train_step`` consecutive untrainable groups
        represents one complete untrainable batch. For a target of 8 groups,
        warn after each block of 8 and fail after 10 such batches (80 groups).
        Any trainable group resets the count.
        """
        # A useful group proves the pipeline is making progress, even before
        # enough useful groups have accumulated to form a complete batch.
        if group_is_trainable:
            self._num_consecutive_zero_output_groups = 0
            return

        self._num_consecutive_zero_output_groups += 1
        # Report once per group count that would normally produce a training step.
        if self._num_consecutive_zero_output_groups % self._num_prompts_per_train_step:
            return

        num_untrainable_batches = (
            self._num_consecutive_zero_output_groups // self._num_prompts_per_train_step
        )
        logger.warning(
            "Consecutive untrainable batches: %d/%d (%d rollout groups "
            "produced no trainable samples).",
            num_untrainable_batches,
            _MAX_CONSECUTIVE_UNTRAINABLE_BATCHES,
            self._num_consecutive_zero_output_groups,
        )
        if num_untrainable_batches < _MAX_CONSECUTIVE_UNTRAINABLE_BATCHES:
            return

        raise RuntimeError(
            f"{num_untrainable_batches} consecutive untrainable batches "
            f"({self._num_consecutive_zero_output_groups} rollout groups); "
            "check reward diversity and training-sample filters."
        )

    def add_group(
        self, *, rollout_group: RolloutGroup
    ) -> tuple[TrainingBatch | None, bool]:
        """Build one rollout group's training samples and add them; see `add_training_samples`."""
        with sl.log_trace_span("training_sample_builder"):
            training_sample_group = self._training_sample_builder.build_from_group(
                rollout_group=rollout_group
            )
        with sl.log_trace_span("training_batch_builder_pack"):
            return self.add_training_samples(
                training_sample_group=training_sample_group
            )

    def add_training_samples(
        self, *, training_sample_group: TrainingSampleGroup
    ) -> tuple[TrainingBatch | None, bool]:
        """Add one group and report whether any samples survive training batch builder filtering.

        Args:
            training_sample_group: One rollout group's trainable samples plus rollout metrics.

        Example:
            training_batch_builder = TrainingBatchBuilder.Config().build(
                num_tokens_per_microbatch_per_dp_rank=16384,
                max_context_length=2048,
                num_prompts_per_train_step=2,
                dp_degree=1,
                pad_id=0,
                temperature=1.0,
                num_topk_logprobs=0,
                replays_kept_sets=False,
            )
            training_batch_builder.add_training_samples(training_sample_group=group0)  # -> (None, True)
            training_batch_builder.add_training_samples(training_sample_group=group1)  # -> (TrainingBatch, True)
        """
        # Drop samples longer than seq_len, the model's context length
        samples = training_sample_group.training_samples
        kept = [s for s in samples if self.num_tokens_to_pack(s) <= self.seq_len]
        num_dropped = len(samples) - len(kept)
        if num_dropped:
            logger.warning(
                "TrainingBatchBuilder dropped %d/%d sample(s) exceeding seq_len=%d.",
                num_dropped,
                len(samples),
                self.seq_len,
            )
            training_sample_group = replace(
                training_sample_group,
                training_samples=kept,
                metrics=[
                    *training_sample_group.metrics,
                    m.Metric(
                        "training_batch_builder/num_samples_dropped_oversized",
                        m.Sum(float(num_dropped)),
                    ),
                ],
            )

        group_is_trainable = bool(training_sample_group.training_samples)
        # Keep every group, including groups made empty by rollout, builder, or
        # training batch builder filtering. Empty groups do not count toward the trainable-group
        # target, but they ride with the next training batch so its `group_ids`
        # covers every terminal input. The controller commits those IDs only
        # at the optimizer/checkpoint boundary; dropping an empty group here would
        # leave its dataloader entry pending forever.
        self._groups_for_next_batch.append(training_sample_group)
        self._record_untrainable_groups(group_is_trainable=group_is_trainable)
        num_trainable_groups = sum(
            bool(group.training_samples) for group in self._groups_for_next_batch
        )
        if num_trainable_groups < self._num_prompts_per_train_step:
            return None, group_is_trainable  # accumulate until one full batch is ready
        batch = self._pack_one_training_batch()
        if self._rdma_min_tensor_bytes is None:
            return batch, group_is_trainable

        # Trainer ranks read these tensors from this process. Microbatch indices
        # count rows across groups, in training order.
        microbatch_indices = itertools.count()
        rdma_microbatch_groups = [
            [
                [
                    RDMAMicrobatch.register(
                        microbatch,
                        min_bytes=self._rdma_min_tensor_bytes,
                        batch_index=self._num_batches_registered,
                        dp_rank=dp_rank,
                        microbatch_index=microbatch_index,
                    )
                    for dp_rank, microbatch in enumerate(row)
                ]
                for row, microbatch_index in zip(group, microbatch_indices)
            ]
            for group in batch.microbatch_groups
        ]
        self._num_batches_registered += 1
        self._batches_being_read.append(rdma_microbatch_groups)
        return (
            replace(batch, microbatch_groups=rdma_microbatch_groups),
            group_is_trainable,
        )

    async def maybe_release_oldest_batch(self) -> None:
        """Return the oldest batch's pool ranges for reuse; a no-op when `rdma_min_tensor_bytes` is None.

        Call once per trained batch, in training order, only after every rank's `forward_backward` returned:
        reused ranges would give in-flight reads newer data.
        """
        if self._rdma_min_tensor_bytes is None:
            return
        rdma_microbatch_groups = self._batches_being_read.popleft()
        await asyncio.gather(
            *(
                rdma_microbatch.drop()
                for group in rdma_microbatch_groups
                for row in group
                for rdma_microbatch in row
            )
        )

    def _pack_one_training_batch(self) -> TrainingBatch:
        """Pack the oldest accumulated groups (up to `num_prompts_per_train_step` trainable groups) into one batch."""
        (
            training_samples,
            metrics,
            num_rollout_groups,
            num_metric_only_groups,
            group_ids,
        ) = self._take_groups()
        assignments = self._assign_training_samples_to_microbatches(
            training_samples, num_pp_microbatches=self._num_pp_microbatches
        )
        microbatches: list[list[TrainingMicrobatch]] = []
        for rank_assignments in assignments:
            num_tokens = self._padded_num_tokens(rank_assignments)
            microbatches.append(
                [
                    self._pack_training_samples(samples, num_tokens=num_tokens)
                    for samples in rank_assignments
                ]
            )
        global_loss_token_counts: torch.Tensor | None = None
        global_routing_token_counts: torch.Tensor | None = None
        for rank_microbatches in microbatches:
            for microbatch in rank_microbatches:
                if global_loss_token_counts is None:
                    global_loss_token_counts = torch.zeros_like(
                        microbatch.loss_token_counts
                    )
                    global_routing_token_counts = torch.zeros_like(
                        microbatch.routing_token_counts
                    )
                global_loss_token_counts.add_(microbatch.loss_token_counts)
                assert global_routing_token_counts is not None
                global_routing_token_counts.add_(microbatch.routing_token_counts)
        assert global_loss_token_counts is not None
        assert global_routing_token_counts is not None
        num_global_loss_tokens = int(global_loss_token_counts.reshape(-1)[0].item())
        num_response_tokens = sum(
            int(microbatch.loss_mask.sum().item())
            for rank_microbatches in microbatches
            for microbatch in rank_microbatches
        )
        num_pp_microbatches = self._num_pp_microbatches
        return TrainingBatch(
            microbatch_groups=[
                microbatches[start : start + num_pp_microbatches]
                for start in range(0, len(microbatches), num_pp_microbatches)
            ],
            global_loss_token_counts=global_loss_token_counts,
            global_routing_token_counts=global_routing_token_counts,
            metrics=[
                *metrics,
                # Keep this response-level metric exact without adding a second
                # token-count field to TrainingBatch.
                m.Metric(
                    "loss/generator_logprob_nan_frac",
                    m.NoReduce(
                        (num_response_tokens - num_global_loss_tokens)
                        / max(num_response_tokens, 1)
                    ),
                ),
                *self._packing_metrics(
                    assignments,
                    training_samples,
                    num_rollout_groups,
                    num_metric_only_groups,
                    num_tokens_with_padding=sum(
                        microbatch.labels.numel()
                        for rank_microbatches in microbatches
                        for microbatch in rank_microbatches
                    ),
                ),
            ],
            group_ids=group_ids,
            # Trainer computes policy_age from these at consume time (faithful to what it trains on).
            # min_policy_version is the oldest version this training_sample was sampled under.
            min_policy_versions=[
                training_sample.min_policy_version
                for training_sample in training_samples
            ],
        )

    def _take_groups(
        self,
    ) -> tuple[list[TrainingSample], list[m.Metric], int, int, list[int]]:
        """Pop accumulated groups oldest-first until `num_prompts_per_train_step` are taken."""
        taken_training_samples: list[TrainingSample] = []
        taken_metrics: list[m.Metric] = []
        num_trainable_groups = 0
        cut = 0
        for group in self._groups_for_next_batch:
            if num_trainable_groups >= self._num_prompts_per_train_step:
                break
            cut += 1
            taken_metrics.extend(group.metrics)
            if group.training_samples:
                num_trainable_groups += 1

        # Pack in group-id order so on-policy runs stay reproducible whatever the finish order.
        taken_groups = sorted(
            self._groups_for_next_batch[:cut], key=lambda taken: taken.group_id
        )
        for group in taken_groups:
            taken_training_samples.extend(group.training_samples)

        # surplus carried over
        self._groups_for_next_batch = self._groups_for_next_batch[cut:]
        num_metric_only_groups: int = cut - num_trainable_groups

        return (
            taken_training_samples,
            taken_metrics,
            num_trainable_groups,
            num_metric_only_groups,
            [group.group_id for group in taken_groups],
        )

    def _assign_training_samples_to_microbatches(
        self,
        training_samples: list[TrainingSample],
        *,
        num_pp_microbatches: int = 1,
    ) -> list[list[list[TrainingSample]]]:
        """Pack samples into an FFD-derived grid and balance its attention work.

        T is the token capacity per DP rank, D the DP degree, and M the number
        of PP microbatches per scheduling step. First-fit decreasing (FFD)
        determines B bins subject to T and max_num_documents. Each step has
        M * D slots, so G = ceil(B / (M * D)) steps form a ``[G][M][D]`` grid.
        Try longest-processing-time (LPT) packing: place longest samples first,
        preferring a feasible bin that already holds one of the sample's images,
        then the one with the highest padding-aware attention work, breaking
        ties by fewer packed tokens. If any
        sample cannot fit, discard the partial LPT assignment and reuse FFD,
        splitting its bins to fill the extra slots where possible (the FFD
        fallback ignores image affinity). Both paths
        have the same grid size and therefore the same total padding fraction.

        With ``microbatch_pad_multiple`` and no images, return full microbatches and one smaller one
        instead when that takes fewer tokens, padding included
        (``_pack_with_one_smaller_microbatch``).

        Sort the bins by padding-aware attention cost (see
        ``_attention_workload``), group consecutive bins into D-wide rows, and
        greedily assign each row's heaviest bin to the rank with the least
        cumulative cost in its G step. This heuristic does not guarantee an
        optimal or zig-zag-dominating maximum rank cost. With M=1 it preserves
        the original alternating rank order between G steps.

        With ``balance_attention_across_dp_ranks``, or after repacking for
        ``microbatch_pad_multiple``, bins then swap samples to give the DP ranks
        closer costs (``swap_samples_between_bins``).

        This method returns the first two grid axes flattened as
        ``[G * M][D]``; the trainer runs each M consecutive microbatches as
        one pipeline step.
        """
        num_tokens_per_rank = self._num_tokens_per_microbatch

        # Step 1: find the bin count with FFD, retaining its fallback packing.
        ordered_samples = sorted(
            training_samples,
            key=self.num_tokens_to_pack,
            reverse=True,
        )
        ffd_bins: list[list[TrainingSample]] = []
        ffd_bin_num_tokens: list[int] = []

        for training_sample in ordered_samples:
            num_tokens = self.num_tokens_to_pack(training_sample)
            destination = next(
                (
                    index
                    for index, bin_ in enumerate(ffd_bins)
                    if ffd_bin_num_tokens[index] + num_tokens <= num_tokens_per_rank
                    and (
                        self._max_num_documents is None
                        or len(bin_) < self._max_num_documents
                    )
                ),
                None,
            )
            if destination is None:
                ffd_bins.append([])
                ffd_bin_num_tokens.append(0)
                destination = len(ffd_bins) - 1

            ffd_bins[destination].append(training_sample)
            ffd_bin_num_tokens[destination] += num_tokens

        # Step 2: make the [G][M][D] grid rectangular.
        num_bins_per_step = num_pp_microbatches * self._dp_degree
        assert num_bins_per_step > 0
        target_num_bins = (
            math.ceil(len(ffd_bins) / num_bins_per_step) * num_bins_per_step
        )

        # Step 3: repack across the entire grid, preserving the FFD bin count.
        bins = self._pack_with_lpt(ordered_samples, target_num_bins=target_num_bins)
        if bins is None:
            bins = ffd_bins
            self._expand_bins_by_splitting(bins, target_num_bins=target_num_bins)

        # Step 4: estimate attention work, including tail padding.
        workloads = [self._attention_workload(bin_) for bin_ in bins]
        sorted_bin_indices = sorted(
            range(len(bins)), key=workloads.__getitem__, reverse=True
        )

        # Steps 5-6: keep adjacent bins together and balance their rank totals.
        bin_indices_by_rank = assign_sorted_bins_to_dp_ranks(
            [workloads[index] for index in sorted_bin_indices],
            dp_degree=self._dp_degree,
            num_pp_microbatches=num_pp_microbatches,
        )
        grid = [
            [bins[sorted_bin_indices[index]] for index in rank_indices]
            for rank_indices in bin_indices_by_rank
        ]
        should_balance = self._balance_attention_across_dp_ranks

        def grid_cost(grid: list[list[list[TrainingSample]]]) -> tuple[int, int]:
            return sum(self._padded_num_tokens(row) for row in grid), len(grid)

        # Step 7: try full microbatches and one smaller one. Keep the grid with fewer tokens, padding
        # included, then with fewer microbatches.
        # TODO: repack samples with images too, once `fill_bins` keeps those of one image together.
        # Today it would spread them, and the trainer encodes an image once per microbatch showing it.
        if self._microbatch_pad_multiple is not None and not any(
            sample.images for sample in training_samples
        ):
            max_num_step_tokens, _ = grid_cost(grid)
            repacked_grid = self._pack_with_one_smaller_microbatch(
                ordered_samples,
                pad_multiple=self._microbatch_pad_multiple,
                max_num_step_tokens=max_num_step_tokens,
            )
            if repacked_grid is not None and grid_cost(repacked_grid) < grid_cost(grid):
                grid = repacked_grid
                # `fill_bins` leaves its spare tokens in the last bins it fills, so a rank can get
                # only padding: the highest cost a bin can have.
                should_balance = True

        # Step 8: swap samples between bins, so that DP ranks have closer attention costs.
        if should_balance and self._dp_degree > 1:
            grid = self._swap_samples_between_dp_ranks(
                grid, num_pp_microbatches=num_pp_microbatches
            )
        return grid

    def _pack_with_one_smaller_microbatch(
        self,
        ordered_samples: list[TrainingSample],
        *,
        pad_multiple: int,
        max_num_step_tokens: int,
    ) -> list[list[list[TrainingSample]]] | None:
        """Pack samples into full microbatches and at most one smaller one, the last, with the fewest
        tokens per DP rank that `fill_bins` manages. None if it needs over ``max_num_step_tokens``.

        Example:
            # T = 8192, pad_multiple = 1024, 20,000 sample tokens per DP rank
            # try 20,480 tokens per rank: 8192 + 8192 + 4096
            # then 21,504:                8192 + 8192 + 5120, and so on up to max_num_step_tokens
        """
        num_tokens_per_microbatch = self._num_tokens_per_microbatch
        sample_lens = [self.num_tokens_to_pack(sample) for sample in ordered_samples]
        fewest_step_tokens = round_up(
            math.ceil(sum(sample_lens) / self._dp_degree), pad_multiple
        )
        # At most 17 tries, so that a small multiple does not make packing slow.
        try_every = round_up(
            max(1, math.ceil((max_num_step_tokens - fewest_step_tokens) / 16)),
            pad_multiple,
        )
        for num_step_tokens in range(
            fewest_step_tokens, max_num_step_tokens + 1, try_every
        ):
            num_full, num_smaller_tokens = divmod(
                num_step_tokens, num_tokens_per_microbatch
            )
            # The smaller bins go first: they take the long samples that still fit them.
            num_smaller_bins = self._dp_degree if num_smaller_tokens else 0
            bins = fill_bins(
                sample_lens,
                [num_smaller_tokens] * num_smaller_bins
                + [num_tokens_per_microbatch] * (num_full * self._dp_degree),
                max_samples_per_bin=self._max_num_documents,
            )
            if bins is None:
                continue

            # As in steps 4-6, bins of similar attention work run together, the smaller bins last. The
            # whole step is one group here, so each rank's total over all its microbatches is balanced.
            sample_bins = [[ordered_samples[index] for index in bin_] for bin_ in bins]
            workloads = [self._attention_workload(bin_) for bin_ in sample_bins]
            sorted_bin_indices = sorted(
                range(len(bins)),
                key=lambda index: (index < num_smaller_bins, -workloads[index]),
            )
            bin_indices_by_rank = assign_sorted_bins_to_dp_ranks(
                [workloads[index] for index in sorted_bin_indices],
                dp_degree=self._dp_degree,
                num_pp_microbatches=len(bins) // self._dp_degree,
            )
            return [
                [sample_bins[sorted_bin_indices[index]] for index in rank_indices]
                for rank_indices in bin_indices_by_rank
            ]
        return None

    def _swap_samples_between_dp_ranks(
        self, grid: list[list[list[TrainingSample]]], *, num_pp_microbatches: int
    ) -> list[list[list[TrainingSample]]]:
        """Return ``[G * M][D]`` bins with closer attention costs (``swap_samples_between_bins``)."""
        samples = [sample for row in grid for bin_ in row for sample in bin_]
        sample_indices = iter(range(len(samples)))
        new_bins = swap_samples_between_bins(
            [self.num_tokens_to_pack(sample) for sample in samples],
            [[next(sample_indices) for _ in bin_] for row in grid for bin_ in row],
            [self._padded_num_tokens(row) for row in grid for _ in row],
            dp_degree=self._dp_degree,
            num_pp_microbatches=num_pp_microbatches,
            max_context_length=self.seq_len,
            # The trainer encodes an image once in every microbatch that shows it.
            can_move=[not sample.images for sample in samples],
            max_samples_per_bin=self._max_num_documents,
        )
        sample_bins = [[samples[index] for index in bin_] for bin_ in new_bins]
        return [
            sample_bins[start : start + self._dp_degree]
            for start in range(0, len(sample_bins), self._dp_degree)
        ]

    def _padded_num_tokens(self, rank_assignments: list[list[TrainingSample]]) -> int:
        """Tokens each DP rank's microbatch is padded to; all ranks get the same."""
        if self._microbatch_pad_multiple is None:
            return self._num_tokens_per_microbatch
        fullest_rank = max(
            sum(self.num_tokens_to_pack(sample) for sample in samples)
            for samples in rank_assignments
        )
        # At least one multiple: ranks without samples still run a padding-only microbatch.
        return round_up(max(fullest_rank, 1), self._microbatch_pad_multiple)

    def _attention_workload(self, training_samples: list[TrainingSample]) -> int:
        """Estimate document and tail-padding attention as squared lengths.

        ``packed_attention_cost`` of the bin's samples: padding positions reset
        at ``seq_len``, so even an empty bin costs
        ``(T // seq_len) * seq_len**2 + (T % seq_len)**2``.
        """
        # TODO(rl): Account for hybrid sliding-window or linear-attention layers, and for
        #   vision encoder work (distinct images per bin), which image affinity concentrates.
        #   Change `swap_samples_between_bins` too: it repeats this cost for many swaps at once.
        return packed_attention_cost(
            [self.num_tokens_to_pack(sample) for sample in training_samples],
            num_tokens=self._num_tokens_per_microbatch,
            max_context_length=self.seq_len,
        )

    def _pack_with_lpt(
        self,
        ordered_samples: list[TrainingSample],
        *,
        target_num_bins: int,
    ) -> list[list[TrainingSample]] | None:
        """Put longest samples first into a feasible bin that already holds one of their
        images, else into the highest-workload feasible bin.

        Image affinity lets the trainer encode the images of a GRPO group in fewer
        microbatches (step 1 in `_pack_image_inputs`'s example).
        Adding a sample cannot increase padding-aware attention work. Break
        workload ties by fewer packed tokens to spread full-length documents
        whose work exactly replaces one padding segment.
        Return None if token or document capacity blocks a sample; the caller
        then discards this partial assignment and uses the FFD fallback.
        """
        num_tokens_per_bin = self._num_tokens_per_microbatch
        bins: list[list[TrainingSample]] = [[] for _ in range(target_num_bins)]
        bin_num_tokens = [0] * target_num_bins
        bin_workloads = [self._attention_workload([])] * target_num_bins
        bin_image_hashes: list[set[str]] = [set() for _ in range(target_num_bins)]

        for sample in ordered_samples:
            num_tokens = self.num_tokens_to_pack(sample)
            image_hashes = {image.hash_value for image in sample.images}
            destination = max(
                (
                    index
                    for index, bin_ in enumerate(bins)
                    if bin_num_tokens[index] + num_tokens <= num_tokens_per_bin
                    and (
                        self._max_num_documents is None
                        or len(bin_) < self._max_num_documents
                    )
                ),
                # False for every bin when a sample has no images, so text samples pick
                # the same bin as before.
                key=lambda index: (
                    not image_hashes.isdisjoint(bin_image_hashes[index]),
                    bin_workloads[index],
                    -bin_num_tokens[index],
                ),
                default=None,
            )
            if destination is None:
                return None

            bins[destination].append(sample)
            bin_num_tokens[destination] += num_tokens
            bin_workloads[destination] = self._attention_workload(bins[destination])
            bin_image_hashes[destination] |= image_hashes

        return bins

    def _expand_bins_by_splitting(
        self,
        bins: list[list[TrainingSample]],
        *,
        target_num_bins: int,
    ) -> None:
        """Fill extra FFD grid slots from multi-sample bins when this lowers cost.

        A max-heap tracks each bin with more than one sample by attention
        workload. For every required bin, move a sample from the current
        heaviest donor only if it reduces the higher of the two bins' estimated
        costs, including padding. Filling stops at the new bin's
        token or document limit. Keeping one sample in every donor avoids
        replacing one empty bin with another.

        Every successful inner-loop iteration moves one sample. The outer loop
        either appends a non-empty bin or stops and pads the remaining slots, so
        neither loop can stall when no further redistribution is possible.
        """
        num_tokens_per_bin = self._num_tokens_per_microbatch
        donor_heap = [
            (-self._attention_workload(bin_), -len(bin_), index)
            for index, bin_ in enumerate(bins)
            if len(bin_) > 1
        ]
        heapq.heapify(donor_heap)

        while len(bins) < target_num_bins:
            new_bin: list[TrainingSample] = []
            new_bin_num_tokens = 0
            skipped_donors: list[tuple[int, int, int]] = []

            while donor_heap and (
                self._max_num_documents is None
                or len(new_bin) < self._max_num_documents
            ):
                negative_workload, _, donor_index = heapq.heappop(donor_heap)
                donor = bins[donor_index]
                donor_workload = -negative_workload
                new_bin_workload = self._attention_workload(new_bin)
                current_max_workload = max(donor_workload, new_bin_workload)
                best_move: tuple[int, int, int, int] | None = None
                for sample_index, sample in enumerate(donor):
                    num_tokens = self.num_tokens_to_pack(sample)
                    if new_bin_num_tokens + num_tokens > num_tokens_per_bin:
                        continue
                    donor_after = self._attention_workload(
                        donor[:sample_index] + donor[sample_index + 1 :]
                    )
                    new_bin_after = self._attention_workload([*new_bin, sample])
                    max_after = max(donor_after, new_bin_after)
                    if max_after >= current_max_workload:
                        continue
                    move = (max_after, -num_tokens, sample_index, donor_after)
                    if best_move is None or move < best_move:
                        best_move = move

                if best_move is None:
                    skipped_donors.append((negative_workload, -len(donor), donor_index))
                    continue

                _, negative_num_tokens, sample_index, donor_after = best_move
                num_tokens = -negative_num_tokens
                sample = donor[sample_index]
                donor.pop(sample_index)
                new_bin.append(sample)
                new_bin_num_tokens += num_tokens

                if len(donor) > 1:
                    heapq.heappush(
                        donor_heap,
                        (-donor_after, -len(donor), donor_index),
                    )

                # Filling the new bin can make a previously skipped move useful.
                for donor_entry in skipped_donors:
                    heapq.heappush(donor_heap, donor_entry)
                skipped_donors.clear()

            for donor_entry in skipped_donors:
                heapq.heappush(donor_heap, donor_entry)

            if not new_bin:
                break

            bins.append(new_bin)
            if len(new_bin) > 1:
                heapq.heappush(
                    donor_heap,
                    (-self._attention_workload(new_bin), -len(new_bin), len(bins) - 1),
                )

        bins.extend([] for _ in range(target_num_bins - len(bins)))

    def num_tokens_to_pack(self, training_sample: TrainingSample) -> int:
        """Tokens this training_sample contributes to a packed input.

        The loss-target split drops the last token (``input_ids = raw[:-1]``), and batch-invariant
        mode rounds the length up to ``per_sample_pad_multiple``.

        Example:

            # token_ids of length 6, per_sample_pad_multiple=1     -> 5
            # token_ids of length 6, per_sample_pad_multiple=8     -> 8
        """
        num_tokens = len(training_sample.token_ids) - 1
        return round_up(num_tokens, self._per_sample_pad_multiple)

    # TODO(async-rl): make packing pluggable -- a `Packer` protocol on `TrainingBatchBuilder.Config` (e.g. `TextPacker`)
    #   so callers swap logic per modality, and move the image path (`_pack_image_inputs`, the
    #   `images` branches) into an image packer.
    def _pack_training_samples(
        self, training_samples: list[TrainingSample], *, num_tokens: int | None = None
    ) -> TrainingMicrobatch:
        """Concatenate samples into one local microbatch of `num_tokens` (None: a full one).

        - Labels and logits are shifted
        -`positions` restart at 0 per sample

        Example:

            # Two three-token samples in an eight-token local microbatch.
            input_ids = [10, 11, 20, 21, 0, 0, 0, 0]
            labels    = [11, 12, 21, 22, 0, 0, 0, 0]
            positions = [ 0,  1,  0,  1, 0, 1, 2, 3]
        """
        pad_values = {**_PAD_VALUES, "input_ids": self.pad_id, "labels": self.pad_id}
        packed_fields: dict[str, list[np.ndarray]] = {
            key: [] for key in (*pad_values, "positions", "padding_mask")
        }
        sample_lens: list[int] = []

        # Shift labels/logits and pad to per_sample_pad_multiple.
        for training_sample in training_samples:
            sample = {
                "input_ids": training_sample.token_ids[:-1],
                "labels": training_sample.token_ids[1:],
                "generator_logprobs": training_sample.logprobs[1:],
                "loss_mask": training_sample.loss_mask[1:],
                "advantages": training_sample.advantage[1:],
            }
            sample_len = append_padded_segment(
                packed_fields,
                sample,
                per_sample_pad_multiple=self._per_sample_pad_multiple,
                pad_values=pad_values,
                padding_mask=None,
            )
            sample_lens.append(sample_len)

        packed = pack_microbatch_fields(
            packed_fields,
            num_tokens=(
                self._num_tokens_per_microbatch if num_tokens is None else num_tokens
            ),
            max_context_length=self.seq_len,
            fill_values=pad_values,
            dtypes=_DTYPES,
            pin_memory=False,
        )
        generator_logprobs = packed["generator_logprobs"]
        loss_mask = packed["loss_mask"]
        topk_token_ids = topk_logprobs = None
        if self._num_topk_logprobs > 0:
            for training_sample in training_samples:
                # to_input_dict scatters one row per True in loss_mask; a wrong count shifts later rows.
                # The rows need no [1:] shift like the fields above: a sample's first token is a
                # prompt token, which has no row.
                num_loss_tokens = int(training_sample.loss_mask[1:].sum())
                num_rows = (
                    0
                    if training_sample.topk_token_ids is None
                    else len(training_sample.topk_token_ids)
                )
                if num_rows != num_loss_tokens:
                    # TODO: drop only this rollout (a TrainingSampleBuilder drop reason) instead: this
                    # raise escapes `add_group` and ends the run. Not done yet: a mismatch means a
                    # generator or Verifiers bug, and none is known.
                    raise ValueError(
                        f"{training_sample.rollout_id.to_string()} has {num_rows} top-k rows "
                        f"for {num_loss_tokens} loss tokens"
                    )
                if self._replays_kept_sets:
                    _check_kept_sets(training_sample)
            # The [0, k] seed gives an empty microbatch [0, k] rows; np.concatenate rejects an empty list.
            k = self._num_topk_logprobs
            topk_token_ids = torch.from_numpy(
                np.concatenate(
                    [np.zeros((0, k), dtype=np.int32)]
                    + [sample.topk_token_ids for sample in training_samples],
                    dtype=np.int32,
                )
            )
            topk_logprobs = torch.from_numpy(
                np.concatenate(
                    [np.zeros((0, k), dtype=np.float32)]
                    + [sample.topk_logprobs for sample in training_samples],
                    dtype=np.float32,
                )
            )
        positions_tensor = packed["positions"]
        padding_mask_tensor = packed["padding_mask"]
        loss_token_counts, routing_token_counts = get_mtp_token_counts(
            target_mask=loss_mask & torch.isfinite(generator_logprobs),
            positions=positions_tensor,
            padding_mask=padding_mask_tensor,
            num_mtp_layers=self._num_mtp_layers,
        )
        model_kwargs = {}
        vision_processor = None
        if any(sample.images for sample in training_samples):
            # The controller gives the training batch builder the renderer's vision processor.
            assert self._vision_processor is not None
            model_kwargs = self._pack_image_inputs(
                training_samples,
                processor=self._vision_processor,
                sample_lens=sample_lens,
                positions=positions_tensor,
            )
            vision_processor = self._vision_processor.config
        return TrainingMicrobatch(
            input=packed["input_ids"],
            labels=packed["labels"],
            positions=positions_tensor,
            generator_logprobs=generator_logprobs,
            # TODO: support per-turn temperature: record it on each RolloutTurn and carry it
            # per token like generator_logprobs, instead of the run's sampling temperature.
            temperature=torch.full_like(generator_logprobs, self._temperature),
            loss_mask=loss_mask,
            advantages=packed["advantages"],
            padding_mask=padding_mask_tensor,
            loss_token_counts=loss_token_counts,
            routing_token_counts=routing_token_counts,
            model_kwargs=model_kwargs,
            vision_processor=vision_processor,
            generator_topk_token_ids=topk_token_ids,
            generator_topk_logprobs=topk_logprobs,
            replays_kept_sets=self._replays_kept_sets,
        )

    def _pack_image_inputs(
        self,
        training_samples: list[TrainingSample],
        *,
        processor: VisionProcessor,
        sample_lens: list[int],
        positions: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Build a packed microbatch's image model inputs: each distinct image file once, its
        grid, each placeholder token's row in the image embeddings (-1 for text), and with
        `build_mrope_positions` 3D M-RoPE positions.

        The samples of a GRPO group show the same images. The training batch builder dedups them in
        two steps: it packs a group's samples into the same microbatch (step 1), then ships and
        encodes each distinct image of a microbatch once (step 2, here). Example: one step of 2
        groups x 2 samples on 2 DP ranks, image k in group g0 and image m in group g1, each
        placeholder token drawn as its image's letter:

            samples       a0: t k k k t t     a1: t k k k t t t      (group g0)
                          b0: t m m t t       b1: t m m t t t        (group g1)

            1. `_pack_with_lpt` picks each sample's microbatch, preferring one that already
               holds the sample's image:
                          rank 0: [a0 a1]  rank 1: [b0 b1]     k and m each encoded once
               instead of rank 0: [a0 b0]  rank 1: [a1 b1]     k and m each encoded on both ranks

            2. This method builds rank 0's image inputs. The image embeddings (the model's
               "vision bank") are the vision encoder's output for the microbatch's distinct
               images, stacked in order, one row per image token; each token gets its row:
                          tokens       t  k k k  t  t | t  k k k  t  t  t | pad
                          rows        -1  0 1 2 -1 -1 |-1  0 1 2 -1 -1 -1 |  -1   image_vision_bank_indices_T
                          image_files  [file k]    each distinct image (by hash) once, ~15 KB
                          grid_thw     [grid of k]

            3. `TrainingMicrobatch.preprocess_images`, on the trainer: file k ->
               resize_and_normalize -> patchify_all -> pixel_values (~2.4 MB of float32),
               once per distinct image.

            4. The model encodes k once into embedding rows [e0 e1 e2], and each placeholder
               token takes its row: tokens 1 and 7 both take e0 (`gather_vision_embeds`).

        Placement follows the renderer's placeholder ranges, not the token ids: the policy can
        sample the placeholder id in a completion, where it is text. ``mrope_positions`` (with
        `build_mrope_positions`) restart per sample, like ``positions``; text and padding repeat
        the 1D position on all three axes. Without images the model uses ``positions`` (the
        same values) and runs its dummy vision forward, so every DP rank still runs the encoder.

        Args:
            training_samples: The packed samples, in packing order.
            processor: The vision processor the renderer computed the grids with.
            sample_lens: Packed length of each sample (input tokens + alignment padding).
            positions: The microbatch's packed 1D positions, padding included.
        """
        merge = processor.config.spatial_merge_size
        bank_rows = np.full(len(positions), -1, dtype=np.int64)
        bank_start_by_hash: dict[str, int] = {}
        # Each distinct image of the microbatch once, in the order of their embedding rows:
        # the trainer encodes these, and every placeholder token takes its row.
        distinct_images: list[PromptImage] = []
        num_bank_rows = 0
        mrope_positions = (
            positions.unsqueeze(1).repeat(1, 3) if self._build_mrope_positions else None
        )
        start = 0
        for training_sample, sample_len in zip(
            training_samples, sample_lens, strict=True
        ):
            for image, placeholder in zip(
                training_sample.images, training_sample.image_placeholders, strict=True
            ):
                # A run's embedding rows follow its placeholder count, the vision encoder's
                # embeddings the grid, and the gather does not check that they agree.
                num_tokens = processor.num_placeholder_tokens(image.grid_thw)
                if placeholder.length != num_tokens:
                    raise ValueError(
                        f"Image {image.hash_value} ({image.source_path}): grid {image.grid_thw} "
                        f"gives {num_tokens} tokens, but the prompt has "
                        f"{placeholder.length} placeholders; the renderer and the trainer "
                        "must use the same vision processor."
                    )
                if image.hash_value not in bank_start_by_hash:
                    bank_start_by_hash[image.hash_value] = num_bank_rows
                    distinct_images.append(image)
                    num_bank_rows += num_tokens
                bank_start = bank_start_by_hash[image.hash_value]
                token = start + placeholder.offset
                bank_rows[token : token + num_tokens] = np.arange(
                    bank_start, bank_start + num_tokens
                )
            if training_sample.images and mrope_positions is not None:
                mrope_positions[start : start + sample_len] = get_mrope_positions(
                    sample_len,
                    [
                        (placeholder.offset, (t, h // merge, w // merge))
                        for (t, h, w), placeholder in zip(
                            (image.grid_thw for image in training_sample.images),
                            training_sample.image_placeholders,
                            strict=True,
                        )
                    ],
                )
            start += sample_len
        image_inputs = {
            # The image files, concatenated; `TrainingMicrobatch.preprocess_images` turns
            # them into pixel values on the trainer.
            "image_files": torch.frombuffer(
                bytearray(b"".join(image.data for image in distinct_images)),
                dtype=torch.uint8,
            ),
            "image_file_sizes": torch.tensor(
                [len(image.data) for image in distinct_images], dtype=torch.int64
            ),
            "grid_thw": torch.tensor(
                [image.grid_thw for image in distinct_images], dtype=torch.int64
            ),
            "image_vision_bank_indices_T": torch.from_numpy(bank_rows),
        }
        if mrope_positions is not None:
            image_inputs["mrope_positions"] = mrope_positions
        return image_inputs

    def _packing_metrics(
        self,
        assignments: list[list[list[TrainingSample]]],
        training_samples: list[TrainingSample],
        num_rollout_groups: int,
        num_metric_only_groups: int,
        *,
        num_tokens_with_padding: int,
    ) -> list[m.Metric]:
        """Per-training-batch packing + count metrics. (policy age is logged at trainer consume time.)"""
        num_real_tokens = sum(len(sample.token_ids) - 1 for sample in training_samples)
        padding_frac = (
            num_tokens_with_padding - num_real_tokens
        ) / num_tokens_with_padding
        image_metrics = []
        if self._vision_processor is not None:
            # Images the trainer encodes (once per microbatch) vs images the samples show.
            num_encoded_images = sum(
                len({image.hash_value for sample in bin_ for image in sample.images})
                for row in assignments
                for bin_ in row
            )
            image_metrics = [
                m.Metric(
                    "train_batch/num_sample_images",
                    m.NoReduce(
                        float(sum(len(sample.images) for sample in training_samples))
                    ),
                ),
                m.Metric(
                    "train_batch/num_encoded_images",
                    m.NoReduce(float(num_encoded_images)),
                ),
            ]
        return [
            *image_metrics,
            m.Metric(
                "train_batch/padding_frac",
                m.NoReduce(padding_frac),
            ),
            m.Metric(
                "train_batch/num_microbatches",
                m.NoReduce(float(len(assignments))),
            ),
            m.Metric(
                "train_batch/num_rollout_groups", m.NoReduce(float(num_rollout_groups))
            ),
            m.Metric(
                "train_batch/num_metric_only_groups",
                m.NoReduce(float(num_metric_only_groups)),
            ),
            m.Metric(
                "train_batch/num_training_samples",
                m.NoReduce(float(len(training_samples))),
            ),
        ]


def _check_kept_sets(training_sample: TrainingSample) -> None:
    """Raise unless each scored loss token's row is its whole kept set; a row that lost a kept
    token (e.g. an engine keeping ties past top_k) would bias the replayed ratios silently.

        label 3, ids [3, 4, 0], logprobs [log .75, log .25, -inf]   OK
        label 3, ids [3, 4, 0], logprobs [log .75, -inf, -inf]      raises: mass .75
        label 3, ids [5, 4, 0], logprobs [log .75, log .25, -inf]   raises: no label
        generator logprob NaN (the loss drops the token)            not checked
    """
    if training_sample.topk_token_ids is None:  # no loss tokens
        return

    loss_mask = training_sample.loss_mask[1:]
    labels = training_sample.token_ids[1:][loss_mask]
    scored = np.isfinite(training_sample.logprobs[1:][loss_mask])
    kept = training_sample.topk_logprobs != -np.inf
    label_counts = ((training_sample.topk_token_ids == labels[:, None]) & kept).sum(-1)
    log_mass = np.logaddexp.reduce(training_sample.topk_logprobs, axis=-1)

    # Rows are fp32 logprobs renormalized over the kept set: 1e-3 leaves room for rounding.
    is_bad = scored & ((label_counts != 1) | (np.abs(log_mass) > 1e-3))
    if is_bad.any():
        row = int(np.flatnonzero(is_bad)[0])
        raise ValueError(
            f"{training_sample.rollout_id.to_string()}: a top-k row is not its token's whole "
            f"kept set ({int(is_bad.sum())} rows). First, loss token {row}: label {labels[row]} "
            f"kept {label_counts[row]} times (needs 1), mass {np.exp(log_mass[row]):.6f} (needs 1)"
        )
