# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""``drop_page_cache_after_load`` on real files, counting cached pages with ``mincore``."""

import contextlib
import ctypes
import errno
import itertools
import mmap
import os
import tempfile
import unittest
from datetime import timedelta
from types import SimpleNamespace
from typing import Any
from unittest import mock

import torch
import torch.distributed as dist
import torch.nn as nn
from safetensors.torch import save_file
from torch.distributed.checkpoint import HuggingFaceStorageReader
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorTestBase,
    with_comms,
)

from torchtitan.components.checkpointer import base, CheckpointManager
from torchtitan.components.checkpointer.torch_checkpointing import (
    TorchCheckpointingManager,
)
from torchtitan.config import CallableFunction
from torchtitan.tools import filesystem


def files_in(directory: str) -> list[str]:
    paths = [os.path.join(directory, name) for name in os.listdir(directory)]
    return [path for path in paths if os.path.isfile(path) and os.path.getsize(path)]


def cached_fraction(directory: str) -> float:
    """The fraction of the pages of the files in ``directory`` that Linux has cached."""
    libc = ctypes.CDLL(None, use_errno=True)
    num_pages = num_cached = 0
    for path in files_in(directory):
        with open(path, "rb") as file:
            # Mapping a file caches nothing. from_buffer needs a writable map.
            view = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_COPY)
        first_byte = ctypes.c_char.from_buffer(view)
        is_cached = (ctypes.c_ubyte * -(-len(view) // mmap.PAGESIZE))()
        if libc.mincore(
            ctypes.byref(first_byte), ctypes.c_size_t(len(view)), is_cached
        ):
            raise OSError(ctypes.get_errno(), "mincore failed", path)
        num_pages += len(is_cached)
        num_cached += sum(page & 1 for page in is_cached)
        # close() raises while first_byte still points into the map.
        del first_byte
        view.close()
    return num_cached / num_pages


def write_file(*path: str) -> None:
    with open(os.path.join(*path), "wb") as file:
        file.write(os.urandom(1 << 20))


def cache_files(directory: str) -> None:
    """Cache every page of the files in ``directory``."""
    for path in files_in(directory):
        with open(path, "rb") as file:
            # Linux only drops pages that are already on disk.
            os.fsync(file.fileno())
            file.read()


def skip_unless_droppable(test: unittest.TestCase, directory: str) -> None:
    """Skip on a filesystem whose files live in the page cache, such as tmpfs."""
    if not hasattr(os, "posix_fadvise"):
        test.skipTest("Needs os.posix_fadvise")
    with tempfile.TemporaryDirectory(dir=directory) as probe:
        write_file(probe, "file")
        with open(os.path.join(probe, "file"), "rb") as file:
            os.fsync(file.fileno())
            os.posix_fadvise(file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        if cached_fraction(probe) != 0:
            test.skipTest(f"Linux cannot drop the pages of files in {directory}")


def build_manager(
    manager_cls: type[base.BaseCheckpointManager],
    model: nn.Module,
    base_folder: str,
    **config: Any,
) -> base.BaseCheckpointManager:
    """Build a manager whose Hugging Face names are the model's own names."""
    return manager_cls.Config(interval=1, keep_latest_k=0, **config).build(
        model_parts=[model],
        # Any Stateful works: these tests only look at the model.
        optimizers=nn.Linear(1, 1),
        lr_schedulers=nn.Linear(1, 1),
        ema=None,
        extra_states={},
        sd_adapter=SimpleNamespace(
            hf_assets_path=os.path.join(base_folder, "hf"),
            to_hf=lambda state_dict, **_: dict(state_dict),
            from_hf=lambda state_dict, **_: state_dict,
            get_hf_storage_reader=lambda path, _: HuggingFaceStorageReader(path),
        ),
        base_folder=base_folder,
    )


def save_hf(model: nn.Module, base_folder: str) -> str:
    checkpoint_id = os.path.join(base_folder, "hf")
    os.makedirs(checkpoint_id)
    save_file(model.state_dict(), os.path.join(checkpoint_id, "model.safetensors"))
    return checkpoint_id


class TestDropPageCache(unittest.TestCase):
    def setUp(self):
        self.directory = self.enterContext(tempfile.TemporaryDirectory())

    def test_drops_files_and_symlink_targets(self):
        skip_unless_droppable(self, self.directory)
        # A Hugging Face snapshot: a link to a blob and a file, next to a subdirectory
        # and two links that lead to no file.
        snapshot = os.path.join(self.directory, "snapshot")
        os.makedirs(os.path.join(snapshot, "original"))
        write_file(self.directory, "blob")
        write_file(snapshot, "tokenizer.json")
        os.symlink("../blob", os.path.join(snapshot, "model.safetensors"))
        os.symlink("../missing", os.path.join(snapshot, "dead.safetensors"))
        os.symlink("loop.safetensors", os.path.join(snapshot, "loop.safetensors"))
        cache_files(snapshot)
        self.assertEqual(cached_fraction(snapshot), 1)

        with self.assertLogs(filesystem.logger) as logs:
            filesystem.drop_page_cache(snapshot)

        # No warning about the other entries.
        self.assertEqual(len(logs.output), 1)
        self.assertIn("Dropped the page cache of 2 files", logs.output[0])
        self.assertEqual(cached_fraction(snapshot), 0)

    def test_logs_a_file_that_fails_and_drops_the_rest(self):
        skip_unless_droppable(self, self.directory)
        for name in ("a", "b", "c"):
            write_file(self.directory, name)
        cache_files(self.directory)
        path_b = os.path.join(self.directory, "b")
        posix_fadvise = os.posix_fadvise

        def fail_on_b(fd, *args):
            if os.path.sameopenfile(fd, file_b.fileno()):
                raise OSError(errno.EINVAL, "Invalid argument")
            posix_fadvise(fd, *args)

        with (
            open(path_b, "rb") as file_b,
            mock.patch.object(os, "posix_fadvise", fail_on_b),
            self.assertLogs(filesystem.logger, "WARNING") as logs,
        ):
            filesystem.drop_page_cache(self.directory)

        self.assertEqual(len(logs.output), 1)
        self.assertIn(path_b, logs.output[0])
        self.assertEqual(cached_fraction(self.directory), 1 / 3)

    def test_logs_a_directory_that_cannot_be_listed(self):
        with self.assertLogs(filesystem.logger, "WARNING"):
            filesystem.drop_page_cache(os.path.join(self.directory, "missing"))

    def test_skips_a_remote_directory(self):
        with self.assertNoLogs(filesystem.logger):
            filesystem.drop_page_cache("gs://bucket/step-10")


class TestDropPageCacheAfterLoad(unittest.TestCase):
    def setUp(self):
        self.base_folder = self.enterContext(tempfile.TemporaryDirectory())

    def test_every_load_path(self):
        skip_unless_droppable(self, self.base_folder)
        for manager_cls, in_hf, drop in itertools.product(
            (CheckpointManager, TorchCheckpointingManager), (False, True), (False, True)
        ):
            with (
                self.subTest(manager=manager_cls.__name__, in_hf=in_hf, drop=drop),
                tempfile.TemporaryDirectory(dir=self.base_folder) as base_folder,
            ):
                saved = nn.Linear(512, 512)
                if in_hf:
                    checkpoint_id = save_hf(saved, base_folder)
                else:
                    manager = build_manager(manager_cls, saved, base_folder)
                    manager.save(curr_step=1)
                    manager.close()
                    checkpoint_id = os.path.join(base_folder, "checkpoint", "step-1")
                cache_files(checkpoint_id)

                # Without the option, the files stay cached.
                option = {"drop_page_cache_after_load": True} if drop else {}
                loaded = nn.Linear(512, 512)
                manager = build_manager(
                    manager_cls, loaded, base_folder, initial_load_in_hf=in_hf, **option
                )
                self.assertTrue(manager.load())
                manager.close()

                torch.testing.assert_close(loaded.weight, saved.weight)
                self.assertEqual(cached_fraction(checkpoint_id), 0 if drop else 1)

    def test_resume_drops_the_base_and_the_checkpoint(self):
        skip_unless_droppable(self, self.base_folder)
        # The frozen weight comes from the base, the bias from step-1.
        model = nn.Linear(512, 512)
        model.weight.requires_grad_(False)
        manager = build_manager(
            CheckpointManager,
            model,
            self.base_folder,
            initial_load_in_hf=True,
            model_param_checkpoint_type_map=CallableFunction.Config(
                fn={"weight": "base", "bias": "checkpoint"}.get
            ),
            drop_page_cache_after_load=True,
        )
        checkpoint_ids = [
            save_hf(model, self.base_folder),
            os.path.join(self.base_folder, "checkpoint", "step-1"),
        ]
        manager.save(curr_step=1)
        for checkpoint_id in checkpoint_ids:
            cache_files(checkpoint_id)

        self.assertTrue(manager.load())
        manager.close()

        self.assertEqual([cached_fraction(path) for path in checkpoint_ids], [0, 0])

    def test_raises_where_pages_cannot_be_dropped(self):
        # macOS has no os.posix_fadvise. Remove it here; the patch puts it back.
        with contextlib.ExitStack() as stack:
            if hasattr(os, "posix_fadvise"):
                stack.enter_context(mock.patch.object(os, "posix_fadvise"))
                del os.posix_fadvise
            with self.assertRaisesRegex(ValueError, "posix_fadvise"):
                CheckpointManager.Config(drop_page_cache_after_load=True)


class TestDropPageCacheAcrossRanks(DTensorTestBase):
    @property
    def world_size(self) -> int:
        return 2

    @property
    def backend(self) -> str:
        return "gloo"

    @property
    def device_type(self) -> str:
        return "cpu"

    @with_comms
    def test_every_rank_drops_after_the_last_read(self):
        # Two ranks of one host. Rank 1 reads late, which gives rank 0 time to drop
        # too early if nothing makes it wait:
        #   rank 0:  read           | drop
        #   rank 1:  ... late read  | drop
        with tempfile.TemporaryDirectory() as directory:
            skip_unless_droppable(self, directory)
            # Both ranks load rank 0's checkpoint.
            shared = [directory]
            dist.broadcast_object_list(shared, src=0)
            checkpoint_id = os.path.join(shared[0], "step-1")
            if self.rank == 0:
                os.makedirs(checkpoint_id)
                write_file(checkpoint_id, ".metadata")
            dist.barrier()
            events = dist.FileStore(os.path.join(shared[0], "events"), self.world_size)

            def load_checkpoint(_self, _states, checkpoint_id, **_) -> None:
                if self.rank == 1:
                    # Times out with a RuntimeError when rank 0 waits, as it should.
                    with contextlib.suppress(RuntimeError):
                        events.wait(["rank 0 dropped"], timedelta(seconds=1))
                cache_files(checkpoint_id)
                events.set(f"rank {self.rank} read", "")

            posix_fadvise = os.posix_fadvise
            all_read_at_drop = []

            def drop(*args) -> None:
                all_read_at_drop.append(events.check(["rank 0 read", "rank 1 read"]))
                posix_fadvise(*args)
                events.set(f"rank {self.rank} dropped", "")

            manager = build_manager(
                CheckpointManager,
                nn.Linear(1, 1),
                directory,
                initial_load_path=checkpoint_id,
                drop_page_cache_after_load=True,
            )
            with (
                mock.patch.object(
                    CheckpointManager, "_load_checkpoint", load_checkpoint
                ),
                mock.patch.object(os, "posix_fadvise", drop),
            ):
                manager.load()
                cached_at_return = cached_fraction(checkpoint_id)

            manager.close()
            # Close the store, then keep rank 0's directory until rank 1 is done with it.
            del events
            dist.barrier()

        # The checkpoint has one file, so each rank drops once.
        self.assertEqual(all_read_at_drop, [True])
        self.assertEqual(cached_at_return, 0)


if __name__ == "__main__":
    unittest.main()
