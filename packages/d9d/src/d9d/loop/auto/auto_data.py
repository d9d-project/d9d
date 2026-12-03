"""Default data provider built from a configuration."""

from collections.abc import Callable
from typing import Annotated, Literal

import torch
from pydantic import BaseModel, ConfigDict, Field
from torch.utils.data import Dataset
from torchdata.stateful_dataloader import StatefulDataLoader

from d9d.data import (
    CollateFn,
    FixedCountMicrobatchPacker,
    MicrobatchPackStream,
    PinMemoryMicrobatchPackStream,
    SampleConcatDataset,
    ShardIndexingMode,
    num_microbatches_for_global_batch,
    shard_dataset_data_parallel,
)

from ..control import DataProvider, InitializeDataProviderContext

DatasetFactory = Callable[[InitializeDataProviderContext], Dataset]
"""A callable that builds the (unsharded) dataset, given the context of the data provider.

The context can guard data preparation (e.g. with ``context.dist_context.main_process_first()``). A dataset that
draws random numbers takes its seeds from ``context.seed_scope``.
"""


class SampleMicrobatchConfig(BaseModel):
    """Configuration for microbatches of a fixed number of samples.

    Attributes:
        name: Discriminator field. Always ``"samples"``.
        size: The number of samples in a microbatch on a single rank.
    """

    model_config = ConfigDict(extra="forbid")

    name: Literal["samples"] = "samples"
    size: int


class ConcatMicrobatchConfig(BaseModel):
    """Configuration for microbatches that are one row of concatenated samples.

    The dataset must implement ``DatasetImplementingItemLengthProtocol``. The collator receives a list with one
    ``SampleRow`` and concatenates its samples, e.g. ``concat_collate``. See
    ``SampleConcatDataset.from_item_lengths()``.

    Attributes:
        name: Discriminator field. Always ``"concat"``.
        max_length: The maximum length of a row.
    """

    model_config = ConfigDict(extra="forbid")

    name: Literal["concat"] = "concat"
    max_length: int


AutoMicrobatchConfig = Annotated[SampleMicrobatchConfig | ConcatMicrobatchConfig, Field(discriminator="name")]
"""Discriminated union of the supported ways to form a microbatch."""


class AutoDataConfig(BaseModel):
    """Configuration for the default data pipeline.

    Attributes:
        global_batch_size: The total effective batch size across all replicas and accumulation, in microbatch
            items: samples, or rows of concatenated samples.
        microbatch: How the loader forms a microbatch.
        shard_indexing_mode: The dataset sharding strategy.
        shuffle: Whether to reshuffle the data every epoch.
        drop_last: Whether to drop the trailing incomplete microbatch and pack. Set it to ``False`` for evaluation.
        num_workers: The number of subprocesses to use for data loading.
        pin_memory: Whether to copy the packs into pinned host memory before returning them.
        persistent_workers: Whether to keep worker processes alive between epochs.
        prefetch_factor: The number of batches each worker prefetches ahead.
        timeout: The timeout in seconds for collecting a batch from workers.
    """

    model_config = ConfigDict(extra="forbid")

    global_batch_size: int
    microbatch: AutoMicrobatchConfig
    shard_indexing_mode: ShardIndexingMode = ShardIndexingMode.sequential
    shuffle: bool = False
    drop_last: bool = True
    num_workers: int
    pin_memory: bool = True
    persistent_workers: bool = False
    prefetch_factor: int | None = None
    timeout: float = 0.0


class AutoDataProvider(DataProvider):
    """Data provider for the default data stack, which shards the dataset, loads microbatches and packs them per step.

    With ``ConcatMicrobatchConfig``, the provider concatenates the samples into rows before it shards them.
    The dataset is sharded across data-parallel ranks and loaded by a stateful loader at the microbatch size.
    The loader shuffles with its own generator, seeded from ``shard_seed_scope`` of the context.
    The number of microbatches per step follows from the global batch size. A ``FixedCountMicrobatchPacker``
    groups the microbatches, and a ``PinMemoryMicrobatchPackStream`` pins the packs if enabled.
    For a different stack, write your own ``DataProvider``.
    """

    def __init__(self, dataset_factory: DatasetFactory, collator: CollateFn, config: AutoDataConfig):
        """Constructs the ``AutoDataProvider`` object.

        Args:
            dataset_factory: Builds the unsharded dataset given the context of the data provider.
            collator: Collates individual samples into a microbatch.
            config: The serializable settings for the default stack.
        """
        self._dataset_factory = dataset_factory
        self._collator = collator
        self._config = config

    def __call__(self, context: InitializeDataProviderContext) -> MicrobatchPackStream:
        dataset = self._dataset_factory(context)

        match self._config.microbatch:
            case SampleMicrobatchConfig(size=size):
                microbatch_size = size
            case ConcatMicrobatchConfig(max_length=max_length):
                # Before sharding, so that all ranks get the same rows and run the same number of steps.
                dataset = SampleConcatDataset.from_item_lengths(dataset, max_length=max_length)
                microbatch_size = 1
            case _:
                raise ValueError(f"Unknown microbatch config ({self._config.microbatch}).")

        dataset = shard_dataset_data_parallel(
            dataset, context.dist_context, indexing_mode=self._config.shard_indexing_mode
        )

        loader = StatefulDataLoader(
            dataset,
            batch_size=microbatch_size,
            collate_fn=self._collator,
            shuffle=self._config.shuffle,
            num_workers=self._config.num_workers,
            # The loader's own pinning does not traverse dataclasses. The stream below pins the packs instead.
            pin_memory=False,
            persistent_workers=self._config.persistent_workers,
            prefetch_factor=self._config.prefetch_factor,
            timeout=self._config.timeout,
            drop_last=self._config.drop_last,
            generator=torch.Generator().manual_seed(context.shard_seed_scope.child("loader").seed),
        )

        microbatches_per_step = num_microbatches_for_global_batch(
            context.dist_context, self._config.global_batch_size, microbatch_size
        )

        stream: MicrobatchPackStream = FixedCountMicrobatchPacker(
            loader, microbatches_per_step=microbatches_per_step, drop_last=self._config.drop_last
        )

        if self._config.pin_memory:
            stream = PinMemoryMicrobatchPackStream(stream)

        return stream
