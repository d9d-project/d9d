import logging
import sys

from .builtin import BASE_DOMAIN, BaseDim
from .configured import DistributedContext


def configure_logging(dist_context: DistributedContext, level: int = logging.INFO, *, force: bool = False) -> None:
    """Configures the root logger to write to stdout with the coordinates of this rank.

    Call this in the job script after ``init_dist_context()``. Each record that reaches the root logger gets
    the logger name and the coordinates in ``BASE_DOMAIN``, e.g. ``[d9d] [pp:0-dp:3-cp:0-tp:0]``.
    If the root logger already has handlers, the call does nothing unless ``force=True``.

    Args:
        dist_context: The distributed context of this process.
        level: The level of the root logger.
        force: Whether to remove and close existing root handlers before configuring logging.
    """
    qualifier = "-".join(f"{dim}:{dist_context.coordinate(BASE_DOMAIN, dim)}" for dim in BaseDim)
    logging.basicConfig(
        level=level,
        stream=sys.stdout,
        format=f"[%(name)s] [{qualifier}] %(asctime)s - %(levelname)s - %(message)s",
        force=force,
    )
