import logging
import re
from contextlib import contextmanager

import pytest
from d9d.dist_context import BASE_DOMAIN, BaseDim, configure_logging


class _Rank:
    def coordinate(self, domain, dim):
        assert domain is BASE_DOMAIN
        return {BaseDim.PP: 1, BaseDim.DP: 3, BaseDim.CP: 0, BaseDim.TP: 2}[dim]


@contextmanager
def _isolated_root_logger():
    # Detach pytest's handlers so force=True cannot close them.
    root = logging.getLogger()
    handlers = root.handlers.copy()
    level = root.level
    for handler in handlers:
        root.removeHandler(handler)
    try:
        yield root
    finally:
        for handler in root.handlers.copy():
            root.removeHandler(handler)
            handler.close()
        for handler in handlers:
            root.addHandler(handler)
        root.setLevel(level)


@pytest.mark.local
def test_configure_logging_prefixes_each_record_once(capsys):
    ctx = _Rank()
    with _isolated_root_logger() as root:
        configure_logging(ctx)
        configure_logging(ctx, level=logging.WARNING)
        assert root.level == logging.INFO

        logging.getLogger("d9d").info("loss=1.5")
        logging.getLogger("job.train").info("training")

    timestamp = r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3}"
    assert re.sub(timestamp, "<time>", capsys.readouterr().out).splitlines() == [
        "[d9d] [pp:1-dp:3-cp:0-tp:2] <time> - INFO - loss=1.5",
        "[job.train] [pp:1-dp:3-cp:0-tp:2] <time> - INFO - training",
    ]


@pytest.mark.local
@pytest.mark.parametrize("force", [False, True])
def test_configure_logging_respects_existing_handlers(capsys, force):
    with _isolated_root_logger() as root:
        logging.basicConfig(level=logging.WARNING, format="original %(message)s")
        configure_logging(_Rank(), level=logging.DEBUG, force=force)
        assert root.level == (logging.DEBUG if force else logging.WARNING)

        logger = logging.getLogger("d9d.loop")
        logger.debug("details")
        logger.warning("warning")

    captured = capsys.readouterr()
    if force:
        assert not captured.err
        details, warning = captured.out.splitlines()
        assert details.endswith(" - DEBUG - details")
        assert warning.endswith(" - WARNING - warning")
    else:
        assert not captured.out
        assert captured.err == "original warning\n"
