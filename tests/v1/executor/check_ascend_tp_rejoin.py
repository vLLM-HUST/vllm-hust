# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Hardware test. Run explicitly on two reserved Ascend devices with a
local BERT embedding checkpoint. No serving traffic may share the test.
"""

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any


class FinishThenFail:
    """Cause one recoverable non-driver error after all model collectives."""

    rank: int
    execute_model: Callable[..., Any]

    def init_worker_extension(self):
        base = Path(os.environ["TP2_TEST_DIR"])
        (base / f"{self.rank}-{os.getpid()}").touch()
        if self.rank != 1:
            return
        execute = self.execute_model

        def fail_once(*args, **kwargs):
            output = execute(*args, **kwargs)
            batch = args[0] if args else kwargs["scheduler_output"]
            if batch.num_scheduled_tokens:
                try:
                    (base / "armed").unlink()
                except FileNotFoundError:
                    return output
                raise RuntimeError("test failure after TP collectives")
            return output

        self.execute_model = fail_once


def test_ascend_pooling_peer_rejoins(tmp_path):
    import openai
    import pytest

    from tests.utils import RemoteOpenAIServer

    model = os.environ["TP2_TEST_MODEL"]
    assert Path(model).is_dir()
    args = [
        "--host",
        "127.0.0.1",
        "--runner",
        "pooling",
        "--dtype",
        "float16",
        "--tensor-parallel-size",
        "2",
        "--distributed-executor-backend",
        "mp",
        "--enforce-eager",
        "--no-enable-prefix-caching",
        "--no-async-scheduling",
        "--worker-extension-cls",
        "check_ascend_tp_rejoin.FinishThenFail",
    ]
    env = {
        "TP2_TEST_DIR": str(tmp_path),
        "HUST_EXPERIMENTAL_TP2_REJOIN": "1",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "PYTHONPATH": os.pathsep.join(
            filter(None, [str(Path(__file__).parent), os.getenv("PYTHONPATH")])
        ),
    }
    with (
        RemoteOpenAIServer(model, args, env_dict=env, max_wait_seconds=600) as server,
        server.get_client(timeout=240) as client,
    ):

        def embed():
            return client.embeddings.create(model=model, input="a green tree")

        reference = embed().data[0].embedding
        assert len(reference) > 0 and any(reference)
        (tmp_path / "armed").touch()
        with pytest.raises(openai.InternalServerError):
            embed()
        assert not (tmp_path / "armed").exists()
        assert embed().data[0].embedding == pytest.approx(reference, abs=1e-4)
        assert len(list(tmp_path.glob("0-*"))) == 1
        assert len(list(tmp_path.glob("1-*"))) == 2
