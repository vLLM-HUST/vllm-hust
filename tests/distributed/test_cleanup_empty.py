# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from unittest.mock import Mock, patch

import pytest
import torch

from vllm import platforms, triton_utils
from vllm.distributed import parallel_state


@pytest.mark.parametrize(
    "cpu,unspecified,available,cleanup",
    [
        (True, False, False, False),
        (False, True, False, False),
        (False, True, True, True),
        (False, False, False, True),
    ],
)
def test_allocator_cleanup(cpu, unspecified, available, cleanup):
    platform = Mock()
    platform.is_rocm.return_value = False
    platform.is_cpu.return_value = cpu
    platform.is_unspecified.return_value = unspecified
    with (
        patch.object(platforms, "current_platform", platform),
        patch.object(parallel_state, "destroy_model_parallel") as destroy_model,
        patch.object(parallel_state, "destroy_distributed_environment") as destroy_env,
        patch.object(parallel_state.envs, "disable_envs_cache"),
        patch.object(parallel_state, "gc"),
        patch.object(triton_utils, "HAS_TRITON", False),
        patch.object(
            torch.accelerator, "is_available", return_value=available
        ) as probe,
        patch.object(torch.accelerator, "empty_cache") as empty,
        patch.object(torch.accelerator, "empty_host_cache", create=True) as empty_host,
    ):
        parallel_state.cleanup_dist_env_and_memory()

    destroy_model.assert_called_once_with()
    destroy_env.assert_called_once_with()
    assert probe.call_count == int(unspecified)
    assert empty.call_count == empty_host.call_count == int(cleanup)
