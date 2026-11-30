# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

from types import SimpleNamespace

import pytest
import torch

from deepspeed.compile import init_sp


@pytest.fixture
def autosp_init_stubs(monkeypatch):
    # Stand in for the collaborators init_autosp consults: the environment
    # compatibility check, the process-group mesh query, and the checkpointing
    # registration. None of them is what these tests are about.
    monkeypatch.setattr(init_sp, "_check_autosp_compatibility", lambda: None)
    monkeypatch.setattr(init_sp, "extract_mesh_size", lambda param_dict: (2, 1))
    monkeypatch.setattr(init_sp, "register_long_context_checkpointing", lambda: None)

    recorded = {}

    def fake_apply_autosp(gm, real_inputs, debug, sp_size, dp_size):
        recorded["debug"] = debug

    monkeypatch.setattr(init_sp, "apply_autosp", fake_apply_autosp)
    monkeypatch.setattr(torch._inductor, "compile", lambda gm, real_inputs: None)
    return recorded


def _config(debug_log):
    return SimpleNamespace(_param_dict={}, compile_config=SimpleNamespace(debug_log=debug_log))


def test_autosp_backend_forwards_compile_debug_log(autosp_init_stubs):
    # Regression: init_autosp hardcoded debug=False, so compile.debug_log=true
    # silently produced no AutoSP rewrite logs while ZeRO passes logged fine.
    recorded = autosp_init_stubs
    backend_fn = init_sp.init_autosp(_config(debug_log=True))
    backend_fn(None, None)
    assert recorded["debug"] is True


def test_autosp_backend_defaults_debug_off(autosp_init_stubs):
    recorded = autosp_init_stubs
    backend_fn = init_sp.init_autosp(_config(debug_log=False))
    backend_fn(None, None)
    assert recorded["debug"] is False
