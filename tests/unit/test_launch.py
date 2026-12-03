import hashlib
import os
from pathlib import Path
import subprocess
import sys
from textwrap import dedent
from unittest.mock import Mock

import pytest

from hcu_areal import areal_adaptor, launch
from hcu_areal.infra.platforms import prepare_process_environment
from hcu_areal.infra.scheduler.ray import (
    _prepare_worker_specs_factory,
    launcher_runtime_options,
)
from types import SimpleNamespace


def test_package_overlay_preserves_upstream(tmp_path, monkeypatch):
    source = tmp_path / "3rdparty/AReaL/areal"
    source.mkdir(parents=True)
    original = b"# upstream\n"
    (source / "__init__.py").write_bytes(original)
    (source / "module.py").write_bytes(b"value = 1\n")
    monkeypatch.setattr(
        launch, "_UPSTREAM_INIT_SHA256", hashlib.sha256(original).hexdigest()
    )
    launch._package_fingerprint.cache_clear()
    overlay = launch.install_package_init(
        tmp_path, cache_dir=tmp_path / "cache", env={}
    )
    assert (source / "__init__.py").read_bytes() == original
    assert (overlay / "areal/__init__.py").read_bytes() == Path(
        launch.__file__
    ).with_name("patch_init.py").read_bytes()
    assert (source / "module.py").read_text() == "value = 1\n"
    stored_source = (overlay / ".hcu-areal-upstream").read_text(encoding="utf-8")
    assert Path(stored_source) == source.resolve()
    assert not (overlay / "_patched").exists()
    assert not (overlay / "areal/module.py").exists()
    assert (
        launch.install_package_init(tmp_path, cache_dir=tmp_path / "cache", env={})
        == overlay
    )


def test_bridge_overlay_defers_legacy_imports(tmp_path, monkeypatch):
    source = tmp_path / "3rdparty/AReaL/areal"
    legacy = tmp_path / "legacy"
    modules = {
        source / "__init__.py": "# upstream\n",
        source / "version.py": '__version__ = "test"\n',
        source / "infra.py": "def __getattr__(name):\n    return None\n",
        source / "api/cli_args.py": """
            from dataclasses import dataclass, field

            @dataclass
            class MegatronEngineConfig:
                bridge_type: str = field(
                    default="mbridge",
                    metadata={"choices": ["mbridge", "megatron-bridge"]},
                )
        """,
        source / "models/mcore/registry.py": """
            from typing import Any

            from mbridge.core.bridge import Bridge

            def make_mcore_model(bridge: Bridge | Any | None = None):
                return bridge
        """,
        source / "engine/megatron_engine.py": """
            import mbridge
            import areal.models.mcore.bailing_moe_bridge
            from areal.models.mcore.hf_load import load_weights_from_hf_with_mbridge_fast
            from areal.models.mcore.hf_save import (
                save_critic_value_head,
                save_weights_to_hf_with_mbridge_fast,
            )
            from areal.models.mcore.registry import make_mcore_model
            from areal.models.tree_attn.module import (
                build_tree_attn_kwargs,
                patch_bridge_for_tree_training,
            )

            class MegatronEngine:
                def __init__(self, config):
                    self.mcore_config = config.megatron
                    self.bridge_cls = getattr(self.mcore_config, "bridge_type", "mbridge")

                def initialize(self, tree=False):
                    with patch_bridge_for_tree_training(
                        tree and self.bridge_cls == "mbridge"
                    ):
                        if self.bridge_cls == "mbridge":
                            return mbridge.AutoBridge.from_pretrained()
                        return make_mcore_model("megatron-bridge")

                def load_hf_weights(self):
                    return load_weights_from_hf_with_mbridge_fast()

                def save_hf_weights(self):
                    return save_weights_to_hf_with_mbridge_fast(), save_critic_value_head()
        """,
        source / "models/mcore/bailing_moe_bridge.py": "import mbridge\n",
        source / "models/mcore/hf_load.py": """
            from mbridge.core.bridge import Bridge

            def load_weights_from_hf_with_mbridge_fast():
                return "loaded"
        """,
        source / "models/mcore/hf_save.py": """
            from mbridge.core.bridge import Bridge

            def save_critic_value_head():
                return "critic"

            def save_weights_to_hf_with_mbridge_fast():
                return "saved"
        """,
        source / "models/tree_attn/tree.py": """
            def build_tree_attn_kwargs():
                return {}
        """,
        source / "models/tree_attn/module.py": """
            from .tree import build_tree_attn_kwargs

            try:
                from .module_megatron import patch_bridge_for_tree_training
            except ImportError:
                patch_bridge_for_tree_training = None
        """,
        source / "models/tree_attn/module_megatron.py": """
            from contextlib import contextmanager
            import mbridge

            @contextmanager
            def patch_bridge_for_tree_training(enable):
                assert enable
                mbridge.tree_active = True
                try:
                    yield
                finally:
                    mbridge.tree_active = False
        """,
        legacy / "mbridge/__init__.py": """
            import sys

            tree_active = False

            class AutoBridge:
                @classmethod
                def from_pretrained(cls):
                    assert "areal.models.mcore.bailing_moe_bridge" in sys.modules
                    return "tree" if tree_active else "legacy"
        """,
        legacy / "mbridge/core/bridge.py": "class Bridge:\n    pass\n",
    }
    for path, content in modules.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(dedent(content), encoding="utf-8")
    monkeypatch.setattr(
        launch,
        "_UPSTREAM_INIT_SHA256",
        hashlib.sha256((source / "__init__.py").read_bytes()).hexdigest(),
    )
    overlay = launch.install_package_init(
        tmp_path, cache_dir=tmp_path / "cache", env={}
    )
    script = """
        import dataclasses
        import importlib.util
        from pathlib import Path
        import sys
        from types import SimpleNamespace

        assert importlib.util.find_spec("mbridge") is None
        from areal.api.cli_args import MegatronEngineConfig
        from areal.engine import megatron_engine

        assert Path(megatron_engine.__file__) == Path(sys.argv[1])
        assert dataclasses.fields(MegatronEngineConfig)[0].default == "megatron-bridge"
        default = MegatronEngineConfig()
        assert default.bridge_type == "megatron-bridge"
        engine = megatron_engine.MegatronEngine(SimpleNamespace(megatron=default))
        assert engine.initialize() == "megatron-bridge"
        fallback = megatron_engine.MegatronEngine(
            SimpleNamespace(megatron=SimpleNamespace())
        )
        assert fallback.bridge_cls == "megatron-bridge"
        assert "mbridge" not in sys.modules
        assert "areal.models.mcore.hf_load" not in sys.modules
        assert "areal.models.mcore.hf_save" not in sys.modules

        sys.path.insert(0, sys.argv[2])
        legacy = MegatronEngineConfig(bridge_type="mbridge")
        engine = megatron_engine.MegatronEngine(SimpleNamespace(megatron=legacy))
        assert engine.initialize() == "legacy"
        assert engine.load_hf_weights() == "loaded"
        assert engine.save_hf_weights() == ("saved", "critic")
        assert engine.initialize(tree=True) == "tree"
    """
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-S",
            "-c",
            dedent(script),
            str((source / "engine/megatron_engine.py").resolve()),
            str(legacy.resolve()),
        ],
        cwd=tmp_path,
        env={
            **os.environ,
            "HCU_AREAL_ENABLE": "0",
            "PYTHONPATH": os.pathsep.join((str(overlay), str(launch.ROOT))),
        },
        check=True,
    )
    for path, content in modules.items():
        assert path.read_text(encoding="utf-8") == dedent(content)


def test_role_is_prepared_before_service_starts(monkeypatch):
    events = []
    monkeypatch.setenv("HCU_AREAL_ENABLE", "0")
    monkeypatch.setattr(
        launch, "prepare_process_environment", lambda: events.append("environment")
    )
    monkeypatch.setattr(
        areal_adaptor,
        "apply_process_role",
        lambda module: events.append(("patch", module)),
    )
    monkeypatch.setattr(
        launch.runpy,
        "run_module",
        lambda module, **kwargs: events.append(("run", module)),
    )
    monkeypatch.setattr(sys, "argv", ["pytest"])
    module = "areal.v2.training_service.guard"
    launch.run_explicit_module(module, ["--port", "1234"])
    assert events == ["environment", ("patch", module), ("run", module)]


def test_device_visibility_and_ray_environment():
    env = {
        "HCU_AREAL_ENABLE": "1",
        "HIP_VISIBLE_DEVICES": "2",
        "HCU_AREAL_UNSET_ENV": "OLD",
        "OLD": "x",
    }
    prepare_process_environment(env)
    assert env["CUDA_VISIBLE_DEVICES"] == "2"
    assert "HIP_VISIBLE_DEVICES" not in env and "OLD" not in env
    options = launcher_runtime_options(
        {"HCU_AREAL_ENABLE": "1", "PYTHONPATH": "/repo", "CUDA_VISIBLE_DEVICES": "2"}
    )
    assert options == {
        "runtime_env": {"env_vars": {"HCU_AREAL_ENABLE": "1", "PYTHONPATH": "/repo"}}
    }


def test_ray_explicit_worker_environment_wins():
    spec = SimpleNamespace(env_vars={"TMS_INIT_ENABLE": "0"})

    def original(scheduler, role, count, specs):
        specs[0].env_vars.update(TMS_INIT_ENABLE="1", LD_PRELOAD="tms.so")
        return specs

    result = _prepare_worker_specs_factory(original)(object(), "actor", 1, [spec])
    assert result[0].env_vars == {"TMS_INIT_ENABLE": "0", "LD_PRELOAD": "tms.so"}


def test_owned_ray_is_released_on_driver_failure(tmp_path, monkeypatch):
    owner = Mock()
    monkeypatch.setattr(launch, "runtime_environment", lambda runtime: {})
    monkeypatch.setattr(launch, "install_package_init", lambda **kwargs: None)
    monkeypatch.setattr(
        launch, "start_owned_ray", lambda config, env: (owner, "127.0.0.1:1234")
    )
    stop = Mock()
    monkeypatch.setattr(launch, "stop_owned_ray", stop)
    monkeypatch.setattr(
        launch.subprocess, "Popen", Mock(side_effect=RuntimeError("driver failed"))
    )
    config = {
        "runtime": {
            "driver_log": str(tmp_path / "driver.log"),
            "entrypoint": "driver.py",
            "ray": {"mode": "auto"},
        },
        "training": {},
    }
    with pytest.raises(RuntimeError, match="driver failed"):
        launch.run_training(config)
    stop.assert_called_once_with(owner)
