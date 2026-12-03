# SPDX-License-Identifier: Apache-2.0

"""Bridge selection for the unmodified AReaL v2.1.0 Megatron engine."""

import builtins
from contextlib import nullcontext
from functools import wraps
from importlib import import_module
from importlib.machinery import PathFinder
import sys
from types import SimpleNamespace
from typing import Any

from hcu_areal.api.cli_args import set_megatron_bridge_default


_CONFIG = "areal.api.cli_args"
_ENGINE = "areal.engine.megatron_engine"
_REGISTRY = "areal.models.mcore.registry"
_BAILING_BRIDGE = "areal.models.mcore.bailing_moe_bridge"
_TREE = "areal.models.tree_attn.module"
_HF_HELPERS = {
    "areal.models.mcore.hf_load": ("load_weights_from_hf_with_mbridge_fast",),
    "areal.models.mcore.hf_save": (
        "save_critic_value_head",
        "save_weights_to_hf_with_mbridge_fast",
    ),
}


class _LegacyBridge:
    @property
    def AutoBridge(self):
        bridge = import_module("mbridge")
        import_module(_BAILING_BRIDGE)
        return bridge.AutoBridge


def _defer(module_name, name):
    def call(*args, **kwargs):
        return getattr(import_module(module_name), name)(*args, **kwargs)

    return call


def _tree_training_context(enabled):
    if not enabled:
        return nullcontext()
    tree_training = import_module(_TREE).patch_bridge_for_tree_training
    if tree_training is None:
        raise RuntimeError(
            "Megatron tree training requires the legacy mbridge backend."
        )
    return tree_training(True)


def _local_import(target, original):
    def load(name, globals=None, locals=None, fromlist=(), level=0):
        if level == 0 and target == _REGISTRY:
            if name == "mbridge.core.bridge" and fromlist == ("Bridge",):
                # The pinned registry uses Bridge only in a type annotation.
                return SimpleNamespace(Bridge=Any)
        if level == 0 and target == _ENGINE:
            if name == "mbridge" and not fromlist:
                return _LegacyBridge()
            if name == _BAILING_BRIDGE and not fromlist:
                # The registration runs before the first legacy AutoBridge call.
                return sys.modules["areal"]
            if name in _HF_HELPERS and fromlist == _HF_HELPERS[name]:
                return SimpleNamespace(
                    **{attr: _defer(name, attr) for attr in fromlist}
                )
            if name == _TREE and fromlist == (
                "build_tree_attn_kwargs",
                "patch_bridge_for_tree_training",
            ):
                return SimpleNamespace(
                    build_tree_attn_kwargs=_defer(name, "build_tree_attn_kwargs"),
                    patch_bridge_for_tree_training=_tree_training_context,
                )
        return original(name, globals, locals, fromlist, level)

    return load


def _set_engine_bridge_fallback(engine):
    original = engine.__init__

    @wraps(original)
    def init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        if not hasattr(self.mcore_config, "bridge_type"):
            self.bridge_cls = "megatron-bridge"

    engine.__init__ = init


class _BridgeLoader:
    def __init__(self, loader):
        self._loader = loader

    def __getattr__(self, name):
        return getattr(self._loader, name)

    def exec_module(self, module):
        name = module.__name__
        if name == _CONFIG:
            self._loader.exec_module(module)
            set_megatron_bridge_default(module.MegatronEngineConfig)
            return

        # Give these modules a private import function only while they load.
        # All other imports, including later calls by these modules, are normal.
        original = builtins.__import__
        module_builtins = vars(builtins).copy()
        module_builtins["__import__"] = _local_import(name, original)
        module.__dict__["__builtins__"] = module_builtins
        try:
            self._loader.exec_module(module)
        finally:
            module_builtins["__import__"] = original
        if name == _ENGINE:
            _set_engine_bridge_fallback(module.MegatronEngine)


class _BridgeFinder:
    def find_spec(self, fullname, path=None, target=None):
        if fullname not in (_CONFIG, _ENGINE, _REGISTRY):
            return None
        spec = PathFinder.find_spec(fullname, path, target)
        if spec is not None and spec.loader is not None:
            spec.loader = _BridgeLoader(spec.loader)
        return spec


_finder = _BridgeFinder()


def install():
    """Select the adapter before the HCU-managed AReaL entry imports its API."""
    if _finder not in sys.meta_path:
        sys.meta_path.insert(0, _finder)
