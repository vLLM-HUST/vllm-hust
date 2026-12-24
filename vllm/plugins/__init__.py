# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import logging
import os
import threading
from collections import Counter
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import vllm.envs as envs

if TYPE_CHECKING:
    from vllm.plugins.endpoint_plugins.interface import EndpointPlugin
    from vllm.tasks import SupportedTask

logger = logging.getLogger(__name__)

# Default plugins group will be loaded in all processes(process0, engine core
# process and worker processes)
DEFAULT_PLUGINS_GROUP = "vllm.general_plugins"
# IO processor plugins group will be loaded in process0 only
IO_PROCESSOR_PLUGINS_GROUP = "vllm.io_processor_plugins"
# Platform plugins group will be loaded in all processes when
# `vllm.platforms.current_platform` is called and the value not initialized,
PLATFORM_PLUGINS_GROUP = "vllm.platform_plugins"
# Stat logger plugins group will be loaded in process0 only when serve vLLM with
# async mode.
STAT_LOGGER_PLUGINS_GROUP = "vllm.stat_logger_plugins"
# Endpoint plugins group is loaded in the API server front end process only.
# Each entry point resolves to a factory returning an `EndpointPlugin`
# (see `vllm/plugins/endpoint_plugins/interface.py`).
ENDPOINT_PLUGINS_GROUP = "vllm.endpoint_plugins"

# make sure one process only loads plugins once
plugins_loaded = False
_plugin_lock = threading.RLock()
_loading_plugins_pid: int | None = None
_plugin_load_failed = False
_plugin_selection: frozenset[str] | None = None
_plugins_loaded_pid: int | None = None
_plugin_values: dict[tuple[str, str], str] = {}
_fork_reinitializers: dict[str, Callable[[], Any]] = {}


def load_plugins_by_group(group: str) -> dict[str, Callable[[], Any]]:
    """Load plugins registered under the given entry point group."""
    return _load_plugins_by_group(group, envs.VLLM_PLUGINS, check_selection=False)


def _load_plugins_by_group(
    group: str, allowed_plugins: list[str] | None, *, check_selection: bool
) -> dict[str, Callable[[], Any]]:
    from importlib.metadata import entry_points

    discovered_plugins = entry_points(group=group)
    if check_selection and allowed_plugins is not None:
        selected = set(allowed_plugins) - {""}
        counts = Counter(plugin.name for plugin in discovered_plugins)
        duplicates = sorted(name for name in selected if counts[name] > 1)
        if duplicates:
            raise ValueError(f"Duplicate general plugins: {duplicates}")
        # The shared filter can include names from uninstalled optional groups.
        # Only discovered general entries belong to this loader.

    if len(discovered_plugins) == 0:
        logger.debug("No plugins for group %s found.", group)
        return {}

    # Check if the only discovered plugin is the default one
    is_default_group = group == DEFAULT_PLUGINS_GROUP
    # Use INFO for non-default groups and DEBUG for the default group
    log_level = logger.debug if is_default_group else logger.info

    log_level("Available plugins for group %s:", group)
    for plugin in discovered_plugins:
        log_level("- %s -> %s", plugin.name, plugin.value)
        from vllm.plugins.evidence import _emit_host_event

        _emit_host_event("discovered", group, plugin.name, plugin.value)

    if allowed_plugins is None:
        log_level(
            "All plugins in this group will be loaded. "
            "Set `VLLM_PLUGINS` to control which plugins to load."
        )

    plugins = dict[str, Callable[[], Any]]()
    for plugin in discovered_plugins:
        if allowed_plugins is None or plugin.name in allowed_plugins:
            if allowed_plugins is not None:
                log_level("Loading plugin %s", plugin.name)

            try:
                func = plugin.load()
            except Exception as plugin_error:
                logger.exception("Failed to load plugin %s", plugin.name)
                try:
                    _emit_host_event(
                        "failed",
                        group,
                        plugin.name,
                        plugin.value,
                        detail="entry_point.load",
                    )
                except Exception as evidence_error:
                    raise plugin_error from evidence_error
                if check_selection and allowed_plugins is not None:
                    raise
            else:
                plugins[plugin.name] = func
                _plugin_values[(group, plugin.name)] = plugin.value
                _emit_host_event("resolved", group, plugin.name, plugin.value)
        else:
            _emit_host_event(
                "skipped", group, plugin.name, plugin.value, detail="allowlist"
            )

    return plugins


def _reset_plugin_lock() -> None:
    global _plugin_lock
    # A thread owning the parent's lock may not exist in the child.
    _plugin_lock = threading.RLock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_plugin_lock)


def load_general_plugins() -> None:
    """Initialize once per process. Partial registrations cannot be rolled back."""
    global plugins_loaded, _plugins_loaded_pid, _loading_plugins_pid
    global _plugin_selection, _plugin_load_failed
    # Callbacks can join a thread that itself attempts discovery.
    lock = _plugin_lock
    if not lock.acquire(blocking=False):
        raise RuntimeError("General plugin initialization in progress")
    try:
        pid = os.getpid()
        if _loading_plugins_pid == pid:
            # Same-thread recursive import. Readiness remains unpublished.
            return
        if _plugin_load_failed or _loading_plugins_pid is not None:
            raise RuntimeError("General plugins incomplete, restart required")
        # A fork may inherit a cached envs.__getattr__. Read the live setting
        # with the same parser as the first load, before any early return.
        allowed = envs.environment_variables["VLLM_PLUGINS"]()
        selection = None if allowed is None else frozenset(allowed) - {""}
        if plugins_loaded and selection != _plugin_selection:
            plugins_loaded = False
            _plugin_load_failed = True
            raise RuntimeError("VLLM_PLUGINS changed, restart in a fresh process")
        if plugins_loaded and _plugins_loaded_pid == pid:
            return
        inherited = plugins_loaded
        _loading_plugins_pid = pid
        plugins_loaded = False
        try:
            if inherited:
                # All other registrations already exist in the child.
                for name, func in _fork_reinitializers.items():
                    _invoke_general_plugin(name, func)
            else:
                _fork_reinitializers.clear()
                plugins = _load_plugins_by_group(
                    DEFAULT_PLUGINS_GROUP, allowed, check_selection=True
                )
                for name, func in plugins.items():
                    _invoke_general_plugin(name, func)
                    if getattr(func, "__vllm_reinit_after_fork__", False) is True:
                        _fork_reinitializers[name] = func
            _plugin_selection = selection
            _plugins_loaded_pid = pid
            plugins_loaded = True
        except BaseException:
            _plugin_load_failed = True
            raise
        finally:
            _loading_plugins_pid = None
    finally:
        lock.release()


def _invoke_general_plugin(name: str, func: Callable[[], Any]) -> None:
    value = _plugin_values.get((DEFAULT_PLUGINS_GROUP, name), "unknown")
    try:
        func()
    except Exception as plugin_error:
        from vllm.plugins.evidence import _emit_host_event

        try:
            _emit_host_event(
                "failed", DEFAULT_PLUGINS_GROUP, name, value, detail="callable"
            )
        except Exception as evidence_error:
            raise plugin_error from evidence_error
        raise
    from vllm.plugins.evidence import _emit_host_event

    _emit_host_event("invoked", DEFAULT_PLUGINS_GROUP, name, value)


def load_endpoint_plugins(
    supported_tasks: "tuple[SupportedTask, ...] | None" = None,
) -> "list[EndpointPlugin]":
    """Discover, gate and instantiate `vllm.endpoint_plugins` entry points.

    Endpoint plugins add HTTP routes to the API server, so they default to
    not loading. Unlike other plugin groups, a plugin here is only
    considered when it is explicitly named in `VLLM_PLUGINS`. This is a
    stricter posture than `load_plugins_by_group` which "load everything unless
    an allowlist says otherwise". This posture is taken to handle potentially
    larger exposed network surface.

    A discovered plugin is loaded only if both hold:
      - it is named in `VLLM_PLUGINS` (enforced by not calling the loader
        at all when `VLLM_PLUGINS` is unset). Note that `VLLM_PLUGINS=""`
        parses to `[""]`, not `None`, so it is treated as a (non strict)
        allowlist that matches no plugin name, not as "unset".
      - its `required_tasks` is `None` or intersects `supported_tasks`.

    Args:
        supported_tasks: Tasks the server supports. `None` means no plugin
            with a non `None` `required_tasks` will be loaded.

    Returns:
        Instantiated plugins that passed gating in discovery order.

    """
    from importlib.metadata import entry_points

    if envs.VLLM_PLUGINS is None:
        discovered = entry_points(group=ENDPOINT_PLUGINS_GROUP)
        if discovered:
            logger.warning(
                "Found endpoint plugin(s) %s but VLLM_PLUGINS is not set. "
                "Endpoint plugins add HTTP routes and must be explicitly "
                "allowlisted via VLLM_PLUGINS to be loaded.",
                [p.name for p in discovered],
            )
        return []

    factories = load_plugins_by_group(ENDPOINT_PLUGINS_GROUP)

    endpoint_plugins: list[EndpointPlugin] = []
    for name, factory in factories.items():
        try:
            plugin = factory()
        except Exception:
            logger.exception("Failed to instantiate endpoint plugin %s", name)
            continue

        required_tasks = plugin.required_tasks
        if required_tasks is not None and (
            supported_tasks is None or not set(required_tasks) & set(supported_tasks)
        ):
            logger.info(
                "Skipping endpoint plugin %s: requires one of tasks %s, "
                "server supports %s",
                name,
                required_tasks,
                supported_tasks,
            )
            continue

        logger.info("Loaded endpoint plugin %s", name)
        endpoint_plugins.append(plugin)

    return endpoint_plugins
