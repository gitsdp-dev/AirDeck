"""Plugin interface and manager for AirDeck output adapters."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Dict

from airdeck.core.types import EngineOutput, Mode

if TYPE_CHECKING:
    from airdeck.config import AirDeckConfig

logger = logging.getLogger(__name__)


class OutputAdapter(ABC):
    """Common interface for all mode output adapters (Desktop, Blender, FreeCAD, Media, etc.)."""

    mode: Mode

    @abstractmethod
    def handle(self, output: EngineOutput) -> None:
        """Process EngineOutput events for the current frame."""

    @abstractmethod
    def release_all(self) -> None:
        """Failsafe: immediately release any held mouse buttons or modifier keys."""

    def update_config(self, cfg: "AirDeckConfig") -> None:
        """Optional hook to propagate live config updates to an adapter."""
        pass

    def close(self) -> None:
        self.release_all()


class AdapterManager:
    """Routes EngineOutput to the active OutputAdapter based on current Mode."""

    def __init__(self, adapters: Dict[Mode, OutputAdapter], active_mode: Mode = Mode.DESKTOP) -> None:
        self._adapters = adapters
        self._active_mode = active_mode

    @property
    def active_mode(self) -> Mode:
        return self._active_mode

    def set_mode(self, mode: Mode) -> None:
        if mode == self._active_mode:
            return
        self.release_all()
        self._active_mode = mode
        logger.info("Switched output adapter mode to %s", mode.value)

    def dispatch(self, output: EngineOutput) -> None:
        adapter = self._adapters.get(self._active_mode)
        if adapter is not None:
            adapter.handle(output)

    def update_config(self, cfg: "AirDeckConfig") -> None:
        for adapter in self._adapters.values():
            try:
                adapter.update_config(cfg)
            except Exception as exc:
                logger.warning("Failed to update config for adapter %s: %s", adapter, exc)

    def release_all(self) -> None:
        for adapter in self._adapters.values():
            try:
                adapter.release_all()
            except Exception as exc:
                logger.warning("Failed to release adapter %s: %s", adapter, exc)

    def close(self) -> None:
        for adapter in self._adapters.values():
            try:
                adapter.close()
            except Exception:
                pass
