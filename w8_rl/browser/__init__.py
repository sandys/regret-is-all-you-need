"""Browser automation via CDP for W8-RL."""

from .cdp_client import CDPClient, CDPConnectionError
from .cdp_pool import CDPPool, CDPPoolBase, PooledContext, get_or_create_cdp_pool
from .emulator_pool import EmulatorPool, EmulatorPoolBase, EmulatorSlot, get_or_create_emulator_pool
from .web_vitals import inject_vitals_observer, get_web_vitals, WebVitals

__all__ = [
    "CDPClient",
    "CDPConnectionError",
    "CDPPool",
    "CDPPoolBase",
    "PooledContext",
    "get_or_create_cdp_pool",
    "EmulatorPool",
    "EmulatorPoolBase",
    "EmulatorSlot",
    "get_or_create_emulator_pool",
    "inject_vitals_observer",
    "get_web_vitals",
    "WebVitals",
]
