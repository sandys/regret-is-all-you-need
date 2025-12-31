"""Browser automation via CDP for SWE-RL."""

from .cdp_client import CDPClient, CDPConnectionError
from .web_vitals import inject_vitals_observer, get_web_vitals, WebVitals
from .browser_manager import BrowserManager, BrowserType, switch_browser

__all__ = [
    "CDPClient",
    "CDPConnectionError",
    "inject_vitals_observer",
    "get_web_vitals",
    "WebVitals",
    "BrowserManager",
    "BrowserType",
    "switch_browser",
]
