"""
Core Web Vitals capture via JavaScript injection.

Injects PerformanceObserver scripts to capture CLS, LCP, and INP metrics
via Chrome DevTools Protocol's Runtime.evaluate.
"""

import json
import logging
from dataclasses import dataclass
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


# JavaScript to inject for Core Web Vitals observation
INJECT_VITALS_OBSERVER = """
(function() {
    // Initialize storage
    window.__swerl_vitals = {
        cls: 0,
        clsEntries: [],
        lcp: 0,
        lcpElement: null,
        inp: 0,
        inpEntries: [],
        fcp: 0,
        ttfb: 0,
        errors: []
    };

    try {
        // CLS (Cumulative Layout Shift)
        new PerformanceObserver((list) => {
            for (const entry of list.getEntries()) {
                // Only count layout shifts without recent input
                if (!entry.hadRecentInput) {
                    window.__swerl_vitals.cls += entry.value;
                    window.__swerl_vitals.clsEntries.push({
                        value: entry.value,
                        startTime: entry.startTime,
                        sources: entry.sources ? entry.sources.map(s => ({
                            node: s.node ? s.node.nodeName : null,
                            previousRect: s.previousRect,
                            currentRect: s.currentRect
                        })) : []
                    });
                }
            }
        }).observe({type: 'layout-shift', buffered: true});
    } catch (e) {
        window.__swerl_vitals.errors.push('CLS observer failed: ' + e.message);
    }

    try {
        // LCP (Largest Contentful Paint)
        new PerformanceObserver((list) => {
            const entries = list.getEntries();
            if (entries.length > 0) {
                const lastEntry = entries[entries.length - 1];
                window.__swerl_vitals.lcp = lastEntry.startTime;
                window.__swerl_vitals.lcpElement = lastEntry.element ?
                    lastEntry.element.nodeName : null;
            }
        }).observe({type: 'largest-contentful-paint', buffered: true});
    } catch (e) {
        window.__swerl_vitals.errors.push('LCP observer failed: ' + e.message);
    }

    try {
        // INP (Interaction to Next Paint)
        new PerformanceObserver((list) => {
            for (const entry of list.getEntries()) {
                if (entry.interactionId) {
                    const duration = entry.duration;
                    if (duration > window.__swerl_vitals.inp) {
                        window.__swerl_vitals.inp = duration;
                    }
                    window.__swerl_vitals.inpEntries.push({
                        duration: duration,
                        name: entry.name,
                        startTime: entry.startTime
                    });
                }
            }
        }).observe({type: 'event', buffered: true, durationThreshold: 16});
    } catch (e) {
        window.__swerl_vitals.errors.push('INP observer failed: ' + e.message);
    }

    try {
        // FCP (First Contentful Paint)
        new PerformanceObserver((list) => {
            for (const entry of list.getEntries()) {
                if (entry.name === 'first-contentful-paint') {
                    window.__swerl_vitals.fcp = entry.startTime;
                }
            }
        }).observe({type: 'paint', buffered: true});
    } catch (e) {
        window.__swerl_vitals.errors.push('FCP observer failed: ' + e.message);
    }

    // TTFB (Time to First Byte) from Navigation Timing
    try {
        const navEntry = performance.getEntriesByType('navigation')[0];
        if (navEntry) {
            window.__swerl_vitals.ttfb = navEntry.responseStart - navEntry.requestStart;
        }
    } catch (e) {
        window.__swerl_vitals.errors.push('TTFB failed: ' + e.message);
    }

    return 'Web Vitals observers installed';
})();
"""

# JavaScript to retrieve captured metrics
GET_VITALS_SCRIPT = """
JSON.stringify(window.__swerl_vitals || {
    cls: 0, lcp: 0, inp: 0, fcp: 0, ttfb: 0,
    clsEntries: [], inpEntries: [], errors: ['Not initialized']
});
"""


@dataclass
class WebVitals:
    """Core Web Vitals metrics."""
    cls: float = 0.0       # Cumulative Layout Shift (lower is better, <0.1 is good)
    lcp: float = 0.0       # Largest Contentful Paint in ms (<2500 is good)
    inp: float = 0.0       # Interaction to Next Paint in ms (<200 is good)
    fcp: float = 0.0       # First Contentful Paint in ms
    ttfb: float = 0.0      # Time to First Byte in ms
    errors: list = None    # Any observer errors

    def __post_init__(self):
        if self.errors is None:
            self.errors = []

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "WebVitals":
        """Create WebVitals from captured data dict."""
        return cls(
            cls=data.get("cls", 0.0),
            lcp=data.get("lcp", 0.0),
            inp=data.get("inp", 0.0),
            fcp=data.get("fcp", 0.0),
            ttfb=data.get("ttfb", 0.0),
            errors=data.get("errors", []),
        )


async def inject_vitals_observer(cdp_client) -> bool:
    """
    Inject Web Vitals observer script into the page.

    Call this after page navigation but before user interactions.

    Args:
        cdp_client: CDPClient instance

    Returns:
        True if injection succeeded
    """
    try:
        result = await cdp_client.send("Runtime.evaluate", {
            "expression": INJECT_VITALS_OBSERVER,
            "returnByValue": True,
        })
        if result.get("exceptionDetails"):
            logger.error(f"Error injecting vitals observer: {result['exceptionDetails']}")
            return False
        logger.debug("Web Vitals observers installed")
        return True
    except Exception as e:
        logger.error(f"Failed to inject vitals observer: {e}")
        return False


async def get_web_vitals(cdp_client) -> Optional[WebVitals]:
    """
    Retrieve captured Web Vitals metrics.

    Call this after page has loaded and any interactions have occurred.

    Args:
        cdp_client: CDPClient instance

    Returns:
        WebVitals with captured metrics or None on error
    """
    try:
        result = await cdp_client.send("Runtime.evaluate", {
            "expression": GET_VITALS_SCRIPT,
            "returnByValue": True,
        })

        if result.get("exceptionDetails"):
            logger.error(f"Error getting vitals: {result['exceptionDetails']}")
            return None

        value = result.get("result", {}).get("value")
        if not value:
            logger.warning("No vitals data returned")
            return WebVitals()

        data = json.loads(value)
        return WebVitals.from_dict(data)

    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse vitals JSON: {e}")
        return None
    except Exception as e:
        logger.error(f"Failed to get web vitals: {e}")
        return None


async def capture_vitals_after_load(
    cdp_client,
    url: str,
    wait_time: float = 3.0,
    interaction_wait: float = 1.0,
) -> Optional[WebVitals]:
    """
    Navigate to URL and capture Web Vitals.

    Args:
        cdp_client: CDPClient instance
        url: URL to navigate to
        wait_time: Seconds to wait for page load
        interaction_wait: Additional wait for late metrics

    Returns:
        WebVitals with captured metrics
    """
    import asyncio

    # Navigate to page
    await cdp_client.navigate(url, wait_time=wait_time)

    # Inject observers
    await inject_vitals_observer(cdp_client)

    # Wait for any interactions/animations
    await asyncio.sleep(interaction_wait)

    # Capture metrics
    return await get_web_vitals(cdp_client)
