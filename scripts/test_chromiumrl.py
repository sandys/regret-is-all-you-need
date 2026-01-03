#!/usr/bin/env python3
"""Test ChromiumRL custom CDP domain with WootzApp.

This script verifies that WootzApp's ChromiumRL domain is available and working.
ChromiumRL provides low-level browser signals for RL reward computation:

Commands:
- ChromiumRL.enable - Enable tracing with capture flags
- ChromiumRL.disable - Disable tracing
- ChromiumRL.getTouchTraces - Touch event traces with element attribution
- ChromiumRL.getLayoutTimings - Per-element layout performance metrics
- ChromiumRL.getCLSAttribution - CLS attribution data
- ChromiumRL.getCompositorLayers - GPU compositor layer information
- ChromiumRL.captureInteraction - Capture signals during interaction
"""

import asyncio
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from swe_rl.browser.cdp_client import CDPClient
from swe_rl.rewards import (
    ChromiumRLNotAvailableError,
    verify_chromiumrl_available,
    enable_chromiumrl_tracing,
    disable_chromiumrl_tracing,
    collect_all_chromiumrl_signals,
    get_main_frame_id,
    compute_chromiumrl_reward,
    get_chromiumrl_issues,
)

# Standard Chrome CDP domains (for comparison)
STANDARD_CDP_DOMAINS = {
    'Accessibility', 'Animation', 'ApplicationCache', 'Audits', 'BackgroundService',
    'Browser', 'CacheStorage', 'Cast', 'CSS', 'Database', 'Debugger', 'DeviceAccess',
    'DeviceOrientation', 'DOM', 'DOMDebugger', 'DOMSnapshot', 'DOMStorage',
    'Emulation', 'EventBreakpoints', 'Fetch', 'FedCm', 'HeadlessExperimental',
    'HeapProfiler', 'IndexedDB', 'Input', 'Inspector', 'IO', 'LayerTree', 'Log',
    'Media', 'Memory', 'Network', 'Overlay', 'Page', 'Performance',
    'PerformanceTimeline', 'Preload', 'Profiler', 'PWA', 'Runtime', 'Schema',
    'Security', 'ServiceWorker', 'Storage', 'SystemInfo', 'Target', 'Tethering',
    'Tracing', 'WebAudio', 'WebAuthn',
}


async def display_cdp_domains(cdp) -> None:
    """Discover and display available CDP domains."""
    print()
    print("=" * 70)
    print("  WootzApp CDP Domain Discovery")
    print("=" * 70)

    try:
        result = await cdp.send("Schema.getDomains")
        domains = result.get('domains', [])

        standard = [d for d in domains if d.get('name', '') in STANDARD_CDP_DOMAINS]

        print(f"\n  Browser: WootzApp (Chromium-based)")
        print(f"  Total CDP Domains (from Schema): {len(domains)}")
        print(f"  Standard Domains: {len(standard)}")

        # Test ChromiumRL directly (not in Schema.getDomains due to Chromium's hardcoded list)
        chromiumrl_available = False
        chromiumrl_session = None
        try:
            result = await cdp.send("ChromiumRL.enable", {})
            chromiumrl_session = result.get("sessionId", "")
            chromiumrl_available = True
            await cdp.send("ChromiumRL.disable", {})
        except Exception:
            pass

        print()
        print("  " + "-" * 66)
        print("  CHROMIUMRL CUSTOM CDP DOMAIN")
        print("  " + "-" * 66)

        if chromiumrl_available:
            print()
            print("  * ChromiumRL: AVAILABLE")
            print(f"    Session ID: {chromiumrl_session}")
            print("    Commands: enable, disable, getTouchTraces, getLayoutTimings,")
            print("              getCLSAttribution, getCompositorLayers, captureInteraction")
            print("    Events: layoutShiftDetected, touchInteractionCompleted, layerTreeChanged")
            print()
            print("  " + "-" * 66)
            print("  ChromiumRL provides deep browser instrumentation for RL training")
            print("  that is NOT available in standard Chrome/Chromium.")
            print("  (Note: Custom domains don't appear in Schema.getDomains)")
            print("  " + "-" * 66)
        else:
            print()
            print("  * ChromiumRL: NOT AVAILABLE")
            print()
            print("  " + "-" * 66)
            print("  WARNING: This APK does not have ChromiumRL compiled in!")
            print("  SWE-RL requires WootzApp with ChromiumRL domain.")
            print("  " + "-" * 66)

        print()
        print("=" * 70)
        print()

    except Exception as e:
        print(f"  Could not discover CDP domains: {e}")


async def test_chromiumrl_availability(cdp: CDPClient) -> bool:
    """Test if ChromiumRL domain is available."""
    print("\n" + "="*60)
    print("Test 1: ChromiumRL Availability")
    print("="*60)

    try:
        await verify_chromiumrl_available(cdp)
        print("  [PASS] ChromiumRL domain is available")
        return True
    except ChromiumRLNotAvailableError as e:
        print(f"  [FAIL] ChromiumRL not available: {e}")
        return False


async def test_tracing_toggle(cdp: CDPClient) -> bool:
    """Test enabling/disabling ChromiumRL tracing."""
    print("\n" + "="*60)
    print("Test 2: Tracing Toggle")
    print("="*60)

    try:
        session_id = await enable_chromiumrl_tracing(
            cdp,
            capture_touch_traces=True,
            capture_layout_timings=True,
            capture_cls_attribution=True,
            capture_compositor_layers=True,
        )
        print(f"  [PASS] Enabled tracing (session: {session_id})")

        await disable_chromiumrl_tracing(cdp)
        print("  [PASS] Disabled tracing")
        return True
    except Exception as e:
        print(f"  [FAIL] Tracing toggle failed: {e}")
        return False


async def test_signal_collection(cdp: CDPClient) -> bool:
    """Test collecting ChromiumRL signals."""
    print("\n" + "="*60)
    print("Test 3: Signal Collection")
    print("="*60)

    try:
        # Enable tracing
        await enable_chromiumrl_tracing(cdp)

        # Navigate to trigger some signals
        await cdp.navigate("https://example.com/", wait_time=3)

        # Get frame ID
        frame_id = await get_main_frame_id(cdp)
        print(f"  Frame ID: {frame_id}")

        # Collect signals
        signals = await collect_all_chromiumrl_signals(cdp, frame_id)

        # Disable tracing
        await disable_chromiumrl_tracing(cdp)

        print(f"  Collected signals:")
        print(f"    - Touch traces: {len(signals.get('touch_traces', []))} events")
        print(f"    - Layout elements: {len(signals.get('layout_elements', []))} elements")
        print(f"    - CLS entries: {len(signals.get('cls_entries', []))} shifts")
        print(f"    - Total CLS: {signals.get('total_cls', 0):.4f}")
        print(f"    - Compositor layers: {len(signals.get('compositor_layers', []))} layers")
        print(f"    - GPU memory: {signals.get('total_gpu_memory', 0) / (1024*1024):.2f} MB")

        # Check frame metrics
        metrics = signals.get("frame_metrics", {})
        if metrics:
            print(f"  Frame metrics:")
            print(f"    - Total layout time: {metrics.get('totalLayoutTimeMs', 0):.2f}ms")
            print(f"    - Total paint time: {metrics.get('totalPaintTimeMs', 0):.2f}ms")
            print(f"    - LCP: {metrics.get('largestContentfulPaint', 0):.0f}ms")
            print(f"    - FCP: {metrics.get('firstContentfulPaint', 0):.0f}ms")

        # Check issues
        issues = get_chromiumrl_issues(signals)
        if issues:
            print(f"  Issues found:")
            for issue in issues[:5]:
                print(f"    - {issue}")

        print("  [PASS] Signal collection working")
        return True

    except Exception as e:
        print(f"  [FAIL] Signal collection failed: {e}")
        import traceback
        traceback.print_exc()
        return False


async def test_reward_computation(cdp: CDPClient) -> bool:
    """Test computing rewards from ChromiumRL signals."""
    print("\n" + "="*60)
    print("Test 4: Reward Computation")
    print("="*60)

    try:
        # Simulate before/after signals with frame_metrics structure
        before_signals = {
            'frame_metrics': {
                'totalLayoutTimeMs': 75,
                'totalStyleRecalcTimeMs': 25,
                'totalPaintTimeMs': 50,
                'largestContentfulPaint': 2800,
                'firstContentfulPaint': 1500,
            },
            'layout_elements': [
                {'nodeId': 1, 'selectorPath': 'body', 'layoutTimeMs': 50},
                {'nodeId': 2, 'selectorPath': 'div.header', 'layoutTimeMs': 25},
            ],
            'cls_entries': [
                {
                    'score': 0.12,
                    'shiftedElements': [{'selectorPath': 'img.hero', 'scoreContribution': 0.12}],
                    'sources': [{'sourceType': 'image_load', 'description': 'Hero image'}],
                },
            ],
            'total_cls': 0.12,
            'compositor_layers': [
                {'layerId': '1', 'gpuMemoryBytes': 2000000, 'paintCount': 15, 'compositingReasons': ['root']},
                {'layerId': '2', 'gpuMemoryBytes': 500000, 'paintCount': 5, 'compositingReasons': ['transform3D']},
            ],
            'total_gpu_memory': 2500000,
            'touch_traces': [],
        }

        # After fix: faster layout, less CLS, more efficient GPU
        after_signals = {
            'frame_metrics': {
                'totalLayoutTimeMs': 45,
                'totalStyleRecalcTimeMs': 15,
                'totalPaintTimeMs': 30,
                'largestContentfulPaint': 2200,
                'firstContentfulPaint': 1200,
            },
            'layout_elements': [
                {'nodeId': 1, 'selectorPath': 'body', 'layoutTimeMs': 30},
                {'nodeId': 2, 'selectorPath': 'div.header', 'layoutTimeMs': 15},
            ],
            'cls_entries': [
                {
                    'score': 0.03,
                    'shiftedElements': [{'selectorPath': 'img.hero', 'scoreContribution': 0.03}],
                    'sources': [{'sourceType': 'image_load', 'description': 'Hero image (preloaded)'}],
                },
            ],
            'total_cls': 0.03,
            'compositor_layers': [
                {'layerId': '1', 'gpuMemoryBytes': 1500000, 'paintCount': 8, 'compositingReasons': ['root']},
            ],
            'total_gpu_memory': 1500000,
            'touch_traces': [],
        }

        reward = compute_chromiumrl_reward(before_signals, after_signals)

        print(f"  Simulated before/after improvement:")
        print(f"    - Layout timing: {reward.layout_timing:+.3f} (40% faster)")
        print(f"    - CLS attribution: {reward.cls_attribution:+.3f} (75% less shifting)")
        print(f"    - Compositor: {reward.compositor:+.3f} (fewer layers, less memory)")
        print(f"    - Touch fidelity: {reward.touch_fidelity:.3f}")
        print(f"    - TOTAL REWARD: {reward.total:+.3f}")

        if reward.total > 0:
            print("  [PASS] Positive reward for improvement")
            return True
        else:
            print("  [FAIL] Expected positive reward")
            return False

    except Exception as e:
        print(f"  [FAIL] Reward computation failed: {e}")
        import traceback
        traceback.print_exc()
        return False


async def test_live_signals(cdp: CDPClient) -> bool:
    """Test collecting live signals from a real page."""
    print("\n" + "="*60)
    print("Test 5: Live Signal Collection")
    print("="*60)

    try:
        # Enable tracing
        await enable_chromiumrl_tracing(cdp)

        # Navigate to a test page
        await cdp.navigate("https://www.google.com/", wait_time=5)

        # Get frame ID and collect signals
        frame_id = await get_main_frame_id(cdp)
        signals = await collect_all_chromiumrl_signals(cdp, frame_id)

        # Disable tracing (ignore "Not enabled" error if already disabled)
        try:
            await disable_chromiumrl_tracing(cdp)
        except Exception as e:
            if "Not enabled" not in str(e):
                raise

        print(f"  Live signals from google.com:")
        print(f"    - Layout elements: {len(signals.get('layout_elements', []))} elements")
        print(f"    - CLS entries: {len(signals.get('cls_entries', []))} shifts")
        print(f"    - Total CLS: {signals.get('total_cls', 0):.4f}")
        print(f"    - Compositor layers: {len(signals.get('compositor_layers', []))} layers")
        print(f"    - GPU memory: {signals.get('total_gpu_memory', 0) / (1024*1024):.2f} MB")

        # Show frame metrics
        metrics = signals.get("frame_metrics", {})
        if metrics:
            print(f"  Frame metrics:")
            print(f"    - Total layout: {metrics.get('totalLayoutTimeMs', 0):.2f}ms")
            print(f"    - LCP: {metrics.get('largestContentfulPaint', 0):.0f}ms")
            print(f"    - TBT: {metrics.get('totalBlockingTime', 0):.0f}ms")

        # Show some layout elements
        elements = signals.get('layout_elements', [])
        if elements:
            print(f"  Top layout elements by time:")
            sorted_elements = sorted(elements, key=lambda x: x.get('layoutTimeMs', 0), reverse=True)
            for elem in sorted_elements[:3]:
                selector = elem.get('selectorPath', elem.get('tagName', 'unknown'))
                time_ms = elem.get('layoutTimeMs', 0)
                print(f"    - {selector}: {time_ms:.1f}ms")

        print("  [PASS] Live signal collection working")
        return True

    except Exception as e:
        print(f"  [FAIL] Live signal collection failed: {e}")
        import traceback
        traceback.print_exc()
        return False


async def main():
    print("="*60)
    print("ChromiumRL Custom CDP Domain Test")
    print("="*60)
    print("\nThis test verifies WootzApp's ChromiumRL domain for RL rewards.")
    print("ChromiumRL provides low-level browser signals not available in standard Chrome.")
    print("\nExpected commands:")
    print("  - ChromiumRL.enable(captureTouchTraces, captureLayoutTimings, ...)")
    print("  - ChromiumRL.disable()")
    print("  - ChromiumRL.getTouchTraces(rootNodeId?, startTime?, endTime?)")
    print("  - ChromiumRL.getLayoutTimings(frameId, thresholdMs?, includeZeroTime?)")
    print("  - ChromiumRL.getCLSAttribution(minShiftScore?)")
    print("  - ChromiumRL.getCompositorLayers(includePaintInfo?, includeTransforms?)")
    print("  - ChromiumRL.captureInteraction(interactionType, targetNodeId, captureDurationMs?)")

    cdp = CDPClient(ws_url="http://localhost:9224")

    try:
        print("\nConnecting to CDP bridge...")
        await cdp.wait_for_ready(timeout=30)
        await cdp.connect()
        await cdp.set_desktop_mode(width=1280, height=720)
        print("CDP connected to WootzApp")

        # Discover and display available CDP domains
        await display_cdp_domains(cdp)

        # Run tests
        results = []
        results.append(("Availability", await test_chromiumrl_availability(cdp)))

        # Only continue if ChromiumRL is available
        if results[0][1]:
            results.append(("Tracing Toggle", await test_tracing_toggle(cdp)))
            results.append(("Signal Collection", await test_signal_collection(cdp)))
            results.append(("Reward Computation", await test_reward_computation(cdp)))
            results.append(("Live Signals", await test_live_signals(cdp)))

        # Summary
        print("\n" + "="*60)
        print("SUMMARY")
        print("="*60)
        passed = sum(1 for _, ok in results if ok)
        total = len(results)
        for name, ok in results:
            status = "PASS" if ok else "FAIL"
            print(f"  {name}: [{status}]")
        print(f"\nTotal: {passed}/{total} tests passed")

        if passed == total:
            print("\nChromiumRL integration is READY for reward computation!")
        else:
            print("\nChromiumRL integration needs attention.")
            if not results[0][1]:
                print("  -> Ensure WootzApp APK has ChromiumRL domain compiled in")
                print("  -> Current APK location: android_world/docker_setup/apks/WootzApp-x86_64.apk")

    except Exception as e:
        print(f"\nFATAL: Could not connect to CDP: {e}")
        print("  -> Ensure android-world container is running")
        print("  -> Ensure WootzApp is started with CDP enabled")

    finally:
        await cdp.close()


if __name__ == "__main__":
    asyncio.run(main())
