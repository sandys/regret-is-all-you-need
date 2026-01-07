#!/usr/bin/env python3
"""
Comprehensive Test Script for ChromiumRL Experimental Domain.
Tests all commands:
- getTouchTraces (via interaction)
- getLayoutTimings (via forced reflow)
- getCLSAttribution (via reload)
- getCompositorLayers (via scrolling)
- captureInteraction (via complex interaction)

Prints FULL JSON response for verification.
"""

import asyncio
import json
import logging
import os
import sys
from datetime import datetime

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from swe_rl.browser.cdp_client import CDPClient

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("ChromiumRL-FullTest")

def save_json(folder: str, title: str, data: dict):
    filename = f"{title}.txt"
    filepath = os.path.join(folder, filename)
    with open(filepath, "w") as f:
        f.write(json.dumps(data, indent=2))
    print(f"Saved {title} response to {filepath}")

async def test_full_suite():
    print("=" * 60)
    print("ChromiumRL Full Suite Test")
    print("=" * 60)

    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join("output", f"chromium_rl_responses_{timestamp}")
    os.makedirs(output_dir, exist_ok=True)
    print(f"Output directory created: {output_dir}")

    cdp = CDPClient(ws_url="http://localhost:9224")

    try:
        await cdp.wait_for_ready()
        await cdp.connect()
        print("[OK] Connected to WootzApp")

        # 1. Enable ChromiumRL
        print("\n[1] Enabling ChromiumRL domain...")
        session_id = await cdp.chromium_rl_enable(
            capture_touch_traces=True,
            capture_layout_timings=True,
            capture_cls_attribution=True,
            capture_compositor_layers=True
        )
        print(f"    Session ID: {session_id}")

        # ---------------------------------------------------------
        # Test 1: getCLSAttribution (Requires Navigation/Loading)
        # ---------------------------------------------------------
        print("\n[2] Testing getCLSAttribution (via Page Navigation)...")

        # Navigate to a page that's more likely to have layout shifts
        # Or create a test page with intentional shifts
        await cdp.navigate("https://en.m.wikipedia.org/wiki/Main_Page")
        await asyncio.sleep(3)  # Wait for initial load

        # Force some layout shifts to test
        print("    Forcing layout shifts via JS...")
        await cdp.evaluate("""
            // Create elements that will cause layout shifts
            const div = document.createElement('div');
            div.style.width = '100px';
            div.style.height = '100px';
            div.style.background = 'red';
            document.body.appendChild(div);

            // Force a layout shift by changing dimensions
            setTimeout(() => {
                div.style.width = '200px';
                div.style.height = '200px';
            }, 100);

            // Another shift
            setTimeout(() => {
                div.style.marginTop = '50px';
            }, 200);
        """)

        await asyncio.sleep(1)  # Wait for shifts to be captured

        # Reload to capture loading metrics
        await cdp.reload()
        await asyncio.sleep(3)  # Wait for shifts during reload

        # Force more shifts after reload
        await cdp.evaluate("""
            const div = document.createElement('div');
            div.style.width = '50px';
            div.style.height = '50px';
            div.style.background = 'blue';
            document.body.appendChild(div);
            setTimeout(() => {
                div.style.width = '150px';
                div.style.height = '150px';
            }, 100);
        """)
        await asyncio.sleep(1)

        cls_data = await cdp.chromium_rl_get_cls_attribution()
        save_json(output_dir, "1_getCLSAttribution", cls_data)
        print(f"    CLS entries: {len(cls_data.get('entries', []))}")
        print(f"    Total CLS: {cls_data.get('totalCLS', 0)}")

        # ---------------------------------------------------------
        # Test 2: getLayoutTimings (Requires Forced Reflow)
        # ---------------------------------------------------------
        print("\n[3] Testing getLayoutTimings (via Forced Reflow)...")
        # Get frame ID
        tree = await cdp.send("Page.getFrameTree")
        frame_id = tree['frameTree']['frame']['id']

        # Force a massive layout change
        print("    Forcing layout reflow via JS...")
        await cdp.evaluate("""
            document.body.style.width = '50%';
            document.body.offsetHeight; // Force sync layout
            document.body.style.width = '100%';
        """)

        layout_data = await cdp.chromium_rl_get_layout_timings(frame_id)
        save_json(output_dir, "2_getLayoutTimings", layout_data)

        # ---------------------------------------------------------
        # Test 3: getTouchTraces (Requires Interaction)
        # ---------------------------------------------------------
        print("\n[4] Testing getTouchTraces (via Synthetic Touch)...")
        await cdp.send("Input.dispatchTouchEvent", {
            "type": "touchStart",
            "touchPoints": [{"x": 100, "y": 100}]
        })
        await asyncio.sleep(0.05)
        await cdp.send("Input.dispatchTouchEvent", {
            "type": "touchEnd",
            "touchPoints": []
        })
        await asyncio.sleep(0.5)

        touch_data = await cdp.chromium_rl_get_touch_traces()
        save_json(output_dir, "3_getTouchTraces", touch_data)

        # ---------------------------------------------------------
        # Test 4: getCompositorLayers (Requires Scrolling/Compositing)
        # ---------------------------------------------------------
        print("\n[5] Testing getCompositorLayers (via Scrolling)...")
        # Scroll down to force layer creation/update
        await cdp.evaluate("window.scrollTo(0, 500)")
        await asyncio.sleep(1)

        layer_data = await cdp.chromium_rl_get_compositor_layers()
        save_json(output_dir, "4_getCompositorLayers", layer_data)

        # ---------------------------------------------------------
        # Test 5: captureInteraction (Atomic Command)
        # ---------------------------------------------------------
        print("\n[6] Testing captureInteraction (Atomic)...")
        # This command performs an interaction AND returns all signals at once
        # Need to find a valid node to target
        doc = await cdp.send("DOM.getDocument")
        root_id = doc["root"]["nodeId"]
        # Try to find the search button or logo
        node = await cdp.send("DOM.querySelector", {
            "nodeId": root_id,
            "selector": "body"
        })
        body_id = node["nodeId"]

        print(f"    Capturing 'tap' interaction on Body (NodeId: {body_id})...")
        interaction_data = await cdp.send("ChromiumRL.captureInteraction", {
            "interactionType": "tap",
            "targetNodeId": body_id,
            "captureDurationMs": 1000
        })
        save_json(output_dir, "5_captureInteraction", interaction_data)

    except Exception as e:
        print(f"\n[ERROR] Test failed: {e}")
        import traceback
        traceback.print_exc()

    finally:
        await cdp.close()

if __name__ == "__main__":
    asyncio.run(test_full_suite())
