import asyncio
import json
import logging
import os
import sys
import time

# Add project root to path so we can import swe_rl
sys.path.insert(0, os.getcwd())

from swe_rl.browser.cdp_client import CDPClient

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("ChromiumVerify")

OUTPUT_DIR = "output/my_verification_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def save_result(name, data):
    with open(f"{OUTPUT_DIR}/{name}.json", "w") as f:
        json.dump(data, f, indent=2)
    logger.info(f"Saved result: {name}.json")

async def run_verification():
    logger.info("Starting Independent ChromiumRL Verification...")
    
    # 1. Connect
    cdp = CDPClient(ws_url="http://localhost:9224")
    try:
        await cdp.wait_for_ready()
        await cdp.connect()
        logger.info("Connected to WootzApp.")
    except Exception as e:
        logger.error(f"Failed to connect: {e}")
        return

    try:
        # 2. Enable Domain
        logger.info("Enabling ChromiumRL domain...")
        await cdp.chromium_rl_enable()
        
        # 3. Setup Page
        logger.info("Navigating to Wikipedia...")
        await cdp.navigate("https://en.m.wikipedia.org/wiki/Main_Page")
        await asyncio.sleep(2)
        
        # Explicitly re-enable ChromiumRL after navigation
        await cdp.chromium_rl_enable()
        await asyncio.sleep(1) # Give it a moment to ensure all is ready

        # ==========================================
        # VERIFICATION 1: LayoutState & SemanticValidation
        # Goal: Get bounding boxes and layout scores
        # ==========================================
        logger.info("--- Testing Layout & Validation ---")
        
        # We need a frameId for getLayoutTimings
        tree = await cdp.send("Page.getFrameTree")
        frame_id = tree['frameTree']['frame']['id']
        
        # Force a reload to generate CLS data (Semantic Validation)
        await cdp.reload()
        await asyncio.sleep(3)
        
        cls_data = await cdp.chromium_rl_get_cls_attribution()
        save_result("semantic_validation_cls", cls_data)
        
        if cls_data and "entries" in cls_data:
            logger.info("✅ SemanticValidation: RECEIVED (CLS entries found)")
        else:
            logger.warning("❌ SemanticValidation: NO DATA")

        # Get Layout Timings (LayoutState)
        # We force a style change to ensure there is layout data to capture
        await cdp.evaluate("document.body.style.opacity = '0.99'") 
        layout_data = await cdp.chromium_rl_get_layout_timings(frame_id)
        save_result("layout_state", layout_data)
        
        if layout_data and "elements" in layout_data:
             # Check for bounding box
            has_bbox = any("boundingBox" in el for el in layout_data.get("elements", []))
            if has_bbox:
                logger.info("✅ LayoutState: RECEIVED (Bounding boxes found)")
            else:
                logger.warning("❌ LayoutState: Incomplete (No bounding boxes)")
        else:
            logger.warning("❌ LayoutState: NO DATA")

        # ==========================================
        # VERIFICATION 2: CompositeState (GPU Layers)
        # Goal: Get layer tree
        # ==========================================
        logger.info("--- Testing CompositeState ---")
        
        # Scroll to force compositing
        await cdp.evaluate("window.scrollTo(0, 500)")
        await asyncio.sleep(1)
        
        layers_data = await cdp.chromium_rl_get_compositor_layers()
        save_result("composite_state", layers_data)
        
        if layers_data and "layers" in layers_data:
            logger.info(f"✅ CompositeState: RECEIVED ({len(layers_data['layers'])} layers found)")
        else:
            logger.warning("❌ CompositeState: NO DATA")

        # ==========================================
        # VERIFICATION 3: RenderDiff & Interaction
        # Goal: Capture atomic interaction
        # ==========================================
        logger.info("--- Testing RenderDiff & Interaction ---")
        
        # Get body node ID for interaction
        doc = await cdp.send("DOM.getDocument")
        root_id = doc["root"]["nodeId"]
        body_node = await cdp.send("DOM.querySelector", {"nodeId": root_id, "selector": "body"})
        body_id = body_node["nodeId"]
        
        interaction_data = await cdp.send("ChromiumRL.captureInteraction", {
            "interactionType": "tap",
            "targetNodeId": body_id,
            "captureDurationMs": 500
        })
        save_result("interaction_diff", interaction_data)
        
        if interaction_data:
            # Check for specific fields
            has_timings = "layoutTimings" in interaction_data
            has_traces = "touchTraces" in interaction_data
            
            if has_timings and has_traces:
                 logger.info("✅ RenderDiff/Interaction: RECEIVED (Full atomic trace)")
            else:
                 logger.warning("❌ RenderDiff/Interaction: Partial data")
        else:
            logger.warning("❌ RenderDiff/Interaction: NO DATA")

    except Exception as e:
        logger.error(f"Verification Failed: {e}")
        import traceback
        traceback.print_exc()
    finally:
        await cdp.close()
        logger.info("Verification Complete.")

if __name__ == "__main__":
    asyncio.run(run_verification())
