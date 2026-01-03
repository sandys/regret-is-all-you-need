#!/usr/bin/env python3
"""Test SWE-RL visual rewards with WootzApp browser.

WootzApp requires special network bridging:
- socat: container localhost:3001 -> task container IP:3000
- adb reverse: emulator localhost:3000 -> container localhost:3001
"""

import asyncio
import base64
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import docker
from swe_rl.browser.cdp_client import CDPClient
from swe_rl.rewards import compute_screenshot_similarity
from swe_rl.utils.docker_labels import get_task_container_labels
from swe_rl.utils.session import get_session_id, get_session_output_dir

TASKS_DIR = Path(__file__).parent / "test_tasks"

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
        custom = [d for d in domains if d.get('name', '') not in STANDARD_CDP_DOMAINS]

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


def cleanup_test_containers(client: docker.DockerClient):
    """Remove orphaned test containers created by previous runs."""
    patterns = ["-gold-", "-buggy-", "-fixed-"]
    for container in client.containers.list(all=True):
        if any(p in container.name for p in patterns):
            try:
                container.remove(force=True)
                print(f"  Cleaned up: {container.name}")
            except Exception:
                pass


def get_container_ip(container) -> str:
    """Get container IP address on Docker network."""
    container.reload()
    networks = container.attrs.get("NetworkSettings", {}).get("Networks", {})
    for net in networks.values():
        ip = net.get("IPAddress")
        if ip:
            return ip
    return ""


def setup_bridge(container_ip: str, android_container: str = "android-world"):
    """Set up socat bridge and adb reverse for WootzApp to reach task container."""
    # Kill existing socat on port 3001
    subprocess.run(
        ["docker", "exec", android_container, "pkill", "-f", "TCP-LISTEN:3001"],
        capture_output=True
    )
    time.sleep(0.5)
    
    # Start socat bridge: container localhost:3001 -> task container
    subprocess.run(
        ["docker", "exec", "-d", android_container, 
         "socat", f"TCP-LISTEN:3001,bind=127.0.0.1,reuseaddr,fork", f"TCP:{container_ip}:3000"],
        capture_output=True
    )
    time.sleep(1)
    
    # Setup adb reverse: emulator localhost:3000 -> container localhost:3001
    subprocess.run(
        ["docker", "exec", android_container, "adb", "reverse", "tcp:3000", "tcp:3001"],
        capture_output=True
    )
    print(f"  Bridge: emulator:3000 -> container:3001 -> {container_ip}:3000")


async def wait_for_server(container_ip: str, timeout: float = 30.0, android_container: str = "android-world") -> bool:
    """Wait for task server to be ready (checked from android container)."""
    start = time.time()
    while (time.time() - start) < timeout:
        result = subprocess.run(
            ["docker", "exec", android_container, "curl", "-s", f"http://{container_ip}:3000/"],
            capture_output=True, text=True
        )
        if result.returncode == 0 and "<!DOCTYPE" in result.stdout:
            return True
        await asyncio.sleep(1)
    return False


async def test_task(client: docker.DockerClient, cdp: CDPClient, task_name: str, task_dir: Path) -> dict:
    """Test a single task with WootzApp."""
    print(f"\n{'='*60}")
    print(f"Testing: {task_name}")
    print(f"{'='*60}")
    
    results = {"task": task_name, "success": False}
    
    try:
        # Build images
        buggy_tag = f"swe-test:{task_name}-buggy"
        gold_tag = f"swe-test:{task_name}-gold"
        
        print("Building images...")
        client.images.build(path=str(task_dir), dockerfile="Dockerfile", tag=buggy_tag, rm=True)
        client.images.build(path=str(task_dir), dockerfile="Dockerfile.gold", tag=gold_tag, rm=True)
        
        # === GOLD ===
        print("Starting GOLD container...")
        gold_container = client.containers.run(
            gold_tag,
            name=f"{task_name}-gold-{int(time.time())}",
            detach=True,
            network="swe-rl-net",
            labels=get_task_container_labels("gold"),
        )
        await asyncio.sleep(2)
        
        gold_ip = get_container_ip(gold_container)
        if not await wait_for_server(gold_ip):
            raise RuntimeError("Gold server not ready")
        
        setup_bridge(gold_ip)
        await cdp.navigate("http://localhost:3000/", wait_time=3)
        gold_screenshot = await cdp.capture_screenshot()
        print(f"  Captured GOLD screenshot")
        
        gold_container.stop()
        gold_container.remove()
        
        # === BUGGY ===
        print("Starting BUGGY container...")
        buggy_container = client.containers.run(
            buggy_tag,
            name=f"{task_name}-buggy-{int(time.time())}",
            detach=True,
            network="swe-rl-net",
            labels=get_task_container_labels("buggy"),
        )
        await asyncio.sleep(2)
        
        buggy_ip = get_container_ip(buggy_container)
        if not await wait_for_server(buggy_ip):
            raise RuntimeError("Buggy server not ready")
        
        setup_bridge(buggy_ip)
        await cdp.navigate("http://localhost:3000/", wait_time=3)
        buggy_screenshot = await cdp.capture_screenshot()
        print(f"  Captured BUGGY screenshot")
        
        buggy_container.stop()
        buggy_container.remove()
        
        # === FIXED (using gold again to simulate fix) ===
        print("Starting FIXED container...")
        fixed_container = client.containers.run(
            gold_tag,
            name=f"{task_name}-fixed-{int(time.time())}",
            detach=True,
            network="swe-rl-net",
            labels=get_task_container_labels("fixed"),
        )
        await asyncio.sleep(2)
        
        fixed_ip = get_container_ip(fixed_container)
        if not await wait_for_server(fixed_ip):
            raise RuntimeError("Fixed server not ready")
        
        setup_bridge(fixed_ip)
        await cdp.navigate("http://localhost:3000/", wait_time=3)
        fixed_screenshot = await cdp.capture_screenshot()
        print(f"  Captured FIXED screenshot")
        
        fixed_container.stop()
        fixed_container.remove()
        
        # Compute rewards
        buggy_reward = compute_screenshot_similarity(gold_screenshot, buggy_screenshot)
        fixed_reward = compute_screenshot_similarity(gold_screenshot, fixed_screenshot)
        
        results["buggy_visual"] = buggy_reward
        results["fixed_visual"] = fixed_reward
        results["improvement"] = fixed_reward - buggy_reward
        results["success"] = fixed_reward > buggy_reward
        
        print(f"\nResults:")
        print(f"  Buggy vs Gold: {buggy_reward:.4f}")
        print(f"  Fixed vs Gold: {fixed_reward:.4f}")
        print(f"  Improvement:   {results['improvement']:+.4f}")
        print(f"  Status: {'PASS' if results['success'] else 'FAIL'}")
        
        # Save screenshots (session-scoped to prevent conflicts)
        output_dir = get_session_output_dir("output", "wootzapp_tests")
        (output_dir / f"{task_name}_gold.png").write_bytes(base64.b64decode(gold_screenshot))
        (output_dir / f"{task_name}_buggy.png").write_bytes(base64.b64decode(buggy_screenshot))
        (output_dir / f"{task_name}_fixed.png").write_bytes(base64.b64decode(fixed_screenshot))
        
    except Exception as e:
        print(f"ERROR: {e}")
        results["error"] = str(e)
    
    return results


async def main():
    session_id = get_session_id()
    print("="*60)
    print("WootzApp Visual Reward Test")
    print(f"Session: {session_id}")
    print("="*60)

    client = docker.from_env()
    cdp = CDPClient(ws_url="http://localhost:9224")

    # Cleanup any orphaned test containers from previous runs
    print("\nCleaning up orphaned containers...")
    cleanup_test_containers(client)

    # CDP is managed by cdp-bridge s6 service in the android-world container.
    # Just wait for it to be ready - don't reconfigure the browser.
    print("\nWaiting for CDP bridge (managed by android-world container)...")
    
    try:
        await cdp.wait_for_ready(timeout=30)
        await cdp.connect()
        await cdp.set_desktop_mode(width=1280, height=720)
        print("CDP connected to WootzApp")

        # Discover and display available CDP domains
        await display_cdp_domains(cdp)

        # Test tasks
        tasks = [
            {"name": "real_task1", "dir": TASKS_DIR / "real_task1"},
            {"name": "real_task2", "dir": TASKS_DIR / "real_task2"},
            {"name": "real_task3", "dir": TASKS_DIR / "real_task3"},
        ]
        
        all_results = []
        for task in tasks:
            if task["dir"].exists():
                result = await test_task(client, cdp, task["name"], task["dir"])
                all_results.append(result)
        
        # Summary
        print("\n" + "="*60)
        print("SUMMARY")
        print("="*60)
        success_count = sum(1 for r in all_results if r.get("success"))
        for r in all_results:
            status = "PASS" if r.get("success") else "FAIL"
            imp = r.get("improvement", 0)
            print(f"{r['task']}: {imp:+.4f} ({status})")
        print(f"\nTotal: {success_count}/{len(all_results)} passed")
        
        # Save results (session-scoped)
        output_dir = get_session_output_dir("output", "wootzapp_tests")
        with open(output_dir / "results.json", "w") as f:
            json.dump(all_results, f, indent=2)

        print(f"\nResults saved to: {output_dir}/")

    finally:
        await cdp.close()
        # Final cleanup
        print("\nFinal cleanup...")
        cleanup_test_containers(client)


if __name__ == "__main__":
    asyncio.run(main())
