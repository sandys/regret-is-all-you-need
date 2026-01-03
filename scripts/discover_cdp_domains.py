#!/usr/bin/env python3
"""
Discover and document CDP domains available in the connected browser.

Uses Schema.getDomains to query the browser's protocol schema directly.
This is useful for:
- Verifying custom domains like ChromiumRL are compiled in
- Discovering available commands and events
- Generating documentation from the live browser

IMPORTANT: Schema.getDomains returns a hardcoded list from Chromium's
schema_handler.cc, NOT the actual available domains. Custom domains like
ChromiumRL must be tested by calling their methods directly (e.g., ChromiumRL.enable).

Usage:
    python scripts/discover_cdp_domains.py
    python scripts/discover_cdp_domains.py --domain ChromiumRL
    python scripts/discover_cdp_domains.py --list
"""

import argparse
import asyncio
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from swe_rl.browser.cdp_client import CDPClient


async def discover_domains(cdp: CDPClient) -> list:
    """Query all available domains from the browser."""
    result = await cdp.send("Schema.getDomains")
    return result.get('domains', [])


async def test_chromiumrl_available(cdp: CDPClient) -> tuple:
    """
    Test if ChromiumRL domain is available by calling ChromiumRL.enable directly.

    Schema.getDomains returns a hardcoded list from Chromium's schema_handler.cc,
    NOT the actual available domains. Custom domains like ChromiumRL must be
    tested by calling their methods directly.

    Returns:
        tuple: (available: bool, session_id: str or None)
    """
    try:
        result = await cdp.send("ChromiumRL.enable", {})
        session_id = result.get("sessionId", "")
        await cdp.send("ChromiumRL.disable", {})
        return True, session_id
    except Exception:
        return False, None


def print_domain_details(domain: dict):
    """Print detailed information about a domain."""
    name = domain.get('name', 'Unknown')
    print(f"\n{'='*70}")
    print(f"Domain: {name}")
    print(f"{'='*70}")

    if domain.get('experimental'):
        print("Status: EXPERIMENTAL")
    if domain.get('deprecated'):
        print("Status: DEPRECATED")
    if domain.get('dependencies'):
        print(f"Dependencies: {', '.join(domain['dependencies'])}")

    # Commands
    commands = domain.get('commands', [])
    if commands:
        print(f"\nCommands ({len(commands)}):")
        for cmd in commands:
            cmd_name = cmd.get('name', '')
            params = cmd.get('parameters', [])
            returns = cmd.get('returns', [])

            param_str = ', '.join(
                f"{p.get('name')}: {p.get('type', p.get('$ref', '?'))}"
                + (" (optional)" if p.get('optional') else "")
                for p in params
            )
            return_str = ', '.join(
                f"{r.get('name')}: {r.get('type', r.get('$ref', '?'))}"
                for r in returns
            )

            print(f"  {name}.{cmd_name}({param_str})")
            if return_str:
                print(f"    -> {return_str}")
            if cmd.get('description'):
                print(f"    # {cmd['description'][:80]}")

    # Events
    events = domain.get('events', [])
    if events:
        print(f"\nEvents ({len(events)}):")
        for evt in events:
            evt_name = evt.get('name', '')
            params = evt.get('parameters', [])
            param_str = ', '.join(p.get('name', '') for p in params)
            print(f"  {name}.{evt_name}({param_str})")

    # Types
    types = domain.get('types', [])
    if types:
        print(f"\nTypes ({len(types)}):")
        for t in types:
            type_id = t.get('id', '')
            type_type = t.get('type', 'object')
            print(f"  {type_id}: {type_type}")
            if t.get('enum'):
                print(f"    enum: {', '.join(t['enum'][:5])}{'...' if len(t.get('enum', [])) > 5 else ''}")


async def main():
    parser = argparse.ArgumentParser(description='Discover CDP domains from connected browser')
    parser.add_argument('--domain', '-d', help='Show details for specific domain')
    parser.add_argument('--list', '-l', action='store_true', help='List all domain names only')
    parser.add_argument('--json', '-j', action='store_true', help='Output as JSON')
    parser.add_argument('--custom', '-c', action='store_true', help='Show only non-standard domains')
    args = parser.parse_args()

    # Standard Chrome CDP domains (as of Chrome 127)
    STANDARD_DOMAINS = {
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

    cdp = CDPClient(ws_url="http://localhost:9224")

    try:
        print("Connecting to CDP...")
        await cdp.wait_for_ready(timeout=10)
        await cdp.connect()

        domains = await discover_domains(cdp)
        print(f"Found {len(domains)} domains from Schema.getDomains\n")

        # Test ChromiumRL directly (not in Schema.getDomains due to Chromium's hardcoded list)
        chromiumrl_available, chromiumrl_session = await test_chromiumrl_available(cdp)

        if args.json:
            if args.domain:
                for d in domains:
                    if d.get('name') == args.domain:
                        print(json.dumps(d, indent=2))
                        break
            else:
                print(json.dumps(domains, indent=2))
            return

        if args.domain:
            # Handle ChromiumRL specially (not in Schema.getDomains)
            if args.domain == "ChromiumRL":
                if chromiumrl_available:
                    print(f"\n{'='*70}")
                    print(f"Domain: ChromiumRL")
                    print(f"{'='*70}")
                    print(f"Status: AVAILABLE (session: {chromiumrl_session})")
                    print("\nNote: ChromiumRL is a custom WootzApp domain that does not appear")
                    print("      in Schema.getDomains (Chromium returns a hardcoded list).")
                    print("\nCommands:")
                    print("  ChromiumRL.enable(captureTouchTraces, captureLayoutTimings,")
                    print("                    captureCLSAttribution, captureCompositorLayers)")
                    print("  ChromiumRL.disable()")
                    print("  ChromiumRL.getTouchTraces(rootNodeId?, startTime?, endTime?)")
                    print("  ChromiumRL.getLayoutTimings(frameId, thresholdMs?, includeZeroTime?)")
                    print("  ChromiumRL.getCLSAttribution(minShiftScore?)")
                    print("  ChromiumRL.getCompositorLayers(includePaintInfo?, includeTransforms?)")
                    print("  ChromiumRL.captureInteraction(interactionType, targetNodeId, captureDurationMs?)")
                    print("\nEvents:")
                    print("  ChromiumRL.layoutShiftDetected")
                    print("  ChromiumRL.touchInteractionCompleted")
                    print("  ChromiumRL.layerTreeChanged")
                else:
                    print(f"\n{'='*70}")
                    print(f"Domain: ChromiumRL")
                    print(f"{'='*70}")
                    print(f"Status: NOT AVAILABLE")
                    print("\nThis browser does not have the ChromiumRL domain compiled in.")
                    print("ChromiumRL requires WootzApp with the custom CDP domain.")
                return

            # Show specific domain from Schema.getDomains
            found = False
            for d in domains:
                if d.get('name') == args.domain:
                    print_domain_details(d)
                    found = True
                    break
            if not found:
                print(f"Domain '{args.domain}' not found in Schema.getDomains!")
                if args.domain == "ChromiumRL":
                    print("\nNote: ChromiumRL must be tested directly, use --domain ChromiumRL")
                else:
                    print(f"\nAvailable domains: {', '.join(d.get('name', '') for d in domains)}")
            return

        if args.list:
            # Just list names
            for d in sorted(domains, key=lambda x: x.get('name', '')):
                name = d.get('name', '')
                marker = " *" if name not in STANDARD_DOMAINS else ""
                print(f"  {name}{marker}")

            # Show ChromiumRL (tested directly, not in Schema.getDomains)
            if chromiumrl_available:
                print(f"  ChromiumRL * (tested directly)")

            print(f"\n* = non-standard (custom) domain")
            if chromiumrl_available:
                print("Note: ChromiumRL doesn't appear in Schema.getDomains, tested via ChromiumRL.enable")
            return

        if args.custom:
            # Show only custom domains
            custom = [d for d in domains if d.get('name') not in STANDARD_DOMAINS]
            if custom:
                print("Custom (non-standard) domains from Schema.getDomains:")
                for d in custom:
                    print_domain_details(d)

            # Show ChromiumRL (tested directly)
            if chromiumrl_available:
                print(f"\n{'='*70}")
                print("CHROMIUMRL CUSTOM CDP DOMAIN")
                print(f"{'='*70}")
                print(f"\n  * ChromiumRL: AVAILABLE (session: {chromiumrl_session})")
                print("    Commands: enable, disable, getTouchTraces, getLayoutTimings,")
                print("              getCLSAttribution, getCompositorLayers, captureInteraction")
                print("    Events: layoutShiftDetected, touchInteractionCompleted, layerTreeChanged")
                print("\n    Note: ChromiumRL doesn't appear in Schema.getDomains")
                print("          (Chromium returns a hardcoded list from schema_handler.cc)")

            if not custom and not chromiumrl_available:
                print("No custom domains found - only standard Chrome CDP domains present.")
                print("\nTo add custom domains like ChromiumRL, you need to:")
                print("  1. Add domain definition to browser_protocol.pdl")
                print("  2. Implement the domain handlers in Chromium source")
                print("  3. Build and deploy the custom browser")
            return

        # Default: summary + highlight custom domains
        print("Available CDP domains (from Schema.getDomains):")
        print("-" * 40)

        custom_domains = []
        for d in sorted(domains, key=lambda x: x.get('name', '')):
            name = d.get('name', '')
            is_custom = name not in STANDARD_DOMAINS
            marker = " [CUSTOM]" if is_custom else ""
            print(f"  {name}{marker}")
            if is_custom:
                custom_domains.append(d)

        if custom_domains:
            print(f"\n{'='*70}")
            print("CUSTOM DOMAINS FROM SCHEMA")
            print(f"{'='*70}")
            for d in custom_domains:
                print_domain_details(d)

        # Always show ChromiumRL status (tested directly)
        print()
        print("-" * 70)
        print("CHROMIUMRL CUSTOM CDP DOMAIN")
        print("-" * 70)

        if chromiumrl_available:
            print()
            print("  * ChromiumRL: AVAILABLE")
            print(f"    Session ID: {chromiumrl_session}")
            print("    Commands: enable, disable, getTouchTraces, getLayoutTimings,")
            print("              getCLSAttribution, getCompositorLayers, captureInteraction")
            print("    Events: layoutShiftDetected, touchInteractionCompleted, layerTreeChanged")
            print()
            print("-" * 70)
            print("ChromiumRL provides deep browser instrumentation for RL training")
            print("that is NOT available in standard Chrome/Chromium.")
            print("(Note: Custom domains don't appear in Schema.getDomains)")
            print("-" * 70)
        else:
            print()
            print("  * ChromiumRL: NOT AVAILABLE")
            print()
            print("-" * 70)
            print("WARNING: This browser does not have ChromiumRL compiled in!")
            print("SWE-RL requires WootzApp with ChromiumRL domain.")
            print("-" * 70)

    except Exception as e:
        print(f"Error: {e}")
        raise
    finally:
        await cdp.close()


if __name__ == "__main__":
    asyncio.run(main())
