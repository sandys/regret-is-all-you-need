"""
Typer CLI for NodeManager.

This CLI calls the local NodeManager FastAPI endpoint.
Usage: python -m swe_rl.nodemanager.cli [command]
"""

import json
import sys
from typing import Optional

import httpx
import typer
from rich.console import Console
from rich.table import Table

from swe_rl.nodemanager.config import config

app = typer.Typer(
    name="nodemanager",
    help="CLI for NodeManager - Docker capacity manager for Ray workers",
)
console = Console()

# Subcommands
workers_app = typer.Typer(help="Manage workers")
app.add_typer(workers_app, name="workers")


def get_base_url() -> str:
    """Get NodeManager API base URL."""
    return f"http://{config.host}:{config.port}"


def api_call(method: str, path: str, **kwargs) -> dict:
    """Make API call to NodeManager."""
    url = f"{get_base_url()}{path}"
    try:
        with httpx.Client(timeout=30.0) as client:
            response = client.request(method, url, **kwargs)
            response.raise_for_status()
            return response.json()
    except httpx.ConnectError:
        console.print(f"[red]Error: Cannot connect to NodeManager at {get_base_url()}[/red]")
        console.print("Make sure the daemon is running: python -m swe_rl.nodemanager.api")
        sys.exit(1)
    except httpx.HTTPStatusError as e:
        console.print(f"[red]Error: {e.response.status_code} - {e.response.text}[/red]")
        sys.exit(1)


@app.command()
def health():
    """Check NodeManager health status."""
    data = api_call("GET", "/health")

    table = Table(title="NodeManager Health")
    table.add_column("Property", style="cyan")
    table.add_column("Value", style="green")

    table.add_row("Healthy", "✓" if data["healthy"] else "✗")
    table.add_row("Docker Connected", "✓" if data["docker_connected"] else "✗")
    table.add_row("Ray Connected", "✓" if data["ray_connected"] else "✗")
    table.add_row("Total Workers", str(data["total_workers"]))
    table.add_row("Running Workers", str(data["running_workers"]))
    table.add_row("Pending Workers", str(data["pending_workers"]))
    table.add_row("Cached Images", str(data["images_cached"]))
    table.add_row("Uptime", f"{data['uptime_seconds']:.0f}s")

    console.print(table)


@app.command()
def serve(
    host: str = typer.Option(config.host, help="Host to bind"),
    port: int = typer.Option(config.port, help="Port to bind"),
):
    """Start the NodeManager daemon."""
    import uvicorn
    import logging

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    console.print(f"[green]Starting NodeManager on {host}:{port}[/green]")
    uvicorn.run(
        "swe_rl.nodemanager.api:app",
        host=host,
        port=port,
        reload=False,
    )


@workers_app.command("list")
def list_workers(
    image: Optional[str] = typer.Option(None, "--image", "-i", help="Filter by image"),
):
    """List all workers."""
    params = {}
    if image:
        params["image"] = image

    workers = api_call("GET", "/workers", params=params)

    if not workers:
        console.print("[yellow]No workers found[/yellow]")
        return

    table = Table(title="Workers")
    table.add_column("ID", style="cyan")
    table.add_column("State", style="green")
    table.add_column("Image", style="blue")
    table.add_column("Container", style="dim")
    table.add_column("Resource", style="magenta")

    for w in workers:
        state_color = {
            "running": "green",
            "pending": "yellow",
            "starting": "yellow",
            "pulling": "yellow",
            "stopped": "dim",
            "failed": "red",
        }.get(w["state"], "white")

        table.add_row(
            w["id"],
            f"[{state_color}]{w['state']}[/{state_color}]",
            w["image"][:40] + ("..." if len(w["image"]) > 40 else ""),
            (w.get("container_id") or "")[:12],
            w["ray_resource"],
        )

    console.print(table)


@workers_app.command("ensure")
def ensure_workers(
    image: str = typer.Option(..., "--image", "-i", help="Docker image"),
    count: int = typer.Option(1, "--count", "-n", help="Number of workers"),
    force_pull: bool = typer.Option(False, "--force-pull", help="Force pull image"),
):
    """Ensure N workers exist for an image."""
    data = api_call(
        "POST",
        "/workers",
        json={"image": image, "count": count, "force_pull": force_pull},
    )

    if data["success"]:
        console.print(f"[green]{data['message']}[/green]")
        for w in data["workers"]:
            console.print(f"  - {w['id']}: {w['state']}")
    else:
        console.print(f"[red]Failed: {data['message']}[/red]")
        sys.exit(1)


@workers_app.command("stop")
def stop_worker(
    worker_id: Optional[str] = typer.Argument(None, help="Worker ID to stop"),
    image: Optional[str] = typer.Option(None, "--image", "-i", help="Stop all workers for image"),
):
    """Stop a worker or all workers for an image."""
    if worker_id:
        data = api_call("DELETE", f"/workers/{worker_id}")
    elif image:
        data = api_call("DELETE", "/workers", params={"image": image})
    else:
        console.print("[red]Error: Provide worker ID or --image[/red]")
        sys.exit(1)

    if data["success"]:
        console.print(f"[green]{data['message']}[/green]")
    else:
        console.print(f"[red]Failed: {data['message']}[/red]")
        sys.exit(1)


@app.command()
def reconcile(
    drain_idle: bool = typer.Option(False, "--drain-idle", help="Drain idle workers"),
    cleanup_stopped: bool = typer.Option(True, "--cleanup/--no-cleanup", help="Remove stopped containers"),
):
    """Force reconciliation of worker state."""
    data = api_call(
        "POST",
        "/reconcile",
        json={"drain_idle": drain_idle, "cleanup_stopped": cleanup_stopped},
    )
    console.print(f"[green]{data['message']}[/green]")


@app.command()
def images():
    """List cached Docker images."""
    data = api_call("GET", "/images")

    if not data:
        console.print("[yellow]No images cached[/yellow]")
        return

    table = Table(title="Cached Images")
    table.add_column("Image", style="cyan")
    table.add_column("ID", style="dim")
    table.add_column("Size", style="green")
    table.add_column("Workers", style="magenta")

    for img in data:
        table.add_row(
            img["name"][:50] + ("..." if len(img["name"]) > 50 else ""),
            img["id"],
            f"{img['size_mb']:.1f} MB",
            str(img["worker_count"]),
        )

    console.print(table)


def main():
    """Entry point."""
    app()


if __name__ == "__main__":
    main()
