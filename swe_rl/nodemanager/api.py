"""
FastAPI routes for NodeManager.

This is a thin layer that exposes manager.py functionality via HTTP.
Run with: uvicorn swe_rl.nodemanager.api:app --host 0.0.0.0 --port 8300
"""

import logging
from contextlib import asynccontextmanager
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Query

from swe_rl.nodemanager.config import config
from swe_rl.nodemanager.manager import get_manager, init_manager, shutdown_manager
from swe_rl.nodemanager.models import (
    HealthStatus,
    ImageInfo,
    ReconcileRequest,
    WorkerInfo,
    WorkerRequest,
    WorkerResponse,
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage NodeManager lifecycle with FastAPI."""
    logger.info("Starting NodeManager daemon...")
    await init_manager(config)
    yield
    logger.info("Shutting down NodeManager daemon...")
    await shutdown_manager()


app = FastAPI(
    title="NodeManager",
    description="Async Docker capacity manager for Ray workers",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthStatus, tags=["Health"])
async def get_health() -> HealthStatus:
    """Get NodeManager health status."""
    manager = get_manager()
    return await manager.get_health()


@app.get("/workers", response_model=List[WorkerInfo], tags=["Workers"])
async def list_workers(
    image: Optional[str] = Query(None, description="Filter by image name"),
) -> List[WorkerInfo]:
    """List all workers, optionally filtered by image."""
    manager = get_manager()
    return await manager.get_workers(image=image)


@app.get("/workers/{worker_id}", response_model=WorkerInfo, tags=["Workers"])
async def get_worker(worker_id: str) -> WorkerInfo:
    """Get a specific worker by ID."""
    manager = get_manager()
    worker = await manager.get_worker(worker_id)
    if not worker:
        raise HTTPException(status_code=404, detail=f"Worker {worker_id} not found")
    return worker


@app.post("/workers", response_model=WorkerResponse, tags=["Workers"])
async def ensure_workers(request: WorkerRequest) -> WorkerResponse:
    """
    Ensure N workers exist for the given image.

    This is idempotent:
    - If fewer workers exist, creates more
    - If more workers exist, stops excess
    - If exact count exists, does nothing
    """
    manager = get_manager()
    try:
        workers = await manager.ensure_workers(request)
        return WorkerResponse(
            success=True,
            message=f"Ensured {len(workers)} workers for {request.image}",
            workers=workers,
        )
    except Exception as e:
        logger.exception("Failed to ensure workers")
        return WorkerResponse(
            success=False,
            message=str(e),
            workers=[],
        )


@app.delete("/workers/{worker_id}", response_model=WorkerResponse, tags=["Workers"])
async def stop_worker(worker_id: str) -> WorkerResponse:
    """Stop a specific worker by ID."""
    manager = get_manager()
    worker = await manager.get_worker(worker_id)
    if not worker:
        raise HTTPException(status_code=404, detail=f"Worker {worker_id} not found")

    from swe_rl.nodemanager.manager import NodeManager
    success = await manager._stop_worker(worker_id)

    return WorkerResponse(
        success=success,
        message=f"Worker {worker_id} stopped" if success else f"Failed to stop worker {worker_id}",
        workers=[worker] if success else [],
    )


@app.delete("/workers", response_model=WorkerResponse, tags=["Workers"])
async def stop_workers_for_image(
    image: str = Query(..., description="Image name to stop workers for"),
) -> WorkerResponse:
    """Stop all workers for a specific image."""
    manager = get_manager()
    stopped = await manager.stop_workers_for_image(image)
    workers = await manager.get_workers(image=image)

    return WorkerResponse(
        success=True,
        message=f"Stopped {stopped} workers for {image}",
        workers=workers,
    )


@app.post("/reconcile", tags=["Operations"])
async def reconcile(request: ReconcileRequest = ReconcileRequest()) -> dict:
    """Force reconciliation of worker state with Docker."""
    manager = get_manager()
    await manager.reconcile(
        drain_idle=request.drain_idle,
        cleanup_stopped=request.cleanup_stopped,
    )
    return {"status": "ok", "message": "Reconciliation complete"}


@app.get("/images", response_model=List[ImageInfo], tags=["Images"])
async def list_images() -> List[ImageInfo]:
    """List cached Docker images."""
    manager = get_manager()
    return await manager.get_images()


# Entry point for running directly
if __name__ == "__main__":
    import uvicorn

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    uvicorn.run(
        "swe_rl.nodemanager.api:app",
        host=config.host,
        port=config.port,
        reload=False,
    )
