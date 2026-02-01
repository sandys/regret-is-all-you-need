"""
Shared CLIP model server for parallel rollouts.

Provides a singleton CLIP model that serves similarity requests from all
EnvActors, avoiding the overhead of loading the model 8x per batch.

Architecture:
    Before (inefficient):
        EnvActor_1 → CLIP_model_1 (load ~10s)
        EnvActor_2 → CLIP_model_2 (load ~10s)
        ...
        EnvActor_8 → CLIP_model_8 (load ~10s)
        Total: ~80s wasted per batch

    After (efficient):
        Shared CLIPServer ─── Single CLIP Model (load once ~10s)
            ├─ compute_similarity() ← EnvActor_1
            ├─ compute_similarity() ← EnvActor_2
            ...
            └─ compute_similarity() ← EnvActor_8
        Total: ~10s once
"""
from __future__ import annotations

import asyncio
import base64
import logging
from io import BytesIO
from typing import Any

import ray
from PIL import Image

logger = logging.getLogger(__name__)


class CLIPServerBase:
    """
    Base class for CLIP model server.

    Loads the CLIP model once and serves similarity requests.
    """

    def __init__(
        self,
        model_name: str = "ViT-B-32",
        pretrained: str = "openai",
        device: str = "cpu",
    ):
        """
        Initialize the CLIP server.

        Args:
            model_name: CLIP model architecture (e.g., "ViT-B-32", "ViT-L-14")
            pretrained: Pretrained weights (e.g., "openai", "laion2b_s34b_b79k")
            device: Device to run model on ("cpu" or "cuda")
        """
        self._model_name = model_name
        self._pretrained = pretrained
        self._device = device
        self._model = None
        self._preprocess = None
        self._loaded = False
        self._load_lock = asyncio.Lock()

    def load_model(self) -> bool:
        """
        Eagerly load CLIP model.

        Should be called once at server startup.

        Returns:
            True if model loaded successfully
        """
        if self._loaded:
            return True

        try:
            import open_clip
            import torch

            logger.info(
                f"CLIPServer loading model: {self._model_name} ({self._pretrained})"
            )

            self._model, _, self._preprocess = open_clip.create_model_and_transforms(
                self._model_name,
                pretrained=self._pretrained,
            )
            self._model.eval()

            # Move to device
            if self._device == "cuda" and torch.cuda.is_available():
                self._model = self._model.cuda()
                logger.info("CLIPServer: model moved to CUDA")
            else:
                self._device = "cpu"
                logger.info("CLIPServer: model running on CPU")

            self._loaded = True
            logger.info("CLIPServer: model loaded successfully")
            return True

        except ImportError as e:
            logger.error(f"CLIPServer: open_clip not available: {e}")
            return False
        except Exception as e:
            logger.error(f"CLIPServer: failed to load model: {e}")
            return False

    def is_loaded(self) -> bool:
        """Check if model is loaded."""
        return self._loaded

    def _decode_image(self, image_source: str) -> Image.Image:
        """
        Decode image from base64 string or file path.

        Args:
            image_source: Base64-encoded image data or file path

        Returns:
            PIL Image in RGB mode
        """
        # Try as file path first
        try:
            from pathlib import Path

            path = Path(image_source)
            if path.exists():
                return Image.open(path).convert("RGB")
        except Exception:
            pass

        # Try as base64
        try:
            img_bytes = base64.b64decode(image_source)
            return Image.open(BytesIO(img_bytes)).convert("RGB")
        except Exception:
            pass

        raise ValueError(f"Cannot decode image from: {image_source[:50]}...")

    def compute_similarity(
        self,
        ref_image: str,
        gen_image: str,
    ) -> float:
        """
        Compute CLIP similarity between reference and generated images.

        Args:
            ref_image: Reference image (base64 or file path)
            gen_image: Generated image (base64 or file path)

        Returns:
            Cosine similarity normalized to [0, 1]
        """
        if not self._loaded:
            raise RuntimeError("CLIPServer model not loaded. Call load_model() first.")

        try:
            import torch

            # Decode images
            ref_pil = self._decode_image(ref_image)
            gen_pil = self._decode_image(gen_image)

            # Preprocess
            ref_tensor = self._preprocess(ref_pil).unsqueeze(0)
            gen_tensor = self._preprocess(gen_pil).unsqueeze(0)

            # Move to device
            if self._device == "cuda":
                ref_tensor = ref_tensor.cuda()
                gen_tensor = gen_tensor.cuda()

            # Get embeddings
            with torch.no_grad():
                ref_features = self._model.encode_image(ref_tensor)
                gen_features = self._model.encode_image(gen_tensor)

            # Normalize embeddings
            ref_features = ref_features / ref_features.norm(dim=-1, keepdim=True)
            gen_features = gen_features / gen_features.norm(dim=-1, keepdim=True)

            # Cosine similarity
            similarity = torch.nn.functional.cosine_similarity(
                ref_features,
                gen_features,
            ).item()

            # Convert from [-1, 1] to [0, 1]
            score = (similarity + 1.0) / 2.0

            logger.debug(f"CLIPServer: similarity={score:.4f} (raw={similarity:.4f})")
            return score

        except Exception as e:
            logger.error(f"CLIPServer: compute_similarity failed: {e}")
            raise

    def compute_similarity_batch(
        self,
        ref_images: list[str],
        gen_images: list[str],
    ) -> list[float]:
        """
        Compute CLIP similarity for a batch of image pairs.

        More efficient than calling compute_similarity() in a loop.

        Args:
            ref_images: List of reference images (base64 or file paths)
            gen_images: List of generated images (base64 or file paths)

        Returns:
            List of similarity scores [0, 1]
        """
        if not self._loaded:
            raise RuntimeError("CLIPServer model not loaded. Call load_model() first.")

        if len(ref_images) != len(gen_images):
            raise ValueError(
                f"Batch size mismatch: {len(ref_images)} refs vs {len(gen_images)} gens"
            )

        if not ref_images:
            return []

        try:
            import torch

            # Decode and preprocess all images
            ref_tensors = []
            gen_tensors = []

            for ref, gen in zip(ref_images, gen_images, strict=True):
                ref_pil = self._decode_image(ref)
                gen_pil = self._decode_image(gen)
                ref_tensors.append(self._preprocess(ref_pil))
                gen_tensors.append(self._preprocess(gen_pil))

            # Stack into batches
            ref_batch = torch.stack(ref_tensors)
            gen_batch = torch.stack(gen_tensors)

            # Move to device
            if self._device == "cuda":
                ref_batch = ref_batch.cuda()
                gen_batch = gen_batch.cuda()

            # Get embeddings
            with torch.no_grad():
                ref_features = self._model.encode_image(ref_batch)
                gen_features = self._model.encode_image(gen_batch)

            # Normalize embeddings
            ref_features = ref_features / ref_features.norm(dim=-1, keepdim=True)
            gen_features = gen_features / gen_features.norm(dim=-1, keepdim=True)

            # Cosine similarity (element-wise for batch)
            similarities = (ref_features * gen_features).sum(dim=-1)

            # Convert from [-1, 1] to [0, 1]
            scores = ((similarities + 1.0) / 2.0).tolist()

            logger.debug(
                f"CLIPServer: batch of {len(scores)} similarities computed"
            )
            return scores

        except Exception as e:
            logger.error(f"CLIPServer: compute_similarity_batch failed: {e}")
            raise

    def get_stats(self) -> dict[str, Any]:
        """Get server statistics."""
        return {
            "loaded": self._loaded,
            "model_name": self._model_name,
            "pretrained": self._pretrained,
            "device": self._device,
        }


# Use num_gpus=0 to ensure CPU-only and avoid GPU contention
# Use max_concurrency to handle parallel requests efficiently
@ray.remote(num_cpus=0.5, num_gpus=0, max_restarts=3, max_concurrency=10)
class CLIPServer(CLIPServerBase):
    """
    Ray Actor wrapper for CLIPServerBase.

    Singleton CLIP model server for all EnvActors.

    Usage:
        # Create server
        clip_server = CLIPServer.remote()
        await ray.get(clip_server.load_model.remote())

        # Compute similarity
        score = await ray.get(clip_server.compute_similarity.remote(
            ref_image_base64,
            gen_image_base64,
        ))
    """
    pass


def get_clip_server(
    server_name: str = "clip_server",
    namespace: str = "w8rl",
    timeout_s: float = 30.0,
) -> ray.actor.ActorHandle:
    """
    Get existing CLIPServer actor from Ray cluster.

    Use this when CLIPServer is expected to exist (e.g., from clip-server container).
    Raises ValueError if actor doesn't exist.

    Args:
        server_name: Name of the Ray actor
        namespace: Ray namespace where actor lives
        timeout_s: How long to wait for actor to become available

    Returns:
        Ray actor handle for CLIPServer

    Raises:
        ValueError: If actor doesn't exist
    """
    import time

    start = time.time()
    while time.time() - start < timeout_s:
        try:
            return ray.get_actor(server_name, namespace=namespace)
        except ValueError:
            logger.debug(f"CLIPServer not found yet, retrying...")
            time.sleep(1.0)

    raise ValueError(
        f"CLIPServer actor '{server_name}' not found in namespace '{namespace}'. "
        f"Make sure clip-server container is running."
    )


def get_or_create_clip_server(
    model_name: str = "ViT-B-32",
    pretrained: str = "openai",
    server_name: str = "clip_server",
    namespace: str | None = None,
) -> ray.actor.ActorHandle:
    """
    Get existing CLIPServer or create a new one.

    Uses Ray's named actors to ensure singleton per name.

    Args:
        model_name: CLIP model architecture
        pretrained: Pretrained weights
        server_name: Name for the Ray actor (for singleton lookup)
        namespace: Ray namespace (uses current if None)

    Returns:
        Ray actor handle for CLIPServer
    """
    try:
        # Try to get existing server
        if namespace:
            return ray.get_actor(server_name, namespace=namespace)
        return ray.get_actor(server_name)
    except ValueError:
        # Create new server
        options = {"name": server_name, "lifetime": "detached"}
        if namespace:
            options["namespace"] = namespace
        server = CLIPServer.options(**options).remote(
            model_name=model_name,
            pretrained=pretrained,
        )
        # Eagerly load model
        ray.get(server.load_model.remote())
        return server
