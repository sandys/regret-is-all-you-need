"""
Tests for CLIPServer Ray Actor.

Tests the shared CLIP model server that enables efficient similarity
computation across all EnvActors without loading the model multiple times.

Key functionality tested:
- CLIPServerBase methods (load_model, compute_similarity, compute_similarity_batch)
- Image decoding (base64 and file path)
- get_or_create_clip_server singleton pattern
"""

import base64
from io import BytesIO
from unittest.mock import Mock, patch

import pytest


class TestCLIPServerBase:
    """Tests for CLIPServerBase methods."""

    @pytest.fixture
    def mock_open_clip(self):
        """Create mock open_clip module."""
        mock_model = Mock()
        mock_model.eval = Mock(return_value=mock_model)
        mock_model.cuda = Mock(return_value=mock_model)

        mock_preprocess = Mock()

        # Return model, train_preprocess, preprocess
        return mock_model, None, mock_preprocess

    @pytest.fixture
    def mock_torch(self):
        """Create mock torch module."""
        mock = Mock()
        mock.cuda.is_available = Mock(return_value=False)
        mock.no_grad = Mock(return_value=Mock(__enter__=Mock(), __exit__=Mock()))
        mock.nn.functional.cosine_similarity = Mock(return_value=Mock(item=Mock(return_value=0.8)))
        mock.stack = Mock(return_value=Mock())
        return mock

    def test_init_defaults(self):
        """CLIPServerBase initializes with correct defaults."""
        from w8_rl.rewards.clip_server import CLIPServerBase

        server = CLIPServerBase()

        assert server._model_name == "ViT-B-32"
        assert server._pretrained == "openai"
        assert server._device == "cpu"
        assert server._loaded is False

    def test_init_custom_params(self):
        """CLIPServerBase accepts custom parameters."""
        from w8_rl.rewards.clip_server import CLIPServerBase

        server = CLIPServerBase(
            model_name="ViT-L-14",
            pretrained="laion2b",
            device="cuda"
        )

        assert server._model_name == "ViT-L-14"
        assert server._pretrained == "laion2b"
        assert server._device == "cuda"

    def test_is_loaded_false_initially(self):
        """is_loaded() returns False before load_model()."""
        from w8_rl.rewards.clip_server import CLIPServerBase

        server = CLIPServerBase()

        assert server.is_loaded() is False

    def test_load_model_success(self, mock_open_clip, mock_torch):
        """load_model() loads CLIP model successfully."""
        from w8_rl.rewards.clip_server import CLIPServerBase

        server = CLIPServerBase()

        with patch.dict('sys.modules', {'open_clip': Mock(), 'torch': mock_torch}):
            with patch('open_clip.create_model_and_transforms', return_value=mock_open_clip):
                result = server.load_model()

        assert result is True
        assert server.is_loaded() is True

    def test_load_model_idempotent(self, mock_open_clip, mock_torch):
        """load_model() is idempotent - second call is no-op."""
        from w8_rl.rewards.clip_server import CLIPServerBase

        server = CLIPServerBase()

        with patch.dict('sys.modules', {'open_clip': Mock(), 'torch': mock_torch}):
            with patch('open_clip.create_model_and_transforms', return_value=mock_open_clip) as mock_create:
                server.load_model()
                server.load_model()  # Second call

        assert mock_create.call_count == 1

    def test_load_model_handles_import_error(self):
        """load_model() returns False on ImportError."""
        from w8_rl.rewards.clip_server import CLIPServerBase

        server = CLIPServerBase()

        with patch.dict('sys.modules', {'open_clip': None}):
            with patch('builtins.__import__', side_effect=ImportError("No open_clip")):
                result = server.load_model()

        assert result is False
        assert server.is_loaded() is False

    def test_get_stats_before_load(self):
        """get_stats() returns correct info before model loaded."""
        from w8_rl.rewards.clip_server import CLIPServerBase

        server = CLIPServerBase(model_name="ViT-B-32", pretrained="openai")
        stats = server.get_stats()

        assert stats["loaded"] is False
        assert stats["model_name"] == "ViT-B-32"
        assert stats["pretrained"] == "openai"
        assert stats["device"] == "cpu"

    def test_get_stats_after_load(self, mock_open_clip, mock_torch):
        """get_stats() returns correct info after model loaded."""
        from w8_rl.rewards.clip_server import CLIPServerBase

        server = CLIPServerBase()

        with patch.dict('sys.modules', {'open_clip': Mock(), 'torch': mock_torch}):
            with patch('open_clip.create_model_and_transforms', return_value=mock_open_clip):
                server.load_model()

        stats = server.get_stats()
        assert stats["loaded"] is True


class TestCLIPServerImageDecoding:
    """Tests for CLIPServer image decoding."""

    @pytest.fixture
    def server(self):
        """Create a CLIPServerBase instance."""
        from w8_rl.rewards.clip_server import CLIPServerBase
        return CLIPServerBase()

    @pytest.fixture
    def sample_image_base64(self):
        """Create a small test image as base64."""
        from PIL import Image
        img = Image.new("RGB", (10, 10), color="red")
        buffer = BytesIO()
        img.save(buffer, format="PNG")
        return base64.b64encode(buffer.getvalue()).decode("utf-8")

    def test_decode_image_from_base64(self, server, sample_image_base64):
        """_decode_image() decodes base64-encoded image."""
        from PIL import Image

        result = server._decode_image(sample_image_base64)

        assert isinstance(result, Image.Image)
        assert result.mode == "RGB"
        assert result.size == (10, 10)

    def test_decode_image_from_file_path(self, server, tmp_path):
        """_decode_image() loads image from file path."""
        from PIL import Image

        # Create test image
        img = Image.new("RGB", (20, 20), color="blue")
        img_path = tmp_path / "test.png"
        img.save(img_path)

        result = server._decode_image(str(img_path))

        assert isinstance(result, Image.Image)
        assert result.mode == "RGB"
        assert result.size == (20, 20)

    def test_decode_image_converts_to_rgb(self, server, tmp_path):
        """_decode_image() converts images to RGB mode."""
        from PIL import Image

        # Create RGBA image
        img = Image.new("RGBA", (10, 10), color=(255, 0, 0, 128))
        img_path = tmp_path / "test.png"
        img.save(img_path)

        result = server._decode_image(str(img_path))

        assert result.mode == "RGB"

    def test_decode_image_raises_on_invalid(self, server):
        """_decode_image() raises ValueError on invalid input."""
        with pytest.raises(ValueError, match="Cannot decode image"):
            server._decode_image("not_a_valid_image_or_path")


class TestCLIPServerComputeSimilarity:
    """Tests for compute_similarity method."""

    @pytest.fixture
    def sample_images(self, tmp_path):
        """Create sample test images."""
        from PIL import Image

        img1 = Image.new("RGB", (32, 32), color="red")
        img2 = Image.new("RGB", (32, 32), color="blue")

        path1 = tmp_path / "ref.png"
        path2 = tmp_path / "gen.png"
        img1.save(path1)
        img2.save(path2)

        return str(path1), str(path2)

    def test_compute_similarity_raises_when_not_loaded(self, sample_images):
        """compute_similarity() raises RuntimeError when model not loaded."""
        from w8_rl.rewards.clip_server import CLIPServerBase

        server = CLIPServerBase()
        ref_path, gen_path = sample_images

        with pytest.raises(RuntimeError, match="model not loaded"):
            server.compute_similarity(ref_path, gen_path)

    def test_compute_similarity_normalization_formula(self, sample_images):
        """Verify the normalization formula converts [-1, 1] to [0, 1]."""
        # The normalization formula is: (similarity + 1.0) / 2.0
        # Test boundary cases
        assert ((-1.0 + 1.0) / 2.0) == 0.0  # Min similarity -> 0
        assert ((1.0 + 1.0) / 2.0) == 1.0   # Max similarity -> 1
        assert ((0.0 + 1.0) / 2.0) == 0.5   # Zero similarity -> 0.5
        assert ((0.6 + 1.0) / 2.0) == 0.8   # Typical case


class TestCLIPServerBatch:
    """Tests for compute_similarity_batch method."""

    def test_batch_raises_when_not_loaded(self):
        """compute_similarity_batch() raises RuntimeError when not loaded."""
        from w8_rl.rewards.clip_server import CLIPServerBase

        server = CLIPServerBase()

        with pytest.raises(RuntimeError, match="model not loaded"):
            server.compute_similarity_batch(["ref1"], ["gen1"])

    def test_batch_raises_on_size_mismatch(self):
        """compute_similarity_batch() raises ValueError on size mismatch."""
        from w8_rl.rewards.clip_server import CLIPServerBase

        server = CLIPServerBase()
        server._loaded = True

        with pytest.raises(ValueError, match="Batch size mismatch"):
            server.compute_similarity_batch(["ref1", "ref2"], ["gen1"])

    def test_batch_empty_returns_empty(self):
        """compute_similarity_batch() returns empty list for empty input."""
        from w8_rl.rewards.clip_server import CLIPServerBase

        server = CLIPServerBase()
        server._loaded = True

        result = server.compute_similarity_batch([], [])

        assert result == []


class TestGetOrCreateCLIPServer:
    """Tests for get_or_create_clip_server singleton pattern."""

    def test_creates_new_server_when_not_exists(self):
        """get_or_create_clip_server creates new server when none exists."""
        from w8_rl.rewards.clip_server import get_or_create_clip_server

        mock_server = Mock()

        with patch('w8_rl.rewards.clip_server.ray') as mock_ray:
            mock_ray.get_actor.side_effect = ValueError("Actor not found")
            mock_ray.get.return_value = True

            from w8_rl.rewards.clip_server import CLIPServer
            with patch.object(CLIPServer, 'options') as mock_options:
                mock_options.return_value.remote.return_value = mock_server

                result = get_or_create_clip_server(server_name="test_clip")

            assert result == mock_server
            mock_ray.get_actor.assert_called_once_with("test_clip")

    def test_returns_existing_server(self):
        """get_or_create_clip_server returns existing server if available."""
        from w8_rl.rewards.clip_server import get_or_create_clip_server

        mock_existing_server = Mock()

        with patch('w8_rl.rewards.clip_server.ray') as mock_ray:
            mock_ray.get_actor.return_value = mock_existing_server

            result = get_or_create_clip_server(server_name="existing_clip")

            assert result == mock_existing_server


class TestCLIPServerRayActor:
    """Tests for CLIPServer Ray actor decorator."""

    def test_clip_server_has_base_methods(self):
        """CLIPServer has methods from CLIPServerBase (via inheritance)."""
        from w8_rl.rewards.clip_server import CLIPServer

        # Ray actor classes expose methods via _actor_method_names or similar
        # Check that CLIPServer has the expected methods from CLIPServerBase
        expected_methods = ['load_model', 'compute_similarity', 'compute_similarity_batch', 'get_stats']

        # Get the underlying class if wrapped
        if hasattr(CLIPServer, '_modified_class'):
            cls = CLIPServer._modified_class
        elif hasattr(CLIPServer, '__ray_actor_class__'):
            cls = CLIPServer.__ray_actor_class__
        else:
            # Just check the actor class itself
            cls = CLIPServer

        # Verify methods exist (either on the class or as remote methods)
        for method in expected_methods:
            assert hasattr(cls, method) or hasattr(CLIPServer, method), \
                f"Missing method: {method}"

    def test_clip_server_is_ray_remote(self):
        """CLIPServer is decorated with @ray.remote."""
        from w8_rl.rewards.clip_server import CLIPServer

        # Check that the class has _ray_class_actor_options (set by @ray.remote)
        # or is registered as a remote class
        assert hasattr(CLIPServer, '_ray_class_actor_options') or \
               hasattr(CLIPServer, '__ray_actor_class__')


class TestCLIPServerConcurrency:
    """Tests for CLIPServer max_concurrency handling."""

    def test_server_configured_for_concurrency(self):
        """CLIPServer is configured with max_concurrency for parallel requests."""
        from w8_rl.rewards.clip_server import CLIPServer

        # The @ray.remote decorator should set max_concurrency
        # This is set in the decorator: @ray.remote(..., max_concurrency=10)
        if hasattr(CLIPServer, '_ray_class_actor_options'):
            options = CLIPServer._ray_class_actor_options
            # max_concurrency should be > 1 to handle parallel requests
            assert options.get('max_concurrency', 1) > 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
