import base64
import numpy as np
from io import BytesIO
from PIL import Image
from skimage.metrics import structural_similarity as ssim

def compute_screenshot_similarity(gold_b64: str, current_b64: str) -> float:
    """
    Compute visual similarity between screenshots.
    Returns: 0.0 to 1.0 (1.0 = identical)
    """
    if not gold_b64 or not current_b64:
        return 0.0

    try:
        # Decode images
        gold_img = Image.open(BytesIO(base64.b64decode(gold_b64)))
        current_img = Image.open(BytesIO(base64.b64decode(current_b64)))
        
        # Resize to match if needed (using gold as reference)
        if gold_img.size != current_img.size:
            current_img = current_img.resize(gold_img.size, Image.LANCZOS)
        
        # Convert to numpy arrays
        gold_arr = np.array(gold_img.convert('RGB'))
        current_arr = np.array(current_img.convert('RGB'))
        
        # SSIM (perceptual similarity)
        # channel_axis=2 for RGB images
        score = ssim(gold_arr, current_arr, channel_axis=2, data_range=255)
        
        # Ensure we don't return negative (SSIM can technically be -1)
        return max(0.0, score)
    except Exception as e:
        print(f"Error computing visual reward: {e}")
        return 0.0
