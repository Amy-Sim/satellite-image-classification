from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


def load_images(split_csv, image_dir):
    """
    Load RGB images and binary labels from a saved split.

    Parameters
    ----------
    split_csv : str or Path
        CSV containing 'index' and 'label' columns.
    image_dir : str or Path
        Directory containing PNG images.

    Returns
    -------
    X : np.ndarray
        Images with shape (N, 256, 256, 3), dtype uint8.
    y : np.ndarray
        Binary labels with shape (N,).
    """
    
    split_df = pd.read_csv(split_csv)
    image_dir = Path(image_dir)

    images = []

    for image_id in split_df["index"]:
        path = image_dir / f"{image_id}.png"

        with Image.open(path) as img:
            images.append(np.asarray(img.convert("RGB")))

    X = np.stack(images)
    y = split_df["label"].to_numpy(dtype=np.int64)

    return X, y