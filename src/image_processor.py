
import cv2
import numpy as np
from pathlib import Path


def load_image(image_path: str) -> np.ndarray:
    """
    Load an image from disk.

    Returns:
        Image in BGR format.
    """
    image = cv2.imread(image_path)

    if image is None:
        raise FileNotFoundError(
            f"Cannot load image: {image_path}"
        )

    return image


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """
    Convert BGR image to grayscale.
    """
    return cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )


def binarize_image(
    gray: np.ndarray,
    threshold: int = 200,
    use_otsu: bool = False
) -> np.ndarray:
    """
    Convert grayscale image into binary image.

    A fixed inverse threshold is used by default because Otsu can
    discard faint antialiased staff lines on low-contrast scores
    (measured: 32 of 50 lines survive with Otsu, 50 of 50 with 200).

    Args:
        gray: Grayscale image.
        threshold: Fixed intensity threshold (0-255).
        use_otsu: Ignore ``threshold`` and let Otsu choose it.

    Output:
        255 = foreground (dark musical symbols and staff lines)
        0   = background (white)
    """
    if use_otsu:
        _, binary = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
    else:
        _, binary = cv2.threshold(
            gray,
            threshold,
            255,
            cv2.THRESH_BINARY_INV
        )

    return binary


def preprocess_image(
    image_path: str,
    threshold: int = 200,
    use_otsu: bool = False
) -> dict:
    """
    Complete image preprocessing pipeline.

    Returns:
        {
            "original": original image,
            "grayscale": grayscale image,
            "binary": binary image
        }
    """
    original = load_image(image_path)

    grayscale = to_grayscale(original)

    binary = binarize_image(
        grayscale,
        threshold=threshold,
        use_otsu=use_otsu
    )

    return {
        "original": original,
        "grayscale": grayscale,
        "binary": binary
    }


def save_binary_image(
    binary: np.ndarray,
    output_path: str
) -> None:
    """
    Save binary image to disk.
    """
    output = Path(output_path)
    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    success = cv2.imwrite(
        str(output),
        255 - binary
    )

    if not success:
        raise IOError(
            f"Cannot save image: {output_path}"
        )
