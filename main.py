
import cv2
import matplotlib.pyplot as plt

from src.image_processor import (
    preprocess_image,
    save_binary_image
)


def main():
    image_path = "samples/score.png"

    result = preprocess_image(image_path)

    original = result["original"]
    grayscale = result["grayscale"]
    binary = result["binary"]

    # Save binary image
    save_binary_image(
        binary,
        "output/binary.png"
    )

    # Display processing results
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    axes[0].imshow(
        cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
    )
    axes[0].set_title("Original")

    axes[1].imshow(
        grayscale,
        cmap="gray"
    )
    axes[1].set_title("Grayscale")

    axes[2].imshow(
        binary,
        cmap="gray"
    )
    axes[2].set_title("Binary (Inverted)")

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
