import argparse
import json
from pathlib import Path

import tensorflow as tf
import matplotlib.pyplot as plt

from src.preprocessing import preprocess_image
from src.gradcam import generate_gradcam, overlay_heatmap


# locating the saved model and configuration
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_PATH = PROJECT_ROOT / "Models"


def predict_leaf(image_path, output_path):

    # validating the input image
    image_path = Path(image_path)

    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    if image_path.suffix.lower() not in {".jpg", ".jpeg"}:
        raise ValueError("Please provide a JPG or JPEG image.")

    # loading the trained model
    model = tf.keras.models.load_model(
        MODELS_PATH / "final_cnn.keras",
        compile=False
    )

    # loading the final configuration
    with open(MODELS_PATH / "final_config.json", "r") as file:
        config = json.load(file)

    threshold = config["threshold"]

    # preprocessing the input image
    image, _ = preprocess_image(str(image_path), 0)

    image_batch = tf.expand_dims(image, axis=0)

    # generating the prediction
    disease_score = float(
        model.predict(image_batch, verbose=0)[0, 0]
    )

    predicted_label = int(disease_score > threshold)

    predicted_class = config["class_mapping"][
        str(predicted_label)
    ].capitalize()

    # generating Grad-CAM
    heatmap = generate_gradcam(
        model, image_batch, threshold
    )

    overlay = overlay_heatmap(image.numpy(), heatmap)

    # displaying the prediction results
    print("\n--- Leaf Health Prediction ---")
    print(f"Image: {image_path.name}")
    print(f"Prediction: {predicted_class}")
    print(f"Disease score: {disease_score:.4f}")
    print(f"Classification threshold: {threshold}")

    # visualising the results
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(image)
    axes[0].set_title("Input Image")

    axes[1].imshow(heatmap, cmap="jet", vmin=0, vmax=1)
    axes[1].set_title("Grad-CAM Heatmap")

    axes[2].imshow(overlay)
    axes[2].set_title("Point of Interest")

    for ax in axes:
        ax.axis("off")

    fig.suptitle(
        f"Prediction: {predicted_class} | "
        f"Disease Score: {disease_score:.4f}",
        fontsize=16
    )

    plt.tight_layout()

    # saving the prediction visualisation
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"Visualisation saved to: {output_path}")


# allowing the pipeline to run from the terminal
if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Leaf Health Classification Pipeline"
    )

    parser.add_argument(
        "image_path",
        help="Path to the leaf image"
    )

    parser.add_argument(
        "--output",
        default="Outputs/prediction.png",
        help="Path for saving the prediction visualisation"
    )

    args = parser.parse_args()

    predict_leaf(args.image_path, args.output)