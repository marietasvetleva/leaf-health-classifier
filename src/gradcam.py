import tensorflow as tf
import numpy as np


def generate_gradcam(model, image, threshold=0.44):

    # identifying the last convolutional layer
    last_conv_layer = [
        layer for layer in model.layers
        if isinstance(layer, tf.keras.layers.Conv2D)
    ][-1]

    # identifying the position of the convolutional layer
    layer_index = model.layers.index(last_conv_layer)

    # creating a model that extracts convolutional features
    feature_model = tf.keras.Model(
        inputs=model.inputs,
        outputs=last_conv_layer.output
    )

    feature_maps = feature_model(image, training=False)

    # explicitly tracking the feature maps
    with tf.GradientTape() as tape:

        tape.watch(feature_maps)

        x = feature_maps

        # passing features through the remaining layers
        for layer in model.layers[layer_index + 1:]:
            x = layer(x)

        disease_score = x[0, 0]

        class_score = tf.where(
            disease_score > threshold,
            disease_score,
            1.0 - disease_score
        )

    # calculating gradients
    gradients = tape.gradient(class_score, feature_maps)

    if gradients is None:
        raise RuntimeError("Grad-CAM gradients could not be calculated.")

    # calculating feature importance weights
    weights = tf.reduce_mean(
        gradients, axis=(0, 1, 2)
    )

    # combining feature maps
    heatmap = tf.reduce_sum(
        feature_maps[0] * weights,
        axis=-1
    )

    # retaining positive contributions
    heatmap = tf.maximum(heatmap, 0)

    # normalising the heatmap
    heatmap = tf.math.divide_no_nan(
        heatmap,
        tf.reduce_max(heatmap)
    )

    return heatmap.numpy()

from matplotlib import colormaps


def overlay_heatmap(image, heatmap, alpha=0.4):

    # resizing the heatmap to match the image dimensions
    heatmap = tf.image.resize(
        heatmap[..., np.newaxis],
        (image.shape[0], image.shape[1])
    ).numpy().squeeze()

    # applying a colour map
    coloured_heatmap = colormaps["jet"](heatmap)[..., :3]

    # overlaying the heatmap onto the original image
    overlay = (
        (1 - alpha) * image +
        alpha * coloured_heatmap
    )

    return np.clip(overlay, 0, 1)