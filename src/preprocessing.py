import tensorflow as tf
from tensorflow.keras import layers

IMG_HEIGHT = 256
IMG_WIDTH = 384
BATCH_SIZE = 16
SEED = 42


# defining data augmentation
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.10),
    layers.RandomZoom(0.05)
])


# preprocessing individual images
def preprocess_image(file_path, label):

    image = tf.io.read_file(file_path)
    image = tf.io.decode_jpeg(image, channels=3)

    image = tf.image.resize(
        image,
        [IMG_HEIGHT, IMG_WIDTH],
        method="lanczos3",
        antialias=True
    )

    image = tf.clip_by_value(image, 0.0, 255.0)
    image = image / 255.0

    return image, label


# creating preprocessed datasets
def create_dataset(dataframe, training=False):

    dataset = tf.data.Dataset.from_tensor_slices(
        (
            dataframe["file_path"].values,
            dataframe["label"].values
        )
    )

    if training:
        dataset = dataset.shuffle(
            buffer_size=len(dataframe),
            seed=SEED
        )

    dataset = dataset.map(
        preprocess_image,
        num_parallel_calls=2
    )

    if training:
        dataset = dataset.map(
            lambda image, label: (
                data_augmentation(image, training=True),
                label
            )
        )

    dataset = dataset.batch(BATCH_SIZE)
    dataset = dataset.prefetch(1)

    return dataset