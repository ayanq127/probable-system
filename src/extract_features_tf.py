import numpy as np
from keras.applications.vgg16 import VGG16, preprocess_input
from keras.preprocessing.image import load_img, img_to_array
from keras.models import Model

# Load VGG16 model + remove final classification layers
_vgg_model = None


def _get_vgg_model():
    global _vgg_model
    if _vgg_model is None:
        base_model = VGG16(weights='imagenet')
        # We'll use the second-to-last layer (fc2) as features
        _vgg_model = Model(inputs=base_model.input, outputs=base_model.get_layer('fc2').output)
    return _vgg_model


def extract_features(image_path):
    """
    Loads an image and returns a 4096-dim feature vector using VGG16 fc2 layer.
    :param image_path: path to image file
    :return: numpy array shape (1, 4096)
    """
    model = _get_vgg_model()
    img = load_img(image_path, target_size=(224, 224))
    arr = img_to_array(img)
    arr = np.expand_dims(arr, axis=0)
    arr = preprocess_input(arr)
    features = model.predict(arr)
    return features
