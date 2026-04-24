import tensorflow as tf
from cvzone.ClassificationModule import Classifier
from tensorflow.keras.models import load_model as keras_load_model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import SparseCategoricalCrossentropy
from tensorflow.keras.metrics import SparseCategoricalAccuracy

# Custom DepthwiseConv2D if needed
class CustomDepthwiseConv2D(tf.keras.layers.DepthwiseConv2D):
    def __init__(self, **kwargs):
        kwargs.pop('groups', None)  # Remove unsupported argument
        super().__init__(**kwargs)

# Custom load model function
def custom_load_model(model_path):
    custom_objects = {
        'DepthwiseConv2D': CustomDepthwiseConv2D
    }
    return keras_load_model(model_path, custom_objects=custom_objects)

# Example usage
if __name__ == "__main__":
    model_path = "Model/keras_model.h5"
    labels_path = "Model/labels.txt"
    classifier = Classifier(model_path, labels_path)
    
    # Load and compile the model
    model = custom_load_model(model_path)
    model.compile(
        optimizer=Adam(),
        loss=SparseCategoricalCrossentropy(),
        metrics=[SparseCategoricalAccuracy()]
    )
    
    # Example image for prediction
    image = np.ones((300, 300, 3), dtype=np.uint8)
    prediction = classifier.predict(image)
    print(prediction)
