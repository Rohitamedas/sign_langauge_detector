import tensorflow as tf

def custom_load_model(model_path):
    # Handle custom objects if needed
    custom_objects = {
        'DepthwiseConv2D': tf.keras.layers.DepthwiseConv2D
    }
    model = tf.keras.models.load_model(model_path, custom_objects=custom_objects)
    return model
model_path = 'Model/keras_model.h5'
model = custom_load_model(model_path)