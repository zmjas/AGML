from keras import backend as K
from keras.layers import Conv3D, LeakyReLU
from keras.layers.merge import concatenate
from keras_contrib.layers.normalization.instancenormalization import InstanceNormalization


K.set_image_data_format("channels_first")

def create_convolution_block(input_layer, n_filters, kernel=(3, 3, 3),
                             padding="same", strides=(1, 1, 1)):
    layer = Conv3D(n_filters, kernel, padding=padding, strides=strides)(input_layer)
    layer = InstanceNormalization(axis=1)(layer)
    return LeakyReLU()(layer)
