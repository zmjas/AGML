from keras.layers import Input, Add, UpSampling3D, SpatialDropout3D, Conv3D
from keras.engine import Model
from keras.optimizers import Adam

from .agml import AGMLHead, agml_loss
from .blocks import create_convolution_block, concatenate


def build_agml_model(input_shape=(4, 128, 128, 128), n_base_filters=16, depth=5,
                     dropout_rate=0.3, n_labels=3, optimizer=Adam,
                     initial_learning_rate=5e-4): 
   
    inputs = Input(input_shape)

    current_layer = inputs
    # 创建一个空列表，用于保存每个编码器层级的输出特征。
    level_output_layers = list()
    # 创建另一个空列表，用于保存每个层级对应的卷积核数量。
    level_filters = list()
    for level_number in range(depth):
        n_level_filters = (2 ** level_number) * n_base_filters
        level_filters.append(n_level_filters)

        if current_layer is inputs:
            in_conv = create_convolution_block(current_layer, n_level_filters)
        else:
            in_conv = create_convolution_block(current_layer, n_level_filters, strides=(2, 2, 2))

        context_output_layer = create_context_module(in_conv, n_level_filters, dropout_rate=dropout_rate)
        summation_layer = Add()([in_conv, context_output_layer])
        level_output_layers.append(summation_layer)
        current_layer = summation_layer

    for level_number in range(depth - 2, -1, -1):
        up_sampling = create_up_sampling_module(current_layer, level_filters[level_number])
        concatenation_layer = concatenate([level_output_layers[level_number], up_sampling], axis=1)
        localization_output = create_localization_module(concatenation_layer, level_filters[level_number])
        current_layer = localization_output

    if n_labels != 3:
        raise ValueError("AGML requires three output channels ordered WT, TC, ET")
    features_32 = Conv3D(32, (1, 1, 1), name="agml_projection")(current_layer)
    raw_logits = AGMLHead(name="agml_head")(features_32)
    model = Model(inputs=inputs, outputs=raw_logits)
    model.compile(optimizer=optimizer(lr=initial_learning_rate), loss=agml_loss)
    return model


def create_localization_module(input_layer, n_filters):
    convolution1 = create_convolution_block(input_layer, n_filters)
    convolution2 = create_convolution_block(convolution1, n_filters, kernel=(1, 1, 1))
    return convolution2


def create_up_sampling_module(input_layer, n_filters, size=(2, 2, 2)):
    up_sample = UpSampling3D(size=size)(input_layer)
    convolution = create_convolution_block(up_sample, n_filters)
    return convolution


def create_context_module(input_layer, n_level_filters, dropout_rate=0.3, data_format="channels_first"):
    convolution1 = create_convolution_block(input_layer=input_layer, n_filters=n_level_filters)
    dropout = SpatialDropout3D(rate=dropout_rate, data_format=data_format)(convolution1)
    convolution2 = create_convolution_block(input_layer=dropout, n_filters=n_level_filters)
    return convolution2
