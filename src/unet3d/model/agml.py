from itertools import combinations

import numpy as np
import tensorflow as tf
from keras import backend as K
from keras.initializers import Constant, VarianceScaling
from keras.layers import Layer


LABEL_NAMES = ("WT", "TC", "ET")
PAIR_ORDER = tuple(combinations(range(len(LABEL_NAMES)), 2))


class AGMLHead(Layer):

    def __init__(self, lambda_nuclear=5e-4, lambda_group_sparse=1e-4,
                 pending_pair=None, pending_epoch=None, **kwargs):
        super(AGMLHead, self).__init__(**kwargs)
        self.lambda_nuclear = float(lambda_nuclear)
        self.lambda_group_sparse = float(lambda_group_sparse)
        if self.lambda_nuclear < 0 or self.lambda_group_sparse < 0:
            raise ValueError("AGML regularization coefficients must be non-negative")
        self.pending_pair = None if pending_pair is None else tuple(pending_pair)
        self.pending_epoch = pending_epoch  # One-based epoch when this candidate takes effect.
        if self.pending_pair is not None and self.pending_pair not in PAIR_ORDER:
            raise ValueError("Invalid pending AGML pair")
        if pending_epoch is not None and (int(pending_epoch) != pending_epoch or pending_epoch < 1):
            raise ValueError("pending_epoch must be a positive integer")
        if self.pending_pair is not None and self.pending_epoch is None:
            raise ValueError("A pending AGML pair requires its target epoch")

    def build(self, input_shape):
        if len(input_shape) != 5 or input_shape[1] != 32:
            raise ValueError("AGMLHead expects [batch, 32, depth, height, width]")
        kernel_shape = (1, 1, 1, 32, len(LABEL_NAMES))
        self.direct_weight = self.add_weight(
            name="direct_weight", shape=kernel_shape,
            initializer=VarianceScaling(scale=1.0 / 3.0, mode="fan_in", distribution="uniform"),
            trainable=True
        )
        self.shared_weight = self.add_weight(
            name="shared_weight", shape=kernel_shape, initializer="zeros", trainable=True
        )
        self.specific_weight = self.add_weight(
            name="specific_weight", shape=kernel_shape, initializer="zeros", trainable=True
        )
        self.active_mask = self.add_weight(
            name="active_mask", shape=(3,), initializer="zeros", trainable=False
        )
        self.active_pair = self.add_weight(
            name="active_pair", shape=(2,), initializer=Constant(0),
            dtype="int32", trainable=False
        )
        self.group_active = self.add_weight(
            name="group_active", shape=(1,), initializer="zeros", trainable=False
        )
        self.completed_epochs = self.add_weight(
            name="completed_epochs", shape=(1,), initializer="zeros",
            dtype="int32", trainable=False
        )
        self.best_validation_loss = self.add_weight(
            name="best_validation_loss", shape=(1,), initializer=Constant(np.inf),
            trainable=False
        )
        super(AGMLHead, self).build(input_shape)

    def effective_weight(self):
        mask = K.reshape(self.active_mask, (1, 1, 1, 1, 3))
        return (1.0 - mask) * self.direct_weight + mask * (
            self.shared_weight + self.specific_weight
        )

    def group_regularizers(self):
        shared_rows = K.permute_dimensions(K.reshape(self.shared_weight, (32, 3)), (1, 0))
        specific_rows = K.permute_dimensions(K.reshape(self.specific_weight, (32, 3)), (1, 0))
        shared_matrix = K.transpose(K.gather(shared_rows, self.active_pair))
        specific_matrix = K.transpose(K.gather(specific_rows, self.active_pair))
        nuclear = K.sum(tf.linalg.svd(shared_matrix, compute_uv=False))
        squared_norms = K.sum(K.square(specific_matrix), axis=1)
        epsilon = K.constant(1e-12, dtype=K.floatx())
        group_sparse = K.sum(K.sqrt(squared_norms + epsilon) - K.sqrt(epsilon))
        return nuclear, group_sparse

    def regularization_loss(self):
        def active_loss():
            nuclear, group_sparse = self.group_regularizers()
            return self.lambda_nuclear * nuclear + self.lambda_group_sparse * group_sparse

        return tf.cond(
            tf.greater(self.group_active[0], 0.5),
            active_loss,
            lambda: K.constant(0.0, dtype=K.floatx()),
        )

    def call(self, inputs):
        raw_logits = K.conv3d(
            inputs, self.effective_weight(), strides=(1, 1, 1),
            padding="valid", data_format="channels_first"
        )
        self.add_loss(self.regularization_loss())
        return raw_logits

    def compute_output_shape(self, input_shape):
        return (input_shape[0], 3) + tuple(input_shape[2:])

    def get_config(self):
        config = super(AGMLHead, self).get_config()
        config.update({
            "lambda_nuclear": self.lambda_nuclear,
            "lambda_group_sparse": self.lambda_group_sparse,
            "pending_pair": None if self.pending_pair is None else list(self.pending_pair),
            "pending_epoch": self.pending_epoch,
        })
        return config

    @property
    def active_pair_indices(self):
        if not self.built or not bool(K.get_value(self.group_active)[0]):
            return None
        return tuple(int(value) for value in K.get_value(self.active_pair))

    @property
    def has_active_pair(self):
        return self.active_pair_indices is not None

    @property
    def epochs_completed(self):
        return int(K.get_value(self.completed_epochs)[0])

    def mark_epoch_completed(self, count):
        K.set_value(self.completed_epochs, np.asarray((int(count),), dtype=np.int32))

    @property
    def best_val_loss(self):
        return float(K.get_value(self.best_validation_loss)[0])

    def mark_best_val_loss(self, value):
        K.set_value(self.best_validation_loss,
                    np.asarray((float(value),), dtype=K.floatx()))

    def cosine_similarities(self):
        if not self.built:
            raise RuntimeError("AGMLHead must be built before selecting a group")
        vectors = np.asarray(K.get_value(self.effective_weight()))[0, 0, 0].T
        norms = np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
        unit = vectors / norms
        return {
            pair: float(np.dot(unit[pair[0]], unit[pair[1]]))
            for pair in PAIR_ORDER
        }

    def candidate_pair(self):
        """Choose the best pair, or no group if all three similarities are negative."""
        similarities = self.cosine_similarities()
        if not all(np.isfinite(value) for value in similarities.values()):
            raise ValueError("Non-finite AGML cosine similarities")
        if all(value < 0.0 for value in similarities.values()):
            return None, similarities
        pair = max(PAIR_ORDER, key=lambda candidate: similarities[candidate])
        return pair, similarities

    def cache_candidate(self, next_epoch):
        """Save a candidate for the next one-based epoch, including an ungrouped result."""
        pair, similarities = self.candidate_pair()
        self.pending_pair = pair
        self.pending_epoch = int(next_epoch)
        return pair, similarities

    def clear_active_pair(self):
        if not self.has_active_pair:
            return False
        current = np.asarray(K.get_value(self.effective_weight())).copy()
        K.set_value(self.direct_weight, current)
        K.set_value(self.shared_weight, np.zeros_like(current))
        K.set_value(self.specific_weight, np.zeros_like(current))
        K.set_value(self.active_mask, np.zeros((3,), dtype=K.floatx()))
        K.set_value(self.active_pair, np.array((0, 0), dtype=np.int32))
        K.set_value(self.group_active, np.array((0.0,), dtype=K.floatx()))
        return True

    def set_active_pair(self, pair):
        normalized = tuple(sorted(int(index) for index in pair))
        if normalized not in PAIR_ORDER:
            raise ValueError("Invalid AGML label pair: {}".format(pair))
        if normalized == self.active_pair_indices:
            return False
        current = np.asarray(K.get_value(self.effective_weight())).copy()
        shared = np.zeros_like(current)
        for index in normalized:
            shared[..., index] = current[..., index]
        mask = np.zeros((3,), dtype=K.floatx())
        mask[list(normalized)] = 1.0
        K.set_value(self.direct_weight, current)
        K.set_value(self.shared_weight, shared)
        K.set_value(self.specific_weight, np.zeros_like(current))
        K.set_value(self.active_mask, mask)
        K.set_value(self.active_pair, np.asarray(normalized, dtype=np.int32))
        K.set_value(self.group_active, np.array((1.0,), dtype=K.floatx()))
        return True

    def apply_pair(self, pair):
       
        if pair is None:
            return self.clear_active_pair()
        return self.set_active_pair(pair)


def agml_loss(y_true, raw_logits):
   
    target = tf.cast(y_true, tf.float32)
    logits = tf.cast(raw_logits, tf.float32)
    least_squares = 0.5 * K.mean(K.square(tf.nn.sigmoid(logits) - target))

    wt, tc, et = tf.unstack(logits, axis=1)
    log_wt = tf.math.log_sigmoid(wt)
    log_tc = tf.math.log_sigmoid(tc)
    log_et = tf.math.log_sigmoid(et)
    log_pi = tf.stack((log_wt, log_wt + log_tc, log_wt + log_tc + log_et), axis=1)

    fail_wt = tf.math.log_sigmoid(-wt)
    fail_tc = log_wt + tf.math.log_sigmoid(-tc)
    fail_et = log_wt + log_tc + tf.math.log_sigmoid(-et)
    log_one_minus_pi = tf.stack((
        fail_wt,
        tf.reduce_logsumexp(tf.stack((fail_wt, fail_tc), axis=0), axis=0),
        tf.reduce_logsumexp(tf.stack((fail_wt, fail_tc, fail_et), axis=0), axis=0),
    ), axis=1)
    selected = tf.where(tf.greater(target, 0.5), log_pi, log_one_minus_pi)
    hierarchical_bce = -K.mean(selected)
    return least_squares + 0.05 * hierarchical_bce
