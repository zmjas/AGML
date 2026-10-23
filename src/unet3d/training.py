import warnings

import numpy as np
from keras import backend as K
from keras.callbacks import Callback, ModelCheckpoint, ReduceLROnPlateau
from keras.models import load_model
from keras.optimizers import Adam
from keras_contrib.layers.normalization.instancenormalization import InstanceNormalization

from unet3d.model.agml import AGMLHead, agml_loss


LABEL_NAMES = ("WT", "TC", "ET")


def _reset_head_adam_slots(model, head):
    optimizer = model.optimizer
    if not isinstance(optimizer, Adam):
        return
    parameters = getattr(model, "_collected_trainable_weights", None)
    if parameters is None:
        parameters = model.trainable_weights
    parameters = list(parameters)
    count = len(parameters)
    weights = list(optimizer.weights)
    if len(weights) not in (1 + 2 * count, 1 + 3 * count):
        raise RuntimeError("Unexpected Adam slot layout; cannot safely update AGML group")
    slot_groups = (len(weights) - 1) // count
    assignments = []
    for head_weight in head.trainable_weights:
        matches = [index for index, parameter in enumerate(parameters)
                   if parameter is head_weight]
        if len(matches) != 1:
            raise RuntimeError("AGML head weight was not found in the compiled optimizer")
        parameter_index = matches[0]
        for group in range(slot_groups):
            slot = weights[1 + group * count + parameter_index]
            assignments.append((slot, np.zeros_like(K.get_value(slot))))
    K.batch_set_value(assignments)


class AGMLGroupCallback(Callback):
    """Calculate at each epoch's start; apply the saved result one epoch later."""

    def __init__(self, warmup_epochs=50):
        super(AGMLGroupCallback, self).__init__()
        if int(warmup_epochs) != warmup_epochs or warmup_epochs < 1:
            raise ValueError("warmup_epochs must be a positive integer")
        self.warmup_epochs = int(warmup_epochs)

    def on_epoch_begin(self, epoch, logs=None):
        head = self.model.get_layer("agml_head")
        epoch_number = epoch + 1
        if epoch_number <= self.warmup_epochs:
            if head.clear_active_pair():
                _reset_head_adam_slots(self.model, head)
            head.pending_pair = None
            head.pending_epoch = None
            if epoch_number == self.warmup_epochs:
                self._calculate_candidate(head, epoch_number + 1)
            return

        if head.pending_epoch is None:
            # Old checkpoints cannot recover the prior epoch-start decision.
            warnings.warn("Checkpoint has no pending AGML candidate; keeping its current "
                          "group for epoch {} and rebuilding the candidate for epoch {}."
                          .format(epoch_number, epoch_number + 1), RuntimeWarning)
        elif head.pending_epoch != epoch_number:
            raise ValueError("Pending AGML candidate targets epoch {}, but training starts "
                             "epoch {}".format(head.pending_epoch, epoch_number))
        elif head.apply_pair(head.pending_pair):
            _reset_head_adam_slots(self.model, head)

        pair = head.active_pair_indices
        if pair is None:
            print("AGML epoch {}: no group; least squares + hierarchical loss only"
                  .format(epoch_number))
        else:
            print("AGML epoch {}: active group {}-{}".format(
                epoch_number, LABEL_NAMES[pair[0]], LABEL_NAMES[pair[1]]))
        self._calculate_candidate(head, epoch_number + 1)

    @staticmethod
    def _calculate_candidate(head, next_epoch):
        pair, similarities = head.cache_candidate(next_epoch)
        values = ", ".join("{}-{}={:.6f}".format(LABEL_NAMES[a], LABEL_NAMES[b], value)
                           for (a, b), value in sorted(similarities.items()))
        name = "no group (all < 0)" if pair is None else "{}-{}".format(
            LABEL_NAMES[pair[0]], LABEL_NAMES[pair[1]])
        print("AGML cosine similarities: {}; candidate for epoch {}: {}".format(
            values, next_epoch, name))


class AGMLEpochState(Callback):
    """Record the completed epoch in the model before any checkpoint saves."""

    def on_epoch_end(self, epoch, logs=None):
        head = self.model.get_layer("agml_head")
        head.mark_epoch_completed(epoch + 1)
        if logs is not None and "val_loss" in logs:
            value = float(logs["val_loss"])
            if np.isfinite(value) and value < head.best_val_loss:
                head.mark_best_val_loss(value)


class AGMLBestCheckpoint(ModelCheckpoint):
    """Preserve the best validation loss when training resumes."""

    def set_model(self, model):
        super(AGMLBestCheckpoint, self).set_model(model)
        self.best = model.get_layer("agml_head").best_val_loss


def get_callbacks(model_file, learning_rate_drop=0.1,
                  learning_rate_patience=30, verbosity=1,
                  warmup_epochs=50):
    callbacks = [
        AGMLGroupCallback(warmup_epochs=warmup_epochs),
        AGMLEpochState(),
        AGMLBestCheckpoint(model_file, save_best_only=True, monitor="val_loss"),
    ]
    callbacks.append(ReduceLROnPlateau(factor=learning_rate_drop,
                                       patience=learning_rate_patience,
                                       verbose=verbosity, monitor="val_loss"))
    return callbacks


def load_agml_model(model_file):
    custom_objects = {
        "AGMLHead": AGMLHead,
        "agml_loss": agml_loss,
        "InstanceNormalization": InstanceNormalization,
    }
    model = load_model(model_file, custom_objects=custom_objects)
    if not isinstance(model.get_layer("agml_head"), AGMLHead):
        raise ValueError("Checkpoint is not an AGML model: {}".format(model_file))
    return model


def train_model(model, model_file, training_generator, validation_generator,
                steps_per_epoch, validation_steps, learning_rate_drop=0.1, n_epochs=450,
                learning_rate_patience=30, warmup_epochs=50, initial_epoch=0):
    if steps_per_epoch <= 0 or validation_steps <= 0:
        raise ValueError("Training and validation each require at least one batch")
    if initial_epoch < 0 or n_epochs <= 0:
        raise ValueError("initial_epoch must be nonnegative and n_epochs must be positive")
    if initial_epoch >= n_epochs:
        print("Checkpoint already completed {} epochs; target {} has been reached."
              .format(initial_epoch, n_epochs))
        return None
    callbacks = get_callbacks(
        model_file,
        learning_rate_drop=learning_rate_drop,
        learning_rate_patience=learning_rate_patience,
        warmup_epochs=warmup_epochs)
    return model.fit_generator(
        generator=training_generator,
        steps_per_epoch=steps_per_epoch,
        initial_epoch=initial_epoch,
        epochs=n_epochs,
        validation_data=validation_generator,
        validation_steps=validation_steps,
        callbacks=callbacks, workers=0, use_multiprocessing=False)
