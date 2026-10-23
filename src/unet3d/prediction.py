import itertools
import os

import nibabel as nib
import numpy as np
import tables
from nilearn.image import resample_to_img
from brats_dataset import resolve_case_file

from .augment import generate_permutation_keys, permute_data, reverse_permute_data
from .training import load_agml_model


def hierarchical_probabilities(logits):
    """Convert raw AGML head logits to nested WT, TC, ET probabilities."""
    logits = np.asarray(logits, dtype=np.float32)
    if logits.ndim != 5 or logits.shape[1] != 3:
        raise ValueError("Expected raw AGML logits with shape (batch, 3, x, y, z)")
    probabilities = np.exp(-np.logaddexp(0.0, -logits))
    probabilities[:, 1] *= probabilities[:, 0]
    probabilities[:, 2] *= probabilities[:, 1]
    return probabilities


def get_prediction_labels(prediction, threshold=0.5, labels=None):
    """Decode nested WT/TC/ET probabilities to BraTS labels 0/1/2/4."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be in [0, 1]")
    if labels is not None and tuple(labels) != (1, 2, 4):
        raise ValueError("AGML inference expects BraTS labels (1, 2, 4)")
    probabilities = np.asarray(prediction)
    if probabilities.ndim != 5 or probabilities.shape[1] != 3:
        raise ValueError("Expected WT/TC/ET probabilities with shape (batch, 3, x, y, z)")
    label_arrays = []
    for sample in probabilities:
        label_map = np.zeros(sample.shape[1:], dtype=np.uint8)
        label_map[sample[0] > threshold] = 2  # WT excluding TC: edema
        label_map[sample[1] > threshold] = 1  # TC excluding ET: NET/NCR
        label_map[sample[2] > threshold] = 4  # enhancing tumor
        label_arrays.append(label_map)
    return label_arrays


def _patch_shape(model):
    input_shape = model.input_shape
    if isinstance(input_shape, list):
        raise ValueError("AGML inference expects one model input")
    shape = input_shape[-3:]
    if len(shape) != 3 or any(dim is None for dim in shape):
        raise ValueError("The model must have a fixed 3D spatial input shape")
    return tuple(int(dim) for dim in shape)


def _patch_starts(image_length, patch_length, overlap):
    if overlap < 0 or overlap >= patch_length:
        raise ValueError("overlap must be nonnegative and smaller than the patch size")
    final_start = max(image_length - patch_length, 0)
    starts = list(range(0, final_start + 1, patch_length - overlap))
    if starts[-1] != final_start:
        starts.append(final_start)
    return starts


def patch_wise_prediction(model, data, overlap=0, batch_size=1, permute=False):
    """Predict one case in patches and average overlapping probabilities."""
    data = np.asarray(data)
    if data.ndim != 5 or data.shape[0] != 1:
        raise ValueError("Expected a single case with shape (1, channels, x, y, z)")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    patch_shape = _patch_shape(model)
    spatial_shape = data.shape[-3:]
    if any(length < 1 for length in spatial_shape):
        raise ValueError("Input image dimensions must be positive")
    if isinstance(overlap, (int, np.integer)):
        overlap = (int(overlap),) * 3
    if len(overlap) != 3:
        raise ValueError("overlap must be an integer or a three-element sequence")
    starts = [_patch_starts(length, patch, int(axis_overlap))
              for length, patch, axis_overlap in zip(spatial_shape, patch_shape, overlap)]
    indices = list(itertools.product(*starts))
    totals = np.zeros((3,) + spatial_shape, dtype=np.float32)
    counts = np.zeros(spatial_shape, dtype=np.float32)

    for offset in range(0, len(indices), batch_size):
        batch_indices = indices[offset:offset + batch_size]
        patches = []
        for index in batch_indices:
            slices = tuple(slice(start, min(start + size, length))
                           for start, size, length in zip(index, patch_shape, spatial_shape))
            patch = data[(0, slice(None)) + slices]
            pad = [(0, 0)] + [(0, size - patch.shape[axis + 1])
                              for axis, size in enumerate(patch_shape)]
            patches.append(np.pad(patch, pad, mode="edge"))
        predicted = predict(model, np.asarray(patches), permute=permute)
        if predicted.ndim != 5 or predicted.shape[0] != len(batch_indices) or predicted.shape[1] != 3:
            raise ValueError("The AGML model must produce one (batch, 3, x, y, z) probability array")
        for index, patch_probabilities in zip(batch_indices, predicted):
            lengths = tuple(min(size, length - start)
                            for start, size, length in zip(index, patch_shape, spatial_shape))
            out_slices = tuple(slice(start, start + length) for start, length in zip(index, lengths))
            patch_slices = tuple(slice(0, length) for length in lengths)
            totals[(slice(None),) + out_slices] += patch_probabilities[(slice(None),) + patch_slices]
            counts[out_slices] += 1
    if np.any(counts == 0):
        raise RuntimeError("Patch prediction left voxels uncovered")
    return totals / counts[np.newaxis]


def prediction_to_image(prediction, affine, label_map=False, threshold=0.5, labels=None):
    if label_map:
        if np.shape(prediction)[0] != 1:
            raise ValueError("prediction_to_image expects one case")
        return nib.Nifti1Image(get_prediction_labels(prediction, threshold, labels)[0], affine)
    return multi_class_prediction(np.asarray(prediction), affine)


def multi_class_prediction(probabilities, affine):
    if probabilities.shape[0] != 1 or probabilities.shape[1] != 3:
        raise ValueError("Expected one case of WT/TC/ET probabilities")
    return [nib.Nifti1Image(probabilities[0, channel], affine) for channel in range(3)]


def run_inference_case(data_index, output_dir, model, data_file, training_modalities,
                        output_label_map=False, threshold=0.5, labels=None, overlap=16,
                        permute=False, test_dir=None):
    """Predict one HDF5 case and write its segmentation or probability volumes."""
    affine = data_file.root.affine[data_index]
    test_data = np.asarray([data_file.root.data[data_index]])
    patch_shape = _patch_shape(model)
    if patch_shape == test_data.shape[-3:]:
        prediction = predict(model, test_data, permute=permute)
    else:
        prediction = patch_wise_prediction(model, test_data, overlap=overlap,
                                           permute=permute)[np.newaxis]
    images = prediction_to_image(prediction, affine, label_map=output_label_map,
                                 threshold=threshold, labels=labels)
    if not isinstance(images, list):
        images = [images]

    subject_id = os.path.basename(output_dir)
    if test_dir is not None:
        reference_modality = "t1ce" if "t1ce" in training_modalities else training_modalities[0]
        reference_file = resolve_case_file(test_dir, subject_id, reference_modality)
        interpolation = "nearest" if output_label_map else "continuous"
        images = [resample_to_img(image, reference_file, interpolation=interpolation)
                  for image in images]

    if output_label_map:
        image = images[0]
        label_map = np.rint(np.asarray(image.dataobj)).astype(np.uint8)
        out_file = os.path.join(os.path.dirname(output_dir), subject_id + ".nii.gz")
        nib.Nifti1Image(label_map, image.affine, image.header).to_filename(out_file)
    else:
        os.makedirs(output_dir, exist_ok=True)
        for channel, image in enumerate(images):
            image.to_filename(os.path.join(output_dir,
                                           "prediction_{}.nii.gz".format(channel + 1)))


def run_inference_cases(data_indices, model_file, training_modalities, labels, hdf5_file,
                         output_label_map=False, output_dir=".", threshold=0.5, overlap=16,
                         permute=False, test_dir=None):
    model = load_agml_model(model_file)
    os.makedirs(output_dir, exist_ok=True)
    data_file = tables.open_file(hdf5_file, "r")
    try:
        for index in data_indices:
            if "subject_ids" in data_file.root:
                subject_id = data_file.root.subject_ids[index]
                if isinstance(subject_id, bytes):
                    subject_id = subject_id.decode("utf-8")
            else:
                subject_id = "validation_case_{}".format(index)
            case_directory = os.path.join(output_dir, subject_id)
            run_inference_case(data_index=index, output_dir=case_directory, model=model,
                                data_file=data_file, training_modalities=training_modalities,
                                output_label_map=output_label_map, labels=labels,
                                threshold=threshold, overlap=overlap, permute=permute,
                                test_dir=test_dir)
    finally:
        data_file.close()


def predict(model, data, permute=False):
    if permute:
        return np.asarray([predict_with_permutations(model, sample) for sample in data])
    output = model.predict(data)
    if isinstance(output, list):
        raise ValueError("The AGML model must have one logits output")
    return hierarchical_probabilities(output)


def predict_with_permutations(model, data):
    predictions = []
    for permutation_key in generate_permutation_keys():
        temp_data = permute_data(data, permutation_key)[np.newaxis]
        output = model.predict(temp_data)
        if isinstance(output, list):
            raise ValueError("The AGML model must have one logits output")
        probabilities = hierarchical_probabilities(output)
        predictions.append(reverse_permute_data(probabilities[0], permutation_key))
    return np.mean(predictions, axis=0)
