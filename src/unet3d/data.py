import os

import numpy as np
import tables

from .normalize import normalize_data_storage, reslice_image_set
from .utils.utils import atomic_output_path, encode_subject_ids, validate_label_map


def create_data_file(out_file, n_channels, n_samples, image_shape):
    hdf5_file = tables.open_file(out_file, mode='w')
    try:
        filters = tables.Filters(complevel=5, complib='blosc')
        data_shape = tuple([0, n_channels] + list(image_shape))
        truth_shape = tuple([0, 1] + list(image_shape))
        data_storage = hdf5_file.create_earray(hdf5_file.root, 'data', tables.Float32Atom(), shape=data_shape,
                                               filters=filters, expectedrows=n_samples)
        truth_storage = hdf5_file.create_earray(hdf5_file.root, 'truth', tables.UInt8Atom(), shape=truth_shape,
                                                filters=filters, expectedrows=n_samples)
        affine_storage = hdf5_file.create_earray(hdf5_file.root, 'affine', tables.Float32Atom(), shape=(0, 4, 4),
                                                 filters=filters, expectedrows=n_samples)
    except BaseException:
        hdf5_file.close()
        raise
    return hdf5_file, data_storage, truth_storage, affine_storage


def write_image_data_to_file(image_files, data_storage, truth_storage, image_shape, n_channels, affine_storage,
                             truth_dtype=np.uint8, crop=True):
    for set_of_files in image_files:
        images = reslice_image_set(set_of_files, image_shape, label_indices=len(set_of_files) - 1, crop=crop)
        subject_data = [np.asarray(image.dataobj) for image in images]
        add_data_to_storage(data_storage, truth_storage, affine_storage, subject_data, images[0].affine, n_channels,
                            truth_dtype)
    return data_storage, truth_storage


def add_data_to_storage(data_storage, truth_storage, affine_storage, subject_data, affine, n_channels, truth_dtype):
    validate_label_map(subject_data[n_channels])
    data_storage.append(np.asarray(subject_data[:n_channels])[np.newaxis])
    truth_storage.append(np.asarray(subject_data[n_channels], dtype=truth_dtype)[np.newaxis][np.newaxis])
    affine_storage.append(np.asarray(affine)[np.newaxis])


def write_data_to_file(training_data_files, out_file, image_shape, truth_dtype=np.uint8, subject_ids=None,
                       normalize=True, crop=True, normalization_indices=None, dataset_signature=None):
    
    n_samples = len(training_data_files)
    if not n_samples:
        raise ValueError("No training cases were supplied")
    n_channels = len(training_data_files[0]) - 1
    if n_channels < 1 or any(len(files) != n_channels + 1 for files in training_data_files):
        raise ValueError("Each training case must contain the same MR modalities followed by its label map")
    encoded_ids = None if subject_ids is None else encode_subject_ids(subject_ids, n_samples)
    with atomic_output_path(out_file) as temporary:
        hdf5_file, data_storage, truth_storage, affine_storage = create_data_file(
            temporary, n_channels=n_channels, n_samples=n_samples, image_shape=image_shape)
        try:
            write_image_data_to_file(training_data_files, data_storage, truth_storage, image_shape,
                                     truth_dtype=truth_dtype, n_channels=n_channels,
                                     affine_storage=affine_storage, crop=crop)
            if encoded_ids is not None:
                hdf5_file.create_array(hdf5_file.root, 'subject_ids', obj=encoded_ids)
            if normalize:
                mean, std = normalize_data_storage(data_storage, fit_indices=normalization_indices)
                hdf5_file.root._v_attrs.normalization_mean = mean
                hdf5_file.root._v_attrs.normalization_std = std
            if dataset_signature is not None:
                hdf5_file.root._v_attrs.dataset_signature = dataset_signature
        finally:
            hdf5_file.close()
    return out_file


def open_data_file(filename, readwrite="r"):
    return tables.open_file(filename, readwrite)
