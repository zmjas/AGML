import os

import numpy as np
import tables

from .normalize import normalize_data_storage, reslice_image_set
from .utils.utils import atomic_output_path, encode_subject_ids


def create_data_file(out_file, n_channels, n_samples, image_shape):
    hdf5_file = tables.open_file(out_file, mode='w')
    try:
        filters = tables.Filters(complevel=5, complib='blosc')
        data_shape = tuple([0, n_channels] + list(image_shape))
        data_storage = hdf5_file.create_earray(hdf5_file.root, 'data', tables.Float32Atom(), shape=data_shape,
                                               filters=filters, expectedrows=n_samples)
        affine_storage = hdf5_file.create_earray(hdf5_file.root, 'affine', tables.Float32Atom(), shape=(0, 4, 4),
                                                 filters=filters, expectedrows=n_samples)
    except BaseException:
        hdf5_file.close()
        raise
    return hdf5_file, data_storage, affine_storage


def write_image_data_to_file(image_files, data_storage, image_shape, n_channels, affine_storage,
                             crop=True):
    for set_of_files in image_files:
        # Test cases contain only MR modalities; none is a discrete label map.
        images = reslice_image_set(set_of_files, image_shape, label_indices=[], crop=crop)
        subject_data = [np.asarray(image.dataobj) for image in images]
        add_data_to_storage(data_storage, affine_storage, subject_data, images[0].affine, n_channels)
    return data_storage


def add_data_to_storage(data_storage, affine_storage, subject_data, affine, n_channels):
    data_storage.append(np.asarray(subject_data[:n_channels])[np.newaxis])
    affine_storage.append(np.asarray(affine)[np.newaxis])


def write_data_to_file(testing_data_files, out_file, image_shape, subject_ids=None,
                       normalize=True, crop=True, normalization_stats=None, dataset_signature=None):
    """
    Write test MR modalities, their resized affine, and case IDs to HDF5.
    """
    n_samples = len(testing_data_files)
    if not n_samples:
        raise ValueError("No test cases were supplied")
    n_channels = len(testing_data_files[0])
    if n_channels < 1 or any(len(files) != n_channels for files in testing_data_files):
        raise ValueError("Each test case must contain the same MR modalities")
    if normalize and (normalization_stats is None or len(normalization_stats) != 2 or
                      normalization_stats[0] is None or normalization_stats[1] is None):
        raise ValueError("Test normalization requires saved training (mean, std)")
    encoded_ids = None if subject_ids is None else encode_subject_ids(subject_ids, n_samples)
    with atomic_output_path(out_file) as temporary:
        hdf5_file, data_storage, affine_storage = create_data_file(
            temporary, n_channels=n_channels, n_samples=n_samples, image_shape=image_shape)
        try:
            write_image_data_to_file(testing_data_files, data_storage, image_shape,
                                     n_channels=n_channels, affine_storage=affine_storage, crop=crop)
            if encoded_ids is not None:
                hdf5_file.create_array(hdf5_file.root, 'subject_ids', obj=encoded_ids)
            if normalize:
                mean, std = normalize_data_storage(data_storage, mean=normalization_stats[0],
                                                  std=normalization_stats[1])
                hdf5_file.root._v_attrs.normalization_mean = mean
                hdf5_file.root._v_attrs.normalization_std = std
            if dataset_signature is not None:
                hdf5_file.root._v_attrs.dataset_signature = dataset_signature
        finally:
            hdf5_file.close()
    return out_file


def open_data_file(filename, readwrite="r"):
    return tables.open_file(filename, readwrite)
