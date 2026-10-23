import pickle
import os
import tempfile
from contextlib import contextmanager

import nibabel as nib
import numpy as np
from nilearn.image import reorder_img, new_img_like

from .nilearn_custom_utils.nilearn_utils import crop_img_to
from .sitk_utils import resample_to_spacing, calculate_origin_offset


def pickle_dump(item, out_file):
    with open(out_file, "wb") as opened_file:
        pickle.dump(item, opened_file)


def pickle_load(in_file):
    with open(in_file, "rb") as opened_file:
        return pickle.load(opened_file)


@contextmanager
def atomic_output_path(out_file):
    """Publish a completed file without replacing a valid cache on failure."""
    destination = os.path.abspath(out_file)
    directory = os.path.dirname(destination)
    os.makedirs(directory, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=os.path.basename(destination) + ".",
                                              suffix=".tmp", dir=directory)
    os.close(descriptor)
    try:
        yield temporary
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)


def encode_subject_ids(subject_ids, n_samples):
    if len(subject_ids) != n_samples:
        raise ValueError("subject_ids must contain one ID per case")
    encoded = []
    for subject_id in subject_ids:
        if isinstance(subject_id, str):
            subject_id = subject_id.encode("utf-8")
        if not isinstance(subject_id, bytes):
            raise ValueError("subject_ids must contain strings or UTF-8 bytes")
        subject_id.decode("utf-8")
        encoded.append(subject_id)
    return np.asarray(encoded, dtype="S")


def validate_label_map(data, source="label map"):
    data = np.asarray(data)
    if not np.all(np.isfinite(data)) or not np.all(np.isin(data, (0, 1, 2, 4))):
        raise ValueError("{} must contain only finite BraTS labels 0, 1, 2, and 4".format(source))


def read_image_files(image_files, image_shape=None, crop=None, label_indices=None):
    """Validate original grids and labels before cropping or interpolation."""
    image_files = list(image_files)
    if not image_files:
        raise ValueError("A case must contain at least one image")
    if label_indices is None:
        label_indices = set()
    elif isinstance(label_indices, (int, np.integer)):
        label_indices = {int(label_indices)}
    else:
        label_indices = set(label_indices)
    if any(index < 0 or index >= len(image_files) for index in label_indices):
        raise ValueError("label_indices must refer to images in the case")
    original_images = [read_image(image_file) for image_file in image_files]
    reference = original_images[0]
    for index, image in enumerate(original_images):
        if len(image.shape) != 3 or image.shape != reference.shape:
            raise ValueError("Case images must share one 3D shape: {}".format(image_files[index]))
        if not np.all(np.isfinite(image.affine)) or not np.allclose(
                image.affine, reference.affine, rtol=0, atol=1e-5):
            raise ValueError("Case images must share one affine: {}".format(image_files[index]))
        if index in label_indices:
            validate_label_map(np.asarray(image.dataobj), source=image_files[index])
    image_list = []
    for index, image in enumerate(original_images):
        interpolation = "nearest" if index in label_indices else "linear"
        if crop is not None:
            image = crop_img_to(image, crop, copy=True)
        if image_shape is not None:
            image = resize(image, new_shape=image_shape, interpolation=interpolation)
        image_list.append(image)

    return image_list


def read_image(in_file, image_shape=None, interpolation='linear', crop=None):
    print("Reading: {0}".format(in_file))
    image = nib.load(os.path.abspath(in_file))
    image = fix_shape(image)
    if crop:
        image = crop_img_to(image, crop, copy=True)
    if image_shape:
        return resize(image, new_shape=image_shape, interpolation=interpolation)
    else:
        return image


def fix_shape(image):
    if image.shape[-1] == 1:
        return image.__class__(dataobj=np.squeeze(np.asanyarray(image.dataobj)), affine=image.affine)
    return image


def resize(image, new_shape, interpolation="linear"):
    image = reorder_img(image, resample=interpolation)
    zoom_level = np.divide(new_shape, image.shape)
    new_spacing = np.divide(image.header.get_zooms(), zoom_level)
    new_data = resample_to_spacing(np.asanyarray(image.dataobj), image.header.get_zooms(), new_spacing,
                                   interpolation=interpolation)
    new_affine = np.copy(image.affine)
    np.fill_diagonal(new_affine, new_spacing.tolist() + [1])
    new_affine[:3, 3] += calculate_origin_offset(new_spacing, image.header.get_zooms())
    return new_img_like(image, new_data, affine=new_affine)
