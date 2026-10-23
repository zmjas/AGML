import numpy as np
from nilearn.image import new_img_like

from unet3d.utils.utils import read_image_files
from .utils import crop_img


def get_cropping_parameters(in_files):
    foreground = get_foreground_from_set_of_files(in_files, return_image=True)
    return crop_img(foreground, return_slices=True, copy=True)


def reslice_image_set(in_files, image_shape, label_indices=None, crop=False):
    in_files = list(in_files)
    if label_indices is None:
        label_indices = set()
    elif isinstance(label_indices, (int, np.integer)):
        label_indices = {int(label_indices)}
    else:
        label_indices = set(label_indices)
    if crop:
        modality_files = [path for index, path in enumerate(in_files) if index not in label_indices]
        if not modality_files:
            raise ValueError("Foreground cropping requires an MR modality")
        crop_slices = get_cropping_parameters(modality_files)
    else:
        crop_slices = None
    return read_image_files(in_files, image_shape=image_shape,
                            crop=crop_slices, label_indices=label_indices)


def get_foreground_from_set_of_files(set_of_files, background_value=0, tolerance=0.00001, return_image=False):
    for i, image in enumerate(read_image_files(set_of_files)):
        data = np.asarray(image.dataobj)
        is_foreground = np.logical_or(data < (background_value - tolerance),
                                      data > (background_value + tolerance))
        if i == 0:
            foreground = np.zeros(is_foreground.shape, dtype=np.uint8)

        foreground[is_foreground] = 1
    if return_image:
        return new_img_like(image, foreground)
    else:
        return foreground


def normalize_data(data, mean, std):
    data -= mean[:, np.newaxis, np.newaxis, np.newaxis]
    data /= std[:, np.newaxis, np.newaxis, np.newaxis]
    return data


def normalize_data_storage(data_storage, fit_indices=None, mean=None, std=None):
    if (mean is None) != (std is None):
        raise ValueError("Normalization mean and std must be supplied together")
    if mean is not None and fit_indices is not None:
        raise ValueError("Supply fit_indices or saved normalization statistics, not both")
    if mean is None:
        indices = np.asarray(list(range(data_storage.shape[0])) if fit_indices is None else list(fit_indices))
        if (indices.ndim != 1 or indices.size == 0 or
                not np.issubdtype(indices.dtype, np.integer) or
                np.any(indices < 0) or np.any(indices >= data_storage.shape[0]) or
                np.unique(indices).size != indices.size):
            raise ValueError("fit_indices must contain unique valid case indices")
        means = list()
        stds = list()
        for index in indices:
            data = data_storage[int(index)]
            means.append(data.mean(axis=(1, 2, 3)))
            stds.append(data.std(axis=(1, 2, 3)))
        mean = np.asarray(means).mean(axis=0)
        std = np.asarray(stds).mean(axis=0)
    mean = np.asarray(mean, dtype=np.float32)
    std = np.asarray(std, dtype=np.float32)
    expected_shape = (data_storage.shape[1],)
    if (mean.shape != expected_shape or std.shape != expected_shape or
            not np.all(np.isfinite(mean)) or not np.all(np.isfinite(std)) or np.any(std <= 0)):
        raise ValueError("Normalization statistics must be finite channel vectors with positive std")
    for index in range(data_storage.shape[0]):
        data_storage[index] = normalize_data(data_storage[index], mean, std)
    return mean, std


