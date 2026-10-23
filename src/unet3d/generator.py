import os
import copy
from random import shuffle
import itertools

import numpy as np

from .utils import pickle_dump, pickle_load
from .utils.patches import compute_patch_indices, get_random_nd_index, get_patch_from_3d_data
from .augment import augment_data, random_permutation_x_y


# 划分训练集与验证集，分别创建数据生成器，并计算每轮训练和验证的步数。
def get_training_and_validation_generators(data_file, batch_size, n_labels, training_keys_file, validation_keys_file,
                                           data_split=0.8, overwrite=False, labels=None, augment=False,
                                           augment_flip=True, augment_distortion_factor=0.25, patch_shape=None,
                                           validation_patch_overlap=0, training_patch_start_offset=None,
                                           validation_batch_size=None, skip_blank=True, permute=False,
                                           training_indices=None, validation_indices=None,
                                           data_workers=0, prefetch_batches=4, data_timeout_seconds=180):
    if not validation_batch_size:
        validation_batch_size = batch_size

    if (training_indices is None) != (validation_indices is None):
        raise ValueError("Supply both training_indices and validation_indices")
    if training_indices is not None:
        training_list, validation_list = list(training_indices), list(validation_indices)
        combined = training_list + validation_list
        if (not training_list or not validation_list or
                len(set(combined)) != len(combined) or
                any(not isinstance(index, (int, np.integer)) or index < 0 or
                    index >= data_file.root.data.shape[0] for index in combined)):
            raise ValueError("Training and validation indices must be nonempty, valid, unique, and disjoint")
    else:
        training_list, validation_list = get_validation_split(
            data_file, data_split=data_split, overwrite=overwrite,
            training_file=training_keys_file, validation_file=validation_keys_file)

    if not isinstance(data_workers, (int, np.integer)) or isinstance(data_workers, bool) or data_workers < 0:
        raise ValueError("data_workers must be a nonnegative integer")
    if data_workers:
        if patch_shape is not None or skip_blank:
            raise ValueError("Parallel loading requires full volumes and skip_blank=False")
        from .prefetch import SpawnBatchGenerator
        training_generator = SpawnBatchGenerator(
            data_file.filename, training_list,
            batch_size=batch_size, n_labels=n_labels, labels=labels,
            augment=augment, augment_flip=augment_flip,
            augment_distortion_factor=augment_distortion_factor,
            permute=permute, workers=int(data_workers),
            prefetch_batches=prefetch_batches, timeout_seconds=data_timeout_seconds,
        )
        print("Data pipeline: {} CPU processes (spawn), at most {} prefetched batches; "
              "validation reads in the main process".format(data_workers, prefetch_batches), flush=True)
    else:
        training_generator = data_generator(data_file, training_list,
                                        batch_size=batch_size,
                                        n_labels=n_labels,
                                        labels=labels,
                                        augment=augment,
                                        augment_flip=augment_flip,
                                        augment_distortion_factor=augment_distortion_factor,
                                        patch_shape=patch_shape,
                                        patch_overlap=0,
                                        patch_start_offset=training_patch_start_offset,
                                        skip_blank=skip_blank,
                                        permute=permute)
    validation_generator = data_generator(data_file, validation_list,
                                          batch_size=validation_batch_size,
                                          n_labels=n_labels,
                                          labels=labels,
                                          patch_shape=patch_shape,
                                          patch_overlap=validation_patch_overlap,
                                          skip_blank=False,
                                          shuffle_index_list=False)

    # Set the number of training and testing samples per epoch correctly
    num_training_steps = get_number_of_steps(get_number_of_patches(data_file, training_list, patch_shape,
                                                                   skip_blank=skip_blank,
                                                                   patch_start_offset=training_patch_start_offset,
                                                                   patch_overlap=0), batch_size)
    print("Number of training steps: ", num_training_steps)

    num_validation_steps = get_number_of_steps(get_number_of_patches(data_file, validation_list, patch_shape,
                                                                     skip_blank=False,
                                                                     patch_overlap=validation_patch_overlap),
                                               validation_batch_size)
    print("Number of validation steps: ", num_validation_steps)

    return training_generator, validation_generator, num_training_steps, num_validation_steps


def get_number_of_steps(n_samples, batch_size):
    if batch_size < 1 or n_samples < 0:
        raise ValueError("batch_size must be positive and n_samples must be nonnegative")
    return (n_samples + batch_size - 1) // batch_size


# 创建或读取训练集、验证集的样本编号，并用 Pickle 文件保存划分结果。
def get_validation_split(data_file, training_file, validation_file, data_split=0.8, overwrite=False):
    if overwrite or not os.path.exists(training_file):
        print("Creating validation split...")
        nb_samples = data_file.root.data.shape[0]
        sample_list = list(range(nb_samples))
        training_list, validation_list = split_list(sample_list, split=data_split)
        pickle_dump(training_list, training_file)
        pickle_dump(validation_list, validation_file)
        return training_list, validation_list
    else:
        print("Loading previous validation split...")
        return pickle_load(training_file), pickle_load(validation_file)


# 随机打乱列表，再按照指定比例拆分为训练部分和测试/验证部分
def split_list(input_list, split=0.8, shuffle_list=True):
    if shuffle_list:
        shuffle(input_list)
    n_training = int(len(input_list) * split)
    training = input_list[:n_training]
    testing = input_list[n_training:]
    return training, testing


# 持续读取数据，按批次组织输入图像和标签，供模型训练或验证使用。
def data_generator(data_file, index_list, batch_size=1, n_labels=1, labels=None, augment=False, augment_flip=True,
                   augment_distortion_factor=0.25, patch_shape=None, patch_overlap=0, patch_start_offset=None,
                   shuffle_index_list=True, skip_blank=True, permute=False):
    orig_index_list = index_list
    while True:
        x_list = list()
        y_list = list()
        if patch_shape:
            index_list = create_patch_index_list(orig_index_list, data_file.root.data.shape[-3:], patch_shape,
                                                 patch_overlap, patch_start_offset)
        else:
            index_list = copy.copy(orig_index_list)

        if shuffle_index_list:
            shuffle(index_list)
        while len(index_list) > 0:
            index = index_list.pop()
            add_data(x_list, y_list, data_file, index, augment=augment, augment_flip=augment_flip,
                     augment_distortion_factor=augment_distortion_factor, patch_shape=patch_shape,
                     skip_blank=skip_blank, permute=permute)
            if len(x_list) == batch_size or (len(index_list) == 0 and len(x_list) > 0):
                yield convert_data(x_list, y_list, n_labels=n_labels, labels=labels)
                x_list = list()
                y_list = list()


def get_number_of_patches(data_file, index_list, patch_shape=None, patch_overlap=0, patch_start_offset=None,
                          skip_blank=True):
    if patch_shape:
        index_list = create_patch_index_list(index_list, data_file.root.data.shape[-3:], patch_shape, patch_overlap,
                                             patch_start_offset)
        count = 0
        for index in index_list:
            x_list = list()
            y_list = list()
            add_data(x_list, y_list, data_file, index, skip_blank=skip_blank, patch_shape=patch_shape)
            if len(x_list) > 0:
                count += 1
        return count
    else:
        return len(index_list)


def create_patch_index_list(index_list, image_shape, patch_shape, patch_overlap, patch_start_offset=None):
    patch_index = list()
    for index in index_list:
        if patch_start_offset is not None:
            random_start_offset = np.negative(get_random_nd_index(patch_start_offset))
            patches = compute_patch_indices(image_shape, patch_shape, overlap=patch_overlap, start=random_start_offset)
        else:
            patches = compute_patch_indices(image_shape, patch_shape, overlap=patch_overlap)
        patch_index.extend(itertools.product([index], patches))
    return patch_index


def add_data(x_list, y_list, data_file, index, augment=False, augment_flip=False, augment_distortion_factor=0.25,
             patch_shape=False, skip_blank=True, permute=False):
    data, truth = get_data_from_file(data_file, index, patch_shape=patch_shape)
    if augment:
        if patch_shape is not None:
            affine = data_file.root.affine[index[0]]
        else:
            affine = data_file.root.affine[index]
        data, truth = augment_data(data, truth, affine, flip=augment_flip, scale_deviation=augment_distortion_factor)

    if permute:
        if data.shape[-3] != data.shape[-2] or data.shape[-2] != data.shape[-1]:
            raise ValueError("To utilize permutations, data array must be in 3D cube shape with all dimensions having "
                             "the same length.")
        data, truth = random_permutation_x_y(data, truth[np.newaxis])
    else:
        truth = truth[np.newaxis]

    if not skip_blank or np.any(truth != 0):
        x_list.append(data)
        y_list.append(truth)


def get_data_from_file(data_file, index, patch_shape=None):
    if patch_shape:
        index, patch_index = index
        data, truth = get_data_from_file(data_file, index, patch_shape=None)
        x = get_patch_from_3d_data(data, patch_shape, patch_index)
        y = get_patch_from_3d_data(truth, patch_shape, patch_index)
    else:
        x, y = data_file.root.data[index], data_file.root.truth[index, 0]
    return x, y


def convert_data(x_list, y_list, n_labels=1, labels=None):
    x = np.asarray(x_list)
    y = np.asarray(y_list)
    y = get_multi_class_labels(y, n_labels=n_labels, labels=labels)
    return x, y


def get_multi_class_labels(data, n_labels, labels=None):
    if n_labels != 3 or (labels is not None and tuple(labels) != (1, 2, 4)):
        raise ValueError("AGML expects three WT/TC/ET channels and BraTS labels (1, 2, 4)")
    if data.ndim != 5 or data.shape[1] != 1:
        raise ValueError("Expected BraTS label maps with shape (batch, 1, x, y, z)")
    label_map = data[:, 0]
    if not np.all(np.isin(label_map, (0, 1, 2, 4))):
        raise ValueError("BraTS label maps must contain only 0, 1, 2, and 4")
    wt = label_map != 0
    tc = (label_map == 1) | (label_map == 4)
    et = label_map == 4
    return np.stack((wt, tc, et), axis=1).astype(np.float32)
