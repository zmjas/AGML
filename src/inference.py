import argparse
import hashlib
import json
import os

from brats_dataset import (
    assert_cache_matches, case_files, dataset_signature, discover_subject_ids,
    fold_indices, load_or_create_five_fold_splits, training_cache_signature,
)
from config_data import fold_paths
from config_test import config


def fetch_testing_data_files(return_subject_ids=False, test_dir=None):
    test_dir = test_dir or config["test_dir"]
    if not test_dir:
        raise ValueError("Specify an independent inference directory with --test-dir or AGML_TEST_DIR")
    subject_ids = discover_subject_ids(test_dir, config["training_modalities"], include_seg=False)
    files = case_files(test_dir, subject_ids, config["training_modalities"], include_seg=False)
    return (files, subject_ids) if return_subject_ids else files


def main(overwrite=False, fold=0, test_dir=None):
    test_dir = test_dir or config["test_dir"]
    testing_files, subject_ids = fetch_testing_data_files(True, test_dir)
    paths = fold_paths(fold)
    training_ids = discover_subject_ids(config["dataset_root"], config["training_modalities"])
    splits = load_or_create_five_fold_splits(training_ids, config["splits_file"], create_if_missing=False)
    training_indices, validation_indices = fold_indices(training_ids, splits[fold])
    training_signature = training_cache_signature(
        config["dataset_root"], training_ids, config["training_modalities"],
        config["image_shape"], config["crop"], training_indices, validation_indices,
    )
    if not os.path.isfile(paths["data_file"]):
        raise FileNotFoundError("Fold {} training normalization cache is missing: {}".format(fold, paths["data_file"]))
    if not os.path.isfile(paths["model_file"]):
        raise FileNotFoundError("Fold {} trained AGML checkpoint is missing: {}".format(fold, paths["model_file"]))

    from unet3d.data_test import open_data_file, write_data_to_file
    from unet3d.prediction import run_inference_cases

    with open_data_file(paths["data_file"]) as training_data:
        assert_cache_matches(training_data, training_signature, training_ids)
        attributes = training_data.root._v_attrs
        mean, std = attributes.normalization_mean, attributes.normalization_std
    signature = dataset_signature(
        test_dir, subject_ids, config["training_modalities"],
        config["image_shape"], config["crop"], include_seg=False,
    )
    signature += ":" + hashlib.sha256(json.dumps([mean.tolist(), std.tolist()]).encode("utf-8")).hexdigest()
    if overwrite or not os.path.exists(paths["data_file_test"]):
        write_data_to_file(
            testing_files, paths["data_file_test"], image_shape=config["image_shape"],
            subject_ids=subject_ids, crop=config["crop"], normalization_stats=(mean, std),
            dataset_signature=signature,
        )
    with open_data_file(paths["data_file_test"]) as data_file:
        assert_cache_matches(data_file, signature, subject_ids)
    print("Fold {}: inference on {} cases from {}".format(fold, len(subject_ids), test_dir))
    run_inference_cases(
        range(len(subject_ids)), model_file=paths["model_file"],
        training_modalities=config["training_modalities"], labels=config["labels"],
        hdf5_file=paths["data_file_test"], output_label_map=True,
        output_dir=paths["output_dir"], test_dir=test_dir,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict an independent directory with one fold's AGML model")
    parser.add_argument("--fold", type=int, choices=range(5), default=0)
    parser.add_argument("--test-dir", help="Directory of inference cases; defaults to AGML_TEST_DIR")
    parser.add_argument("--overwrite", action="store_true", help="Rebuild this fold's inference cache")
    args = parser.parse_args()
    main(overwrite=args.overwrite or config["overwrite"], fold=args.fold, test_dir=args.test_dir)
