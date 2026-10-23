import argparse
import json
import os
import subprocess
import sys

from brats_dataset import (
    assert_cache_matches, case_files, discover_subject_ids, fold_indices,
    load_or_create_five_fold_splits, training_cache_signature,
)
from config_data import fold_paths
from config_train import config


def fetch_training_data_files():
    subject_ids = discover_subject_ids(config["dataset_root"], config["training_modalities"])
    return case_files(config["dataset_root"], subject_ids, config["training_modalities"]), subject_ids


def train_fold(fold, subject_ids, splits, overwrite=False):
    from unet3d.data import open_data_file, write_data_to_file
    from unet3d.generator import get_training_and_validation_generators
    from unet3d.model import build_agml_model
    from unet3d.training import load_agml_model, train_model

    paths = fold_paths(fold)
    training_indices, validation_indices = fold_indices(subject_ids, splits[fold])
    signature = training_cache_signature(
        config["dataset_root"], subject_ids, config["training_modalities"],
        config["image_shape"], config["crop"], training_indices, validation_indices,
    )
    os.makedirs(os.path.dirname(paths["data_file"]), exist_ok=True)
    if overwrite or not os.path.exists(paths["data_file"]):
        write_data_to_file(
            case_files(config["dataset_root"], subject_ids, config["training_modalities"]),
            paths["data_file"], image_shape=config["image_shape"], subject_ids=subject_ids,
            crop=config["crop"], normalization_indices=training_indices,
            dataset_signature=signature,
        )

    with open_data_file(paths["data_file"]) as data_file:
        assert_cache_matches(data_file, signature, subject_ids)
        if not overwrite and os.path.exists(paths["model_file"]):
            model = load_agml_model(paths["model_file"])
            initial_epoch = model.get_layer("agml_head").epochs_completed
            print("Fold {}: resuming best checkpoint after epoch {}: {}".format(
                fold, initial_epoch, paths["model_file"]))
        else:
            model = build_agml_model(
                input_shape=config["input_shape"], n_labels=config["n_labels"],
                initial_learning_rate=config["initial_learning_rate"],
                n_base_filters=config["n_base_filters"],
            )
            initial_epoch = 0

        train_generator, validation_generator, n_train_steps, n_validation_steps = (
            get_training_and_validation_generators(
                data_file, batch_size=config["batch_size"], n_labels=config["n_labels"],
                training_keys_file=None, validation_keys_file=None,
                training_indices=training_indices, validation_indices=validation_indices,
                labels=config["labels"], patch_shape=config["patch_shape"],
                validation_batch_size=config["validation_batch_size"],
                validation_patch_overlap=config["validation_patch_overlap"],
                training_patch_start_offset=config["training_patch_start_offset"],
                permute=config["permute"], augment=config["augment"],
                skip_blank=config["skip_blank"], augment_flip=config["flip"],
                augment_distortion_factor=config["distort"],
                data_workers=config.get("data_workers", 2),
                prefetch_batches=config.get("prefetch_batches", 4),
                data_timeout_seconds=config.get("data_timeout_seconds", 180),
            )
        )
        try:
            train_model(
                model=model, model_file=paths["model_file"],
                training_generator=train_generator, validation_generator=validation_generator,
                steps_per_epoch=n_train_steps, validation_steps=n_validation_steps,
                learning_rate_drop=config["learning_rate_drop"],
                learning_rate_patience=config["patience"], n_epochs=config["n_epochs"],
                warmup_epochs=config["agml_warmup_epochs"], initial_epoch=initial_epoch,
            )
        finally:
            # Stop the CPU pool before releasing the parent process's cache handle.
            for iterator in (train_generator, validation_generator):
                close = getattr(iterator, "close", None)
                if close is not None:
                    close()


def main(overwrite=False, fold="all", dry_run=False):
    subject_ids = discover_subject_ids(config["dataset_root"], config["training_modalities"])
    splits = load_or_create_five_fold_splits(subject_ids, config["splits_file"])
    selected = list(config["folds"]) if fold == "all" else [int(fold)]
    if not selected or any(type(index) is not int or index not in range(5) for index in selected):
        raise ValueError("Select folds 0 through 4")
    summary = {
        "cases": len(subject_ids), "split_method": "sorted five-fold, shuffle=False",
        "splits_file": config["splits_file"], "epochs_per_fold": config["n_epochs"],
        "folds": [{"fold": index, "train": len(splits[index]["train"]),
                   "val": len(splits[index]["val"]), "paths": fold_paths(index)}
                  for index in selected],
    }
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    if dry_run:
        return summary
    if fold == "all":
        # Each fold starts in a new process with its own model, optimizer, and AGML group state.
        for index in selected:
            command = [sys.executable, os.path.abspath(__file__), "--fold", str(index)]
            if overwrite:
                command.append("--overwrite")
            subprocess.run(command, check=True)
    else:
        train_fold(selected[0], subject_ids, splits, overwrite=overwrite)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train AGML using the original sorted five-fold split")
    parser.add_argument("--fold", choices=["all", "0", "1", "2", "3", "4"], default="all")
    parser.add_argument("--dry-run", action="store_true", help="Save/validate folds and print counts without training")
    parser.add_argument("--overwrite", action="store_true", help="Rebuild the selected fold cache and start a fresh model")
    args = parser.parse_args()
    main(overwrite=args.overwrite or config["overwrite"], fold=args.fold, dry_run=args.dry_run)
