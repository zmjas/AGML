from config_data import CROP, DATASET_ROOT, IMAGE_SHAPE, MODALITIES, SPLITS_FILE

config = {
    "dataset_root": DATASET_ROOT,
    "splits_file": SPLITS_FILE,
    "folds": (0, 1, 2, 3, 4),
    "image_shape": IMAGE_SHAPE,
    "crop": CROP,
    "patch_shape": None,
    "labels": (1, 2, 4),
    "n_base_filters": 16,
    "training_modalities": list(MODALITIES),
    "batch_size": 1,
    "validation_batch_size": 1,
    "n_epochs": 450,
    "agml_warmup_epochs": 50,  # Compute first candidate at epoch 50; apply at epoch 51.
    "patience": 30,
    "initial_learning_rate": 1e-4,
    "learning_rate_drop": 0.1,
    "flip": True,
    "permute": False,
    "distort": 0.25,
    "augment": True,
    "validation_patch_overlap": 0,
    "training_patch_start_offset": (16, 16, 16),
    "skip_blank": False,
    "img_dir": DATASET_ROOT,
    "overwrite": False,
}

config["n_labels"] = len(config["labels"])
spatial_shape = config["patch_shape"] or config["image_shape"]
config["input_shape"] = (len(config["training_modalities"]),) + spatial_shape

config.setdefault("data_workers", 8)
config.setdefault("prefetch_batches", 8)
config.setdefault("data_timeout_seconds", 180)
