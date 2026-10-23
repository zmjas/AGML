import os

from config_data import CROP, DATASET_ROOT, IMAGE_SHAPE, MODALITIES, SPLITS_FILE

config = {
    "dataset_root": DATASET_ROOT,
    "splits_file": SPLITS_FILE,
    "image_shape": IMAGE_SHAPE,
    "crop": CROP,
    "labels": (1, 2, 4),
    "training_modalities": list(MODALITIES),
    "test_dir": os.environ.get("AGML_TEST_DIR"),
    "overwrite": False,
}
