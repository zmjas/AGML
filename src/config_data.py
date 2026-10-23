import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).absolute().parent.parent
# Use a project-local dataset by default; override for externally stored data.
DATASET_ROOT = os.environ.get("AGML_DATASET_ROOT") or str(
    PROJECT_ROOT / "data" / "datasets" / "brats2018"
)
DATASET_ROOT = os.path.abspath(os.path.expanduser(DATASET_ROOT))
CACHE_DIR = PROJECT_ROOT / "data" / "model" / "brats2018"
IMAGE_SHAPE = (128, 128, 128)
MODALITIES = ("t1", "t1ce", "t2", "flair")
CROP = True
SPLITS_FILE = str(CACHE_DIR / "splits_final.json")


def fold_paths(fold):
    if type(fold) is not int or fold not in range(5):
        raise ValueError("fold must be an integer from 0 through 4")
    fold_dir = CACHE_DIR / "fold_{}".format(fold)
    return {
        "data_file": str(fold_dir / "train_val.h5"),
        "data_file_test": str(fold_dir / "test.h5"),
        "model_file": str(fold_dir / "agml_brats2018_model.h5"),
        "output_dir": str(PROJECT_ROOT / "data" / "output" / "brats2018" / "fold_{}".format(fold)),
    }
