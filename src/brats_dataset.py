import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

MODALITIES = ("t1", "t1ce", "t2", "flair")
PREPROCESSING_VERSION = "brats2018-five-fold-v2"
_SAFE_COMPONENT = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")
_PREPROCESSING_FILES = (
    "unet3d/data.py",
    "unet3d/data_test.py",
    "unet3d/normalize.py",
    "unet3d/utils/utils.py",
    "unet3d/utils/sitk_utils.py",
    "unet3d/utils/nilearn_custom_utils/nilearn_utils.py",
)
_REBUILD_HINT = (
    "Move aside this generated HDF5 cache and rerun to rebuild it; "
    "keep the source images, splits_final.json, and model checkpoint."
)


def _text(value, description):
    if isinstance(value, bytes):
        try:
            value = value.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("{} is not valid UTF-8".format(description)) from exc
    if not isinstance(value, str):
        raise ValueError("{} must be a string, got {!r}".format(description, value))
    return value


def _safe_component(value, description):
    value = _text(value, description)
    if not _SAFE_COMPONENT.fullmatch(value) or value in (".", ".."):
        raise ValueError(
            "Unsafe or empty {} {!r}; use one identifier without whitespace "
            "or path separators".format(description, value)
        )
    return value


def _validate_ids(values, description):
    if isinstance(values, (str, bytes)):
        raise ValueError("{} must be a sequence of subject IDs".format(description))
    subject_ids = []
    seen = set()
    for position, value in enumerate(values):
        subject_id = _safe_component(value, "{} ID at position {}".format(description, position))
        if subject_id in seen:
            raise ValueError("Duplicate subject ID {!r} in {}".format(subject_id, description))
        subject_ids.append(subject_id)
        seen.add(subject_id)
    if not subject_ids:
        raise ValueError("{} contains no subject IDs".format(description))
    return subject_ids


def resolve_case_file(root, subject_id, modality):
    """Resolve exactly one ``root/id/id_modality.nii[.gz]`` source file."""
    subject_id = _safe_component(subject_id, "subject ID")
    modality = _safe_component(modality, "modality")
    root = Path(root).expanduser().resolve()
    stem = root / subject_id / "{}_{}".format(subject_id, modality)
    candidates = [Path(str(stem) + suffix) for suffix in (".nii", ".nii.gz")]
    existing = [path for path in candidates if path.is_file()]
    if not existing:
        raise FileNotFoundError(
            "Missing {} for {!r}; expected {} or {}".format(
                modality, subject_id, candidates[0], candidates[1]
            )
        )
    if len(existing) != 1:
        raise ValueError(
            "Ambiguous source for {!r}/{}: both .nii and .nii.gz exist in {}".format(
                subject_id, modality, root / subject_id
            )
        )
    return str(existing[0])


def discover_subject_ids(root, modalities=MODALITIES, include_seg=True):
    """Discover case folders; ordinary root files and hidden folders are ignored."""
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError("BraTS dataset directory does not exist: {}".format(root))
    subject_ids = sorted(
        path.name for path in root.iterdir()
        if path.is_dir() and not path.name.startswith(".")
    )
    subject_ids = _validate_ids(subject_ids, "discovered case directories")
    case_files(root, subject_ids, modalities, include_seg=include_seg)
    return subject_ids


def case_files(root, ids, modalities, include_seg=True):
    """Return ordered modality tuples, appending segmentation when requested."""
    subject_ids = _validate_ids(ids, "case list")
    modality_names = _validate_ids(modalities, "modality list")
    if "seg" in modality_names:
        raise ValueError("Pass image modalities only; include_seg controls the segmentation")
    unknown = sorted(set(modality_names) - set(MODALITIES))
    if unknown:
        raise ValueError("Unsupported BraTS image modalities: {}".format(", ".join(unknown)))
    if include_seg:
        modality_names = modality_names + ["seg"]
    return [
        tuple(resolve_case_file(root, subject_id, modality) for modality in modality_names)
        for subject_id in subject_ids
    ]


def _cached_subject_ids(data_file):
    try:
        values = data_file.root.subject_ids[:]
    except (AttributeError, KeyError, TypeError) as exc:
        raise ValueError("HDF5 cache has no readable subject_ids. " + _REBUILD_HINT) from exc
    try:
        return _validate_ids(values, "HDF5 subject_ids")
    except ValueError as exc:
        raise ValueError("{}; {}".format(exc, _REBUILD_HINT)) from exc


def _validate_split_indices(training, validation, n_subjects):
    result = []
    for name, values in (("training", training), ("validation", validation)):
        if not isinstance(values, (list, tuple)) or not values:
            raise ValueError("{} indices must be a nonempty list".format(name))
        indices = list(values)
        if any(type(index) is not int or not 0 <= index < n_subjects for index in indices):
            raise ValueError("{} indices contain an invalid index".format(name))
        if len(set(indices)) != len(indices):
            raise ValueError("{} indices contain duplicates".format(name))
        result.append(indices)
    training, validation = result
    if set(training) & set(validation):
        raise ValueError("Training and validation indices overlap")
    if set(training) | set(validation) != set(range(n_subjects)):
        raise ValueError("Training and validation indices do not cover every subject")
    return training, validation


def five_fold_splits(case_ids):
    """Match original AGML: sorted KFold(n_splits=5, shuffle=False)."""
    cases = sorted(_validate_ids(case_ids, "five-fold subject list"))
    if len(cases) < 5:
        raise ValueError("Five-fold cross-validation needs at least 5 cases")
    base_size, remainder = divmod(len(cases), 5)
    folds = []
    start = 0
    for fold_index in range(5):
        stop = start + base_size + (1 if fold_index < remainder else 0)
        validation = cases[start:stop]
        validation_set = set(validation)
        training = [case for case in cases if case not in validation_set]
        folds.append({"train": training, "val": validation})
        start = stop
    return folds


def load_or_create_five_fold_splits(subject_ids, splits_file, create_if_missing=True):
    """Persist one verified five-fold definition; never silently overwrite it."""
    expected = five_fold_splits(subject_ids)
    path = Path(splits_file).expanduser().absolute()
    if path.exists():
        with path.open("r", encoding="utf-8") as stream:
            stored = json.load(stream)
        if stored != expected:
            raise ValueError(
                "Existing {} differs from the required sorted, non-shuffled five-fold "
                "split. Restore the matching dataset/split or move aside the incompatible "
                "file and its fold caches/checkpoints before starting a new experiment.".format(path)
            )
        return stored
    if not create_if_missing:
        raise FileNotFoundError("Saved five-fold split is missing: {}".format(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=str(path.parent),
            prefix=path.name + ".", delete=False,
        ) as stream:
            temporary = Path(stream.name)
            json.dump(expected, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        os.replace(str(temporary), str(path))
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    return expected


def fold_indices(subject_ids, split):
    """Map one train/validation fold to the exact case order stored in HDF5."""
    subject_ids = _validate_ids(subject_ids, "cache subject list")
    if not isinstance(split, dict) or set(split) != {"train", "val"}:
        raise ValueError("A fold must contain exactly train and val subject lists")
    training = _validate_ids(split["train"], "fold training subjects")
    validation = _validate_ids(split["val"], "fold validation subjects")
    if set(training) & set(validation):
        raise ValueError("Training and validation subjects overlap")
    if set(training) | set(validation) != set(subject_ids):
        raise ValueError("Fold subjects do not cover exactly the cache subject list")
    row_for_id = {subject_id: row for row, subject_id in enumerate(subject_ids)}
    return _validate_split_indices(
        [row_for_id[subject_id] for subject_id in training],
        [row_for_id[subject_id] for subject_id in validation],
        len(subject_ids),
    )


def _preprocessing_identity():
    """Include an explicit version and source hashes without importing ML code."""
    source_root = Path(__file__).resolve().parent
    sources = {}
    for relative_path in _PREPROCESSING_FILES:
        path = source_root / relative_path
        if path.is_file():
            # Uploading between Windows and Linux must not change identity.
            source = path.read_bytes().replace(b"\r\n", b"\n")
            sources[relative_path] = hashlib.sha256(source).hexdigest()
        else:
            sources[relative_path] = None
    return {"version": PREPROCESSING_VERSION, "source_sha256": sources}


def dataset_signature(root, ids, modalities, image_shape, crop, include_seg=True):
    """Hash source identity, file metadata, order, and preprocessing settings."""
    root = Path(root).expanduser().resolve()
    subject_ids = _validate_ids(ids, "signature subject list")
    modality_names = _validate_ids(modalities, "signature modality list")
    image_shape = tuple(image_shape)
    if len(image_shape) != 3 or any(
        isinstance(size, bool) or int(size) != size or size <= 0 for size in image_shape
    ):
        raise ValueError("image_shape must contain three positive integer sizes")
    if not isinstance(crop, bool):
        raise ValueError("crop must be True or False")
    if not isinstance(include_seg, bool):
        raise ValueError("include_seg must be True or False")
    sources = []
    for subject_id, filenames in zip(
        subject_ids, case_files(root, subject_ids, modality_names, include_seg=include_seg)
    ):
        for path in filenames:
            stat = os.stat(path)
            sources.append({
                "subject_id": subject_id,
                "path": str(Path(path).resolve()),
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
            })
    manifest = {
        "root": str(root),
        "subject_ids": subject_ids,
        "modalities": modality_names,
        "image_shape": [int(size) for size in image_shape],
        "crop": crop,
        "include_seg": include_seg,
        "preprocessing": _preprocessing_identity(),
        "sources": sources,
    }
    payload = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def training_cache_signature(
    root, subject_ids, modalities, image_shape, crop, training_indices, validation_indices,
):

    subject_ids = _validate_ids(subject_ids, "training cache subject list")
    training, validation = _validate_split_indices(
        training_indices, validation_indices, len(subject_ids),
    )
    identity = {
        "dataset_signature": dataset_signature(
            root, subject_ids, modalities, image_shape, crop, include_seg=True,
        ),
        "training_indices": training,
        "validation_indices": validation,
    }
    payload = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def assert_cache_matches(data_file, signature, subject_ids):

    try:
        cached_signature = data_file.root._v_attrs.dataset_signature
    except (AttributeError, KeyError) as exc:
        raise ValueError("HDF5 cache has no dataset_signature. " + _REBUILD_HINT) from exc
    cached_signature = _text(cached_signature, "cached dataset_signature")
    if cached_signature != signature:
        raise ValueError(
            "HDF5 dataset_signature differs from current data or preprocessing. "
            + _REBUILD_HINT
        )
    expected_ids = _validate_ids(subject_ids, "expected cache subject list")
    stored_ids = _cached_subject_ids(data_file)
    if stored_ids != expected_ids:
        raise ValueError(
            "HDF5 subject_ids differ from the expected subject order. " + _REBUILD_HINT
        )
