# AGML
Adaptive Grouping Multi-Label Learning under Anatomical Hierarchical Constraints for Brain Tumor Segmentation.

## Data preparation
Point `AGML_DATASET_ROOT` to the training dataset:
```bash
export AGML_DATASET_ROOT=/path/to/training_cases
```

## Training

Create or validate the five-fold split without preprocessing images or training:

```bash
python src/train.py --dry-run
```
This command writes `splits_final.json` if it does not already exist. Train all five folds sequentially, or select one fold:

```bash
python src/train.py --fold all
python src/train.py --fold 0
```
Running the same command again resumes from the best validation-loss checkpoint when available. To rebuild a selected fold's training cache and start a new model, use `python src/train.py --fold 0 --overwrite`.


## Inference

Keep `AGML_DATASET_ROOT` pointing to the training dataset used by the selected fold. Run inference with a trained fold:

```bash
export AGML_DATASET_ROOT=/path/to/training_cases
python src/inference.py --fold 0 --test-dir /path/to/inference_cases
```
Alternatively, set `AGML_TEST_DIR`:
```bash
export AGML_TEST_DIR=/path/to/inference_cases
python src/inference.py --fold 0
```
