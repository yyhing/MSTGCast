# MSTGCast

MSTGCast is a precipitation nowcasting model implemented with PyTorch. This repository provides the model, SEVIR dataset loader, training script, testing script, and environment configuration.

## Repository Structure

```text
MSTGCast/
├── datasets/
│   ├── dataset_sevir.py
│   └── get_datasets.py
├── model/
│   ├── Attention.py
│   ├── Rainformer.py
│   └── SwinTransformer.py
├── env.yaml
├── train.py
└── test.py
```

## Environment

The supplied `env.yaml` specifies Python 3.8.0, PyTorch 2.4.1, and torchvision 0.19.1.

Create the environment:

```bash
conda env create -f env.yaml
conda activate nowcast
```

## Dataset

The SEVIR dataset used in this study is publicly available through the Registry of Open Data on AWS. The data were accessed on November 19, 2024, at \url{https://registry.opendata.aws/sevir/}.
The current dataset configuration uses SEVIR. Set the dataset path in `datasets/get_datasets.py`:

```python
DATAPATH = {
    'sevir': '/path/to/SEVIR'
}
```

## Training

Run from the repository root:

```bash
python train.py
```

Main default settings:

| Parameter | Default |
|---|---:|
| Dataset | `sevir` |
| Image size | `128 × 128` |
| Input frames | 13 |
| Output frames | 12 |
| Hidden dimension | 96 |
| Batch size | 8 |
| Epochs | 100 |
| Learning rate | 0.001 |
| Random seed | 3407 |

The training script uses BMAE loss and the Adam optimizer. The best model is saved as `best.pt` in the configured output directory.

## Testing

Run the test script:

```bash
python test.py
```

By default, the script loads:

```text
./exp_mstgcast/best.pt
```

To test another checkpoint, set the `--ckpt` argument:

```bash
python test.py --ckpt /path/to/best.pt
```

## Outputs

The training script saves the best checkpoint, periodic checkpoints, training log, loss history, and loss curve in `--save_dir`.

The testing script saves the test log in `--save_dir` and visualization results in `--save_vis_dir`.

## Notes

- Update the SEVIR path in `datasets/get_datasets.py` before training or testing.
- Training and testing configurations should match, especially image size and input/output frame counts.
- The repository contains the SEVIR loader code; the dataset itself is not included.
