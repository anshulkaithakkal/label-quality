# label-quality

Confident Learning (Northcutt et al., JAIR 2021) implemented from scratch: a domain-agnostic library for detecting label errors in ML datasets.

**Status:** in progress.
**Plan:** core algorithm → benchmark vs `cleanlab` on CIFAR-10N and satellite crop labels → train on cleaned vs noisy labels and report the difference.

## Setup (Windows, Python 3.10)

```powershell
py -3.10 -m venv .venv
.venv\Scripts\activate
# CUDA build of torch first (CPU fallback: drop --index-url)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -e ".[dev]"
```

On macOS/Linux use `python3.10 -m venv .venv && source .venv/bin/activate`.

## Out-of-sample `pred_probs` for CIFAR-10N

```bash
python experiments/make_pred_probs.py --config configs/cifar10n_resnet50.yaml
```

This downloads CIFAR-10 (torchvision) and the CIFAR-10N human labels
([UCSC-REAL/cifar-10-100n](https://github.com/UCSC-REAL/cifar-10-100n), CC BY-NC 4.0, not
redistributed here) into `data/`, then:

1. extracts frozen ImageNet ResNet-50 features (images resized 32→224, ImageNet normalization), cached in `artifacts/features/`;
2. runs 5-fold stratified CV of `StandardScaler + LogisticRegression` on the noisy labels (`aggre_label` by default);
3. writes `pred_probs.npy`, `fold_ids.npy`, `labels.npy` and `config.json` to `artifacts/cifar10n_resnet50/`.

Every row of `pred_probs` comes from a model that never saw that row; `tests/test_cv_leakage.py` checks this
structurally (fold membership) and behaviourally (1-NN on random labels must score at chance).

## Tests

```bash
pytest -q
ruff check . && ruff format --check .
```
