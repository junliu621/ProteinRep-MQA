# ProteinRep-MQA

**ProteinRep-MQA** is a systematic evaluation framework for investigating
structural model quality signals encoded in pretrained protein representations.
The predictors support residue-level lDDT and decoy-level TM-score.

The framework evaluates pretrained representations from six protein models,
including ESM-2, ESM-3, SaProt, ProstT5, ESM-IF1, and ProteinMPNN, and examines
three complementary aspects of their utility for protein model quality
assessment:

1. **Representation-space sensitivity** - whether structural quality is
   reflected in pretrained representation spaces.
2. **Direct quality decodability** - whether a lightweight head can predict
   residue-level lDDT and decoy-level TM-score from frozen representations.
3. **Feature augmentation** - how pretrained representations affect performance
   when integrated into the established DeepAccNet framework.

## Overview

<p align="center">
  <img src="assets/framework.png" width="850" alt="Framework A and B for lDDT and TM-score prediction">
</p>

ProteinRep-MQA evaluates pretrained protein representations through native-decoy
representation-space analysis, direct quality decoding from frozen
representations (Framework A), and representation-augmented DeepAccNet
(Framework B).

## Models

| Model | Checkpoint | Representation | Standalone head | DeepAccNet projection |
| --- | --- | ---: | --- | --- |
| ESM-2 | `esm2_t33_650M_UR50D` | `L x 1280` | - | 512-256-64 |
| ESM-3 | `esm3-open` | `L x 1536` | 512-256-128 | 512-256-64 |
| SaProt | `SaProt_650M_AF2` | `L x 1280` | 512-256-128 | 512-256-64 |
| ProstT5 | `Rostlab/ProstT5` | `L x 1024` | 512-256-128 | 512-256-64 |
| ESM-IF1 | `esm_if1_gvp4_t16_142M_UR50` | `L x 512` | 512-256-128 | 512-256-64 |
| ProteinMPNN | `v_48_020` | `L x 128` | 512-256-128 | 512-256-64 |

The default standalone predictor reproduces the MLP architecture used in the
study. An optional linear prediction head is available with `--head linear`.
ProteinMPNN is a structure-conditioned sequence-design model rather than a
protein language model, but its encoder representation is handled through the
same interface.

The merged DeepAccNet implementation is checkpoint-compatible with the
representation-augmented DeepAccNet models used in the experiments.

## Installation

Create the training environment from the repository root:

```bash
conda env create -f environments/core.yml
conda activate mqa-core
```

The environment file installs this repository in editable mode through
`pip -e .`. If the command-line tools are not available, or after editing the
source code, rerun:

```bash
python -m pip install -e .
```

| Task | Training command | Prediction command | Inputs for prediction |
| --- | --- | --- | --- |
| Extract residue embeddings | | `mqa-extract` | Sequence or structure files, depending on the extractor |
| Framework A · lDDT | `mqa-train-head` | `mqa-predict-head` | Residue embeddings |
| Framework B · lDDT | `mqa-train-fusion` | `mqa-predict-fusion` | Residue embeddings and DeepAccNet features |
| Framework A · TM-score | `mqa-train-tm --framework standalone` | `mqa-predict-tm` | Residue embeddings |
| Framework B · TM-score | `mqa-train-tm --framework fusion` | `mqa-predict-tm` | Residue embeddings and DeepAccNet features |

`scripts/build_manifest.py` creates the CSV that points each command to the
candidate models' feature files. Prediction takes a trained checkpoint and
candidate-model features. Reference labels and native structures are used to
prepare training and validation data.

Feature extraction uses separate reproducible environments because fair-esm and
ESM-3 both provide an `esm` Python package:

```bash
conda env create -f environments/esm2_esmif1.yml
conda env create -f environments/esm3.yml
conda env create -f environments/saprot.yml
conda env create -f environments/prostt5.yml
conda env create -f environments/proteinmpnn.yml
conda env create -f environments/deepaccnet.yml
```

See [environment notes](environments/README.md) for CUDA, Foldseek, PyRosetta,
and weight boundaries.

SaProt additionally requires the Foldseek executable. ProteinMPNN requires an
upstream [ProteinMPNN](https://github.com/dauparas/ProteinMPNN) checkout and its
`v_48_020.pt` checkpoint. DeepAccNet feature generation requires an upstream
[DeepAccNet](https://github.com/hiranumn/DeepAccNet) checkout and a separately
licensed PyRosetta installation.

## Feature Extraction

All extractors write compressed NPZ files with one required array:

```text
embedding: float32 [L, D]
```

Metadata such as `model_name`, `source`, `sequence`, and `chain_ids` is stored
when available.

Sequence models take FASTA input:

```bash
mqa-extract --feature esm2 --input proteins.fasta --output features/esm2
mqa-extract --feature prostt5 --input proteins.fasta --output features/prostt5
```

Structure models take one PDB/mmCIF file or a directory tree:

```bash
mqa-extract --feature esm3 --input structures --output features/esm3
mqa-extract --feature esmif1 --input structures --output features/esmif1
mqa-extract --feature saprot --input structures --output features/saprot \
  --model-path /path/to/SaProt_650M_AF2 --foldseek /path/to/foldseek
mqa-extract --feature proteinmpnn --input structures --output features/proteinmpnn \
  --proteinmpnn-repo /path/to/ProteinMPNN
```

ESM-3 processes all chains by default; pass `--chain A` to restrict it to one
chain. The other structure extractors also accept `--chain`.

The ProteinMPNN extractor captures the last encoder layer through a forward
hook, so the upstream repository does not need to be patched.

## Manifests

Each CSV row identifies one candidate model and gives the paths to its features.
Relative paths are resolved from the manifest's directory. Prediction uses
`target,decoy,embedding` for Framework A and
`target,decoy,feature,embedding` for Framework B. The `feature` column points to
a DeepAccNet `.features.npz` file.

Example Framework A prediction manifest

```csv
target,decoy,embedding
protein_1,model_1,features/protein_1/model_1.npz
```

To build a prediction manifest from a directory containing one subdirectory per
target, pass `--prediction` and the feature directories. Include
`--feature-root features/deepaccnet` for Framework B.

```bash
python scripts/build_manifest.py --prediction \
  --embedding-root features/esm3 --output manifests/esm3_predict.csv
```

Example Framework A lDDT training manifest

```csv
target,decoy,embedding,label
protein_1,model_1,features/protein_1/model_1.npz,labels/protein_1/model_1.json
```

Example Framework B lDDT training manifest

```csv
target,decoy,feature,embedding,native
protein_1,model_1,deepaccnet/protein_1/model_1.features.npz,features/protein_1/model_1.npz,deepaccnet/protein_1/native.features.npz
```

Labels may be JSON files with `local_lddt[chain][residue_index]` values, or NPZ
files with a `local_lddt`/`lddt` array and optional boolean `mask`. A helper can
build manifests from matching directory trees:

```bash
python scripts/build_manifest.py \
  --embedding-root features/esm3 \
  --label-root labels \
  --output manifests/esm3_train.csv
```

## Framework A · lDDT

```bash
mqa-train-head \
  --feature esm3 \
  --train-manifest manifests/train.csv \
  --valid-manifest manifests/valid.csv \
  --output outputs/esm3_head

mqa-predict-head \
  --checkpoint outputs/esm3_head/best.pt \
  --manifest manifests/esm3_predict.csv \
  --output outputs/esm3_head_predictions
```

Prediction writes the mean predicted lDDT of each model to `predictions.csv`
and the individual residue scores to `residue_scores.csv` and per-model NPZ
files. Embeddings produced by `mqa-extract` are already residue-aligned. For
legacy arrays that include a token at each end, pass `--trim-terminal-tokens`.

Use `--head linear` for the additional `Linear(D, 1)` baseline. For an old
state-dict-only checkpoint, add its representation name, for example
`--feature esm3`. The existing ESM-3, SaProt, ProstT5, ESM-IF1, and ProteinMPNN
head weights are supported without conversion. No historical standalone ESM-2
head is claimed here.

## Framework B · lDDT

DeepAccNet features must first be generated as `.features.npz` files with the
original DeepAccNet program. ProteinRep-MQA reads these files but does not
generate them.

```bash
mqa-train-fusion \
  --feature saprot \
  --train-manifest manifests/fusion_train.csv \
  --valid-manifest manifests/fusion_valid.csv \
  --output outputs/saprot_fusion

mqa-predict-fusion \
  --checkpoint outputs/saprot_fusion/best.pt \
  --manifest manifests/fusion_predict.csv \
  --output outputs/saprot_fusion_predictions
```

Fusion prediction writes `predictions.csv` with one row per protein model,
`residue_scores.csv` with one row per residue, `predictions.json`, and one NPZ
prediction file per model. New fusion training runs save `last.pt` and
`best.pt` in the selected output directory.

Old experiment checkpoints may use a `.pkl` extension and may not contain
feature metadata. For one of those trusted legacy files only, supply the
matching feature and allow legacy pickle loading:

```bash
mqa-predict-fusion --checkpoint /path/to/best.pkl --feature esm3 \
  --manifest manifests/fusion_test.csv --output outputs/esm3_fusion_test \
  --allow-legacy-pickle
```

The final flag is required only for trusted historical DeepAccNet checkpoints
that contain NumPy training-history objects and cannot use PyTorch's restricted
weights-only loader.

## Framework A · TM-score

The standalone predictor averages the scalar outputs of a residue-wise MLP
over each candidate model. Validation and prediction clip the resulting
TM-score to `[0, 1]`.

```bash
mqa-train-tm --framework standalone --feature esm3 \
  --train-manifest manifests/tm_head_train.csv --valid-manifest manifests/tm_head_valid.csv \
  --output outputs/esm3_tm

mqa-predict-tm --checkpoint outputs/esm3_tm/best.pt \
  --manifest manifests/tm_head_predict.csv --output outputs/esm3_tm_predictions
```

## Framework B · TM-score

The fusion predictor mean-pools the final pairwise ResNet features across both
residue axes. A `128 → 64 → 1` head with ELU and a final sigmoid outputs one
TM-score per candidate model. An unaugmented DeepAccNet baseline is also
available.

```bash
mqa-train-tm --framework fusion --feature esm3 \
  --train-manifest manifests/tm_fusion_train.csv --valid-manifest manifests/tm_fusion_valid.csv \
  --output outputs/esm3_fusion_tm

mqa-predict-tm --checkpoint outputs/esm3_fusion_tm/best.pt \
  --manifest manifests/tm_fusion_predict.csv --output outputs/esm3_fusion_tm_predictions
```

For both frameworks, `predictions.csv` contains one `pred_tm_score` per
candidate model. Prediction manifests can omit the `tm_score` column.
The [TM-score workflow](docs/tm_score.md) gives the manifest formats,
training settings, and legacy checkpoint options.

## Model Weights

Choose a checkpoint with `--checkpoint`, your input CSV with `--manifest`,
and the results directory with `--output`. The examples use placeholder
manifest paths.

### lDDT checkpoints

The standalone lDDT models are in [`weights/head/`](weights/head/) and the
DeepAccNet fusion models are in [`weights/fusion/`](weights/fusion/).

```bash
# Predict residue-level lDDT with DeepAccNet and ESM-3 features.
mqa-predict-fusion \
  --checkpoint weights/fusion/esm3.pt \
  --manifest manifests/fusion_predict.csv \
  --output outputs/esm3_fusion_predictions

# Predict residue-level lDDT from ESM-3 features.
mqa-predict-head \
  --checkpoint weights/head/esm3.pt \
  --manifest manifests/esm3_predict.csv \
  --output outputs/esm3_head_predictions
```

### TM-score checkpoints

The standalone TM-score models are in [`weights/tm_head/`](weights/tm_head/)
and the DeepAccNet-based models are in [`weights/tm_fusion/`](weights/tm_fusion/).
Both commands below produce one predicted TM-score per candidate structure.

```bash
# Framework A: use ESM-3 features.
mqa-predict-tm --checkpoint weights/tm_head/esm3.pt \
  --manifest manifests/tm_head_test.csv --output outputs/esm3_tm_test

# Framework B: use DeepAccNet and ESM-3 features.
mqa-predict-tm --checkpoint weights/tm_fusion/esm3.pt \
  --manifest manifests/tm_fusion_test.csv --output outputs/esm3_fusion_tm_test
```

The feature extractors use the upstream backbone checkpoints linked below.

## External Resources

- [DeepAccNet](https://github.com/hiranumn/DeepAccNet)
- [ESM-2 and ESM-IF1](https://github.com/facebookresearch/esm)
- [ESM-3](https://github.com/evolutionaryscale/esm)
- [SaProt](https://github.com/westlake-repl/SaProt)
- [ProstT5](https://huggingface.co/Rostlab/ProstT5)
- [ProteinMPNN](https://github.com/dauparas/ProteinMPNN)

## Citation

If you find ProteinRep-MQA useful, please cite:

> Qihang Zhen, Jun Liu, Lei Xie, Haodong Wang, Bo Li, Guijun Zhang, Yang Zhang.
> **Pretrained protein representations encode signals of structural model quality.**
> Manuscript in preparation.

A BibTeX entry will be provided upon publication.
