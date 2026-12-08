# From PDB files to Top-1 selection

The three candidate structures are models 1, 5, and 10 from the
[1D3Z ubiquitin NMR ensemble](https://www.rcsb.org/structure/1D3Z), deposited
by Cornilescu, Marquardt, Ottiger, and Bax. The files contain the deposited
coordinates split into individual PDB files. All three candidates cover the
same 76 residues. The [PDB coordinate data are available under CC0](https://www.rcsb.org/pages/policies#_Policies).

The predictions were generated using the published SaProt-based quality
predictors. Framework A takes the SaProt embeddings. Framework B also uses
the DeepAccNet features from the same candidate PDB. No reference score or
native structure is supplied.

| Directory | Contents |
| --- | --- |
| `structures/1D3Z/` | Three input PDB files |
| `features/saprot/1D3Z/` | The three SaProt residue embeddings, each with shape `[76, 1280]` |
| `features/deepaccnet/1D3Z/` | Three DeepAccNet feature archives |
| `manifests/` | Prediction CSVs for the standalone and fusion frameworks |
| `results/` | Predicted scores, per-residue lDDT files, and one `top1.csv` per predictor |

## Reproduce the example

Run these commands from the repository root after installing the
[environments](../../environments/README.md). The distributed manifests use
relative paths and already point to the included features.

**1. Extract SaProt embeddings.** Activate the SaProt environment and set
`FOLDSEEK` to the path to the Foldseek executable.

```bash
demo=examples/pdb_to_top1
mqa-extract --feature saprot --input "$demo/structures" \
  --output outputs/1D3Z/features/saprot --foldseek "$FOLDSEEK"
```

**2. Extract DeepAccNet features for Framework B.** In a compatible DeepAccNet
environment, set `DEEPACCNET_REPO` to the path to your DeepAccNet checkout.
The included features were generated using PyRosetta 2021.38.

```bash
mkdir -p outputs/1D3Z/features/deepaccnet/1D3Z
python "$DEEPACCNET_REPO/DeepAccNet.py" "$demo/structures/1D3Z" \
  outputs/1D3Z/features/deepaccnet/1D3Z --featurize
```

**3. Build the manifests.** Back in the core environment, use the locations of
the extracted features. Both lDDT and TM-score prediction accept the resulting
CSV for the corresponding framework.

```bash
python scripts/build_manifest.py --prediction \
  --embedding-root outputs/1D3Z/features/saprot \
  --output outputs/1D3Z/standalone.csv

python scripts/build_manifest.py --prediction \
  --embedding-root outputs/1D3Z/features/saprot \
  --feature-root outputs/1D3Z/features/deepaccnet \
  --output outputs/1D3Z/fusion.csv
```

**4. Predict lDDT and TM-score.**

```bash
mqa-predict-head --checkpoint weights/head/saprot.pt \
  --manifest outputs/1D3Z/standalone.csv --output outputs/1D3Z/standalone_lddt

mqa-predict-tm --checkpoint weights/tm_head/saprot.pt \
  --manifest outputs/1D3Z/standalone.csv --output outputs/1D3Z/standalone_tm

mqa-predict-fusion --checkpoint weights/fusion/saprot.pt \
  --manifest outputs/1D3Z/fusion.csv --output outputs/1D3Z/fusion_lddt

mqa-predict-tm --checkpoint weights/tm_fusion/saprot.pt \
  --manifest outputs/1D3Z/fusion.csv --output outputs/1D3Z/fusion_tm
```

**5. Select one Top-1 candidate per target from each prediction table.**

```bash
for mode in standalone_lddt standalone_tm fusion_lddt fusion_tm; do
  python src/mqa/select_top1.py \
    --predictions "outputs/1D3Z/$mode/predictions.csv" \
    --output "outputs/1D3Z/$mode/top1.csv"
done
```

To rerun just the last step, use the included CSV.

```bash
python src/mqa/select_top1.py \
  --predictions examples/pdb_to_top1/results/standalone_tm/predictions.csv \
  --output outputs/1D3Z/top1_from_example.csv
```

| Predictor | Selected candidate | Predicted score |
| --- | --- | ---: |
| Framework A lDDT | `model_05` | 0.8391 |
| Framework A TM-score | `model_05` | 0.8726 |
| Framework B lDDT | `model_01` | 0.9569 |
| Framework B TM-score | `model_05` | 0.9056 |
