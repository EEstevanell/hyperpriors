# hypergoal-sklearn

Optional sklearn-backed algorithms for HyperGOAL.

Importing `hypergoal_sklearn` triggers `@algorithm` registration for wrappers from:
- `_generated.py` (deterministic builder output and single wrapper source)
- `_manual.py` (support module only; no algorithm wrappers)

## Install (editable, local)

From repo root (after installing core):

```bash
pip install -e ./hypergoal_sklearn
```

Or install with the contrib helper:

```bash
python scripts/install_contrib.py --contrib sklearn --manager auto
```

Or bootstrap a dedicated Conda profile from repo root:

```bash
conda env create -f environment.contrib.sklearn.yml
conda activate hypergoal
python scripts/install_contrib.py --contrib sklearn --manager auto
```

## Regenerate Wrappers

```bash
python hypergoal_sklearn/build.py
```

`build.py` uses discovery mode by default (discovered wrappers only).
Discovery covers classifier, transformer, regressor, cluster, and text-vectorizer
stateful estimators.
Generated transformer wrappers use refined semantic output families when applicable:
- `ReducedDimensionalityMatrix` (e.g. PCA/SVD/projection)
- `SelectedFeatureMatrix` (feature selection)
- `ExpandedFeatureMatrix` (feature expansion)
Use `--max-wrappers` to cap discovery when needed.

Check the committed generated file is current:

```bash
python hypergoal_sklearn/build.py --check
```

Regenerate/check both contribs together:

```bash
python scripts/regenerate_contribs.py
python scripts/regenerate_contribs.py --check
```

## Notes

- Requires `scikit-learn`.
- Core `hypergoal` does not depend on sklearn; this contrib package does.
- Generated wrapper class names use sklearn estimator names directly
  (for example `FactorAnalysis`, `PCA`, `TfidfVectorizer`).
