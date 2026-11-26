# hypergoal_nltk

Optional NLTK contrib package for HyperGOAL.

## Install

```bash
pip install -e ./hypergoal_nltk
```

Or from repo root with the contrib helper:

```bash
python scripts/install_contrib.py --contrib nltk --manager auto
```

Or bootstrap a dedicated Conda profile from repo root:

```bash
conda env create -f environment.contrib.nltk.yml
conda activate hypergoal
python scripts/install_contrib.py --contrib nltk --manager auto
```

## Notes

- Importing `hypergoal_nltk` registers NLTK-based algorithms via `@algorithm`.
- NLTK resources are resolved lazily on first wrapper use.
- Token normalisation and manual wrappers expose refined sequence semantic types
  (e.g. `NormalizedTokenSeq`, `NormalizedDocumentSeq`, `TokenFeatureSeq`).
- When auto-download is enabled, missing resources are downloaded to:
  - `~/.hypergoal/contrib/nltk/data`
- You can override the base directory with:
  - `HYPERGOAL_HOME=/some/path`
- To disable auto-download (advanced/testing):
  - `HYPERGOAL_NLTK_AUTO_DOWNLOAD=0`
- You can proactively validate/download resources:
  - `python -c "import hypergoal_nltk; hypergoal_nltk.ensure_resources()"`

## Regenerate wrappers

```bash
python hypergoal_nltk/build.py
python hypergoal_nltk/build.py --check
python hypergoal_nltk/build.py --curated-only
```
