# Experiment Suite Definitions

This directory contains the suite-definition files consumed by
`hypergoal experiments run-slurm`.

Each suite file is a `TOML` document with filename `<suite>.toml`.

Each `example` must be a name in `hypergoal/examples/registry.py`, and each `profile` the
name of a SLURM profile in the project's profile directory (config key
`slurm.profile_dir`, default `.hypergoal/profiles/`). The profiles named in these suites
are site-specific and are not shipped: create one TOML file per profile name with your
partition, time and memory limits. The required keys are listed in `hypergoal/slurm/schema.py`;
`hypergoal/slurm/profiles/base.toml` supplies the default `conda_executable`.
See `imdb.toml` for the suite schema.
