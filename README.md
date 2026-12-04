# An Ensemble Docking Protocol for Modeling TCR–pMHC-II Complexes

## Installation

1. Create and activate the conda environment from `environment.yml`:

   ```bash
   conda env create -f environment.yml
   conda activate tcrpmhcii-ensemble-docking
   ```

2. Clone [PANDORA 2.0](https://github.com/X-lab-3D/PANDORA) into `src/`, install it into the environment, and download the PANDORA database:

   ```bash
   mkdir -p src/
   git clone https://github.com/X-lab-3D/PANDORA.git src/PANDORA/
   cd src/PANDORA/
   pip install .
   pandora-fetch
   ```

3. Follow PANDORA 2.0's [installation instructions](https://github.com/X-lab-3D/PANDORA#installation) to obtain a MODELLER license key and install MODELLER.

## Modeling pMHC-II ensembles

[`scripts/pipeline/build_and_sample_pmhcii.py`](scripts/pipeline/build_and_sample_pmhcii.py) models a pMHC-II complex with PANDORA and then samples the conformations of the peptide flanking regions (the residues outside the binding core) using a simulated annealing routine.

A pMHC-II complex can be described by a trio of sequences composing the MHC-II alpha chain, MHC-II beta chain, and peptide. To model from sequence, pass these as script arguments, plus a unique identifier for your run:

```bash
python scripts/pipeline/build_and_sample_pmhcii.py --id my_target \
    --alpha-seq KEEHVII... --beta-seq TRPRFLW... --peptide-seq PKYVKQNTLKLAT
```

We also support defining pMHC-II complexes from catalogued PDB structures. Users can specify a PDB ID and, if the ID exists in the library of benchmarking structures used in our study (`data/mhcii_tcr_templates.csv`), sequences will be extracted directly from these structures and passed to the modeling stage. This is particularly useful for benchmarking scenarios, such as comparing models and ensembles against known reference structures:

```bash
python scripts/pipeline/build_and_sample_pmhcii.py --pdb-id 1FYT
```

Outputs:

- `data/mhcii_models/pandora2/<id>.pdb` (the static PANDORA-generated homology model)
- `data/mhcii_ensembles/<id>/annealing/conf_*.pdb` (the set of `--n-conformations` sampled conformations)

### Anchors

Defining anchor residues is a critical step in our protocol, since anchor residues implicitly define the nine-residue peptide binding core and, by extension, the peptide flanking regions (beyond each end of the binding core) that are subjected to conformational sampling.

1. If `--anchors A1 A2 A3 A4` is specified, these will be used.
2. Else, if `--pdb-id` is specified, the curated anchors in `data/mhcii_tcr_templates.csv` will be used.
3. Else, anchors will be estimated using a heuristic defined on the pMHC-II complex (described in Section S.1 of the supplementary material). You can force anchor estimation in the `--pdb-id` case by also passing the argument `--estimate-anchors`, and the curated anchors won't be used. When using the estimation heuristic, `--anchor-spacing` specifies the offsets of the anchors, relative to the first (default `0 3 5 8`, the canonical P1/P4/P6/P9 register), to be used.

### Sampling

`--n-conformations` (default 100) sets the ensemble size, `--n-iter` (default 1000) the Monte Carlo iterations per annealing run, `--n-proc` (default 16) the worker processes, and `--ensemble-id` (default `annealing`) the output subdirectory.

Either stage can be skipped: `--skip-sampling` builds the model only, and `--skip-modeling` samples from an existing model at `data/mhcii_models/pandora2/<id>.pdb`.
