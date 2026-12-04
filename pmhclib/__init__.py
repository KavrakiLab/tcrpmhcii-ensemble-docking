"""Structural modeling and conformational sampling of pMHC and TCR-pMHC complexes.

The package is organised in three layers:

  * ``components`` -- sequence and structure objects (chains, multimers,
    complexes) and the pMHC/TCR types built on them;
  * ``modeling``   -- homology modeling, conformational sampling, ensembles,
    and scoring;
  * ``representations`` -- numeric featurisations of a structure.

Importing the package creates the scratch directories defined in
``constants``, which the structure classes use to store the intermediate
PDB files they generate.
"""

import os

from .constants import DEFAULT_STORE, DEFAULT_PDB_STORE


dirs = [DEFAULT_STORE, DEFAULT_PDB_STORE]


for dir in dirs:
    os.makedirs(dir, exist_ok=True)
