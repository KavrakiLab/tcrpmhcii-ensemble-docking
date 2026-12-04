"""Build a pMHC-II model from sequence and sample its peptide flanking regions.

Outputs:
  data/mhcii_models/pandora2/<id>.pdb            -- the model
  data/mhcii_ensembles/<id>/annealing/conf_*.pdb -- the ensemble

Anchors are resolved in this order:

  1. --anchors, if given;
  2. the curated anchors in data/mhcii_tcr_templates.csv, when a --pdb-id is
     listed there -- the same anchors the reference scripts use, so PDB-mode
     results stay comparable to theirs. --estimate-anchors skips this;
  3. otherwise, estimated from the model with pmhclib's pMHC.estimate_anchors
     (see pmhclib/components/pmhc/structure/pmhc.py), which picks the register
     whose anchor positions are most buried in the binding groove by
     solvent-accessible surface area.

Examples:

  # From sequence, with explicit anchors
  python build_and_sample_pmhcii.py --id my_target \\
      --alpha-seq KEEHVII... --beta-seq TRPRFLW... --peptide-seq PKYVKQNTLKLAT \\
      --anchors 3 6 8 11

  # From sequence, estimating anchors from the model by SASA
  python build_and_sample_pmhcii.py --id my_target \\
      --alpha-seq KEEHVII... --beta-seq TRPRFLW... --peptide-seq PKYVKQNTLKLAT

  # From a template PDB ID (sequences, allotype, and anchors from the tables)
  python build_and_sample_pmhcii.py --pdb-id 1FYT

  # Same, but ignoring the curated anchors and estimating them instead
  python build_and_sample_pmhcii.py --pdb-id 1FYT --estimate-anchors
"""

import argparse
import os
import sys
from typing import List, Optional, Tuple

REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, os.pardir)
)
sys.path.append(REPO_ROOT)

import pandas as pd

from pmhclib.components.pmhc import pMHCII
from pmhclib.modeling.modeling import PANDORApMHCIIModeler
from pmhclib.modeling.sampling import sample, SimulatedAnnealingSampler


TEMPLATE_SEQS_CSV = os.path.join(REPO_ROOT, "data", "mhcii_tcr_template_seqs.csv")
TEMPLATES_CSV = os.path.join(REPO_ROOT, "data", "mhcii_tcr_templates.csv")
MODEL_DIR = os.path.join(REPO_ROOT, "data", "mhcii_models", "pandora2")
ENSEMBLE_ROOT = os.path.join(REPO_ROOT, "data", "mhcii_ensembles")

ENSEMBLE_ID = "annealing"
PEPTIDE_CHAIN_ID = "P"


def parse_args() -> argparse.Namespace:
    """Build the argument parser and parse the command line."""

    parser = argparse.ArgumentParser(
        description=(
            "Model a pMHC-II complex from alpha (M), beta (N), and peptide (P) "
            "sequences with PANDORA, then sample peptide flanking region "
            "conformations with simulated annealing using pyRosetta"
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    group = parser.add_argument_group(
        "input",
        "give either --pdb-id, or --id together with all three sequences"
    )
    group.add_argument(
        "--pdb-id",
        default=None,
        help=(
            "PDB ID of a template. Used as the unique identifier; the M, N, "
            "and P sequences are read from the data tables rather than taken "
            "from the command line."
        )
    )
    group.add_argument(
        "--id",
        dest="target_id",
        default=None,
        help="Unique identifier for the target (sequence-input mode)."
    )
    group.add_argument(
        "--alpha-seq", default=None, help="MHC-II alpha chain (M) sequence."
    )
    group.add_argument(
        "--beta-seq", default=None, help="MHC-II beta chain (N) sequence."
    )
    group.add_argument(
        "--peptide-seq", default=None, help="Peptide (P) sequence."
    )

    anchor_group = parser.add_argument_group(
        "anchors",
        "supply four anchor positions, or omit them to estimate from the model"
    )
    anchor_group.add_argument(
        "--anchors",
        type=int,
        nargs=4,
        default=None,
        metavar=("A1", "A2", "A3", "A4"),
        help=(
            "Four 1-indexed anchor positions in the peptide. If omitted, "
            "--pdb-id uses the curated anchors from "
            "data/mhcii_tcr_templates.csv when the ID is listed there; "
            "otherwise anchors are estimated from the built model with "
            "pmhclib's pMHC.estimate_anchors (SASA-based), and PANDORA is "
            "left to pick its own anchors for the modeling step."
        )
    )
    anchor_group.add_argument(
        "--estimate-anchors",
        action="store_true",
        help=(
            "Always estimate anchors from the model, ignoring the curated "
            "anchors in data/mhcii_tcr_templates.csv that --pdb-id would "
            "otherwise use. No effect in sequence mode, which has no curated "
            "anchors to begin with."
        )
    )
    anchor_group.add_argument(
        "--anchor-spacing",
        type=int,
        nargs="+",
        default=None,
        metavar="OFFSET",
        help=(
            "Offsets of the anchor positions relative to the first anchor, "
            "passed to estimate_anchors. Defaults to pmhclib's 0 3 5 8 "
            "(the canonical P1/P4/P6/P9 register)."
        )
    )
    anchor_group.add_argument(
        "--allotype",
        nargs="+",
        default=None,
        metavar="ALLELE",
        help=(
            "MHC-II allotype, e.g. 'HLA-DRA*01:01' 'HLA-DRB1*01:01'. Passed to "
            "PANDORA to restrict its template search. In PDB mode it defaults "
            "to the allotype in data/mhcii_tcr_templates.csv."
        )
    )

    sampling_group = parser.add_argument_group("sampling")
    sampling_group.add_argument(
        "--n-conformations",
        type=int,
        default=100,
        help="Number of conformations to generate for the ensemble."
    )
    sampling_group.add_argument(
        "--n-iter",
        type=int,
        default=1000,
        help="Iterations per annealing run."
    )
    sampling_group.add_argument(
        "--n-proc",
        type=int,
        default=16,
        help="Worker processes used for sampling."
    )
    sampling_group.add_argument(
        "--ensemble-id",
        default=ENSEMBLE_ID,
        help="Name of the ensemble subdirectory under data/mhcii_ensembles/<id>/."
    )

    parser.add_argument(
        "--skip-modeling",
        action="store_true",
        help=(
            "Skip PANDORA modeling and sample from the existing model at "
            "data/mhcii_models/pandora2/<id>.pdb."
        )
    )
    parser.add_argument(
        "--skip-sampling",
        action="store_true",
        help="Build the model only and skip conformational sampling."
    )

    args = parser.parse_args()

    if args.anchors is not None and args.estimate_anchors:
        parser.error("--anchors cannot be combined with --estimate-anchors")

    seq_args = (args.alpha_seq, args.beta_seq, args.peptide_seq)

    if args.pdb_id is not None:
        if args.target_id is not None or any(s is not None for s in seq_args):
            parser.error(
                "--pdb-id cannot be combined with --id or with sequence arguments"
            )
    else:
        if args.target_id is None:
            parser.error("one of --pdb-id or --id is required")
        if any(s is None for s in seq_args):
            parser.error(
                "--alpha-seq, --beta-seq, and --peptide-seq are all required "
                "with --id"
            )

    return args


def load_from_pdb_id(pdb_id: str) -> Tuple[str, str, str]:
    """Read the M, N, and P sequences for a template PDB ID."""

    seqs_df = pd.read_csv(TEMPLATE_SEQS_CSV, index_col="pdb_id")

    if pdb_id not in seqs_df.index:
        raise KeyError(f"{pdb_id} not found in {TEMPLATE_SEQS_CSV}")

    record = seqs_df.loc[pdb_id]

    return str(record["M"]), str(record["N"]), str(record["P"])


def load_template_record(pdb_id: str) -> Optional[pd.Series]:
    """Look up a PDB ID in the template metadata table.

    Returns None if the table is absent or does not list the PDB ID.
    """

    if not os.path.exists(TEMPLATES_CSV):
        return None

    templates_df = pd.read_csv(TEMPLATES_CSV, index_col="pdb_id")

    if pdb_id not in templates_df.index:
        return None

    return templates_df.loc[pdb_id]


def load_allotype_from_record(record: Optional[pd.Series]) -> Optional[List[str]]:
    """Read the allotype out of a template metadata record if listed."""

    if record is None:
        return None

    allotype = record.get("allotype")

    if allotype is None or pd.isna(allotype):
        return None

    return [a for a in str(allotype).split(";") if a]


def load_anchors_from_record(record: Optional[pd.Series]) -> Optional[List[int]]:
    """Read the curated anchors out of a template metadata record if listed."""

    if record is None:
        return None

    anchors = record.get("anchors")

    if anchors is not None and not pd.isna(anchors):
        return [int(a) for a in str(anchors).split(";") if a]

    # Fall back to the per-anchor columns used by 2_build_mhcii_models.py.
    anch_cols = [f"anch_{i + 1}" for i in range(4)]

    if all(
        record.get(col) is not None and not pd.isna(record.get(col))
        for col in anch_cols
    ):
        return [int(record[col]) for col in anch_cols]

    return None


def estimate_anchors(
    model: pMHCII, spacing: Optional[List[int]] = None
) -> List[int]:
    """Estimate peptide anchor positions from a built model."""

    if len(model.peptide) < 10:
        raise ValueError(
            f"peptide of length {len(model.peptide)} is too short for anchor "
            "estimation (needs at least 10 residues); pass --anchors instead"
        )

    if spacing is None:
        anchors = model.estimate_anchors()
    else:
        anchors = model.estimate_anchors(spacing=spacing)

    return [int(a) for a in anchors]


def build_model(
    target_id: str,
    alpha_seq: str,
    beta_seq: str,
    peptide_seq: str,
    model_fp: str,
    anchors: Optional[List[int]],
    allotype: Optional[List[str]],
) -> pMHCII:
    """Model the pMHC-II complex with PANDORA"""

    os.makedirs(os.path.dirname(model_fp), exist_ok=True)

    modeler = PANDORApMHCIIModeler()

    return modeler.model(
        target_id,
        alpha_seq,
        beta_seq,
        peptide_seq,
        model_fp,
        allotype=allotype,
        anchors=anchors,
    )


def sample_flanking_regions(
    init_model: pMHCII,
    peptide_seq: str,
    anchors: List[int],
    ensemble_dir: str,
    ensemble_label: str,
    n_conformations: int,
    n_iter: int,
    n_proc: int,
) -> None:
    """Sample the peptide flanking regions"""

    region_lens = (anchors[0] - 1, len(peptide_seq) - anchors[-1])

    os.makedirs(os.path.dirname(ensemble_dir.rstrip(os.sep)), exist_ok=True)

    sample(
        n_conformations,
        SimulatedAnnealingSampler,
        [init_model],
        {
            "chain_id": PEPTIDE_CHAIN_ID,
            "region_lens": region_lens,
            "n_iter": n_iter,
        },
        ensemble_dir,
        ensemble_label,
        n_proc=n_proc,
    )

    return


def main() -> None:
    """Resolve inputs, build the model, and sample the flanking regions."""

    args = parse_args()

    if args.pdb_id is not None:
        target_id = args.pdb_id
        alpha_seq, beta_seq, peptide_seq = load_from_pdb_id(args.pdb_id)
        template_record = load_template_record(args.pdb_id)
        allotype = args.allotype or load_allotype_from_record(template_record)
    else:
        target_id = args.target_id
        alpha_seq = args.alpha_seq
        beta_seq = args.beta_seq
        peptide_seq = args.peptide_seq
        allotype = args.allotype
        template_record = None

    print(f"[{target_id}] peptide: {peptide_seq} ({len(peptide_seq)} residues)")
    if allotype:
        print(f"[{target_id}] allotype: {';'.join(allotype)}")

    anchor_source = None

    if args.anchors is not None:
        anchors = list(args.anchors)
        anchor_source = "supplied"
    elif not args.estimate_anchors:
        anchors = load_anchors_from_record(template_record)
        if anchors is not None:
            anchor_source = "from template table"
    else:
        anchors = None

    if anchors is not None:
        if sorted(anchors) != anchors:
            raise ValueError(f"anchors must be in ascending order: {anchors}")
        if anchors[0] < 1 or anchors[-1] > len(peptide_seq):
            raise ValueError(
                f"anchors {anchors} fall outside peptide of length "
                f"{len(peptide_seq)}"
            )
        print(f"[{target_id}] anchors ({anchor_source}): {anchors}")

    model_fp = os.path.join(MODEL_DIR, f"{target_id}.pdb")

    if args.skip_modeling:
        if not os.path.exists(model_fp):
            raise FileNotFoundError(
                f"--skip-modeling given but no model at {model_fp}"
            )
        print(f"[{target_id}] reusing existing model: {model_fp}")
        model = pMHCII(fp=model_fp, anchors=anchors)
    else:
        print(f"[{target_id}] modeling -> {model_fp}")
        model = build_model(
            target_id,
            alpha_seq,
            beta_seq,
            peptide_seq,
            model_fp,
            anchors,
            allotype,
        )

    if anchors is None:
        anchors = estimate_anchors(model, spacing=args.anchor_spacing)
        print(f"[{target_id}] anchors (estimated from model): {anchors}")

    if args.skip_sampling:
        print(f"[{target_id}] sampling skipped")
        return

    ensemble_dir = os.path.join(ENSEMBLE_ROOT, target_id, args.ensemble_id)
    print(f"[{target_id}] sampling -> {ensemble_dir}")

    sample_flanking_regions(
        model,
        peptide_seq,
        anchors,
        ensemble_dir,
        f"{target_id}__{args.ensemble_id}",
        args.n_conformations,
        args.n_iter,
        args.n_proc,
    )

    print(f"[{target_id}] done")

    return


if __name__ == "__main__":

    main()
