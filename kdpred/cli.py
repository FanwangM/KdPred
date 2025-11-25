"""Command-line interface for deep mutational scanning."""

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Union

import numpy as np
import pandas as pd

from kdpred.kd_prediction import GaussianProcessPredictor, ProdigyPredictor
from kdpred.mutations import MutationGenerator
from kdpred.structure import ColabFoldPredictor
from kdpred.utils import (
    STANDARD_AMINO_ACIDS,
    ensure_directory,
    parse_mutations_file,
    read_lines,
    validate_mutations,
)


def setup_logging(verbose: bool = False):
    """Setup logging configuration.

    Parameters
    ----------
    verbose : bool, optional
        Enable verbose (DEBUG) logging, by default False.
    """
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def deep_mutational_scanning_pipeline(
    protein_seq_fpath: Union[Path, str],
    mutation_config_fpath: Union[Path, str],
    output_dir: Union[Path, str],
    residue_list: Optional[List[str]] = None,
    protein_name: str = "",
    colabfold_cmd: str = "colabfold_batch",
    job_type: str = "gp_multiple",  # "prodigy", "gp_single", or "gp_multiple"
    num_recycles: int = 3,
    num_models: int = 5,
    temperature: float = 25.0,
    distance_cutoff: float = 5.5,
    acc_threshold: float = 0.05,
    summary_results_fpath: Optional[Union[Path, str]] = None,
):
    """Run the deep mutational scanning pipeline.

    Parameters
    ----------
    protein_sequences : List[str]
        List of protein sequences.
    mutation_strings : List[str]
        List of mutation strings.
    output_dir : Path
        Output directory for results.
    residue_list : Optional[List[str]], optional
        List of residues for saturation mutations, by default None.
    colabfold_cmd : str, optional
        ColabFold command, by default "colabfold_batch".
    prodigy_cmd : str, optional
        Prodigy command, by default "prodigy".
    num_recycles : int, optional
        Number of recycles for ColabFold, by default 3.
    num_models : int, optional
        Number of models for ColabFold, by default 5.
    job_type : str, optional
        Type of Kd prediction model to use, by default "gp". The other option is "prodigy".

    """
    output_dir = Path(output_dir).expanduser().resolve()

    if residue_list is None:
        residue_list = STANDARD_AMINO_ACIDS

    # step 1: generate mutation sequences
    protein_seq = read_lines(Path(protein_seq_fpath))
    mutation_strings = read_lines(Path(mutation_config_fpath))
    # generate the mutated sequences and save as FASTA files
    seq_gen = MutationGenerator(protein_sequence=protein_seq, protein_name=protein_name)
    mutation_list = seq_gen.expand_saturation_mutations(
        mutation_strings=mutation_strings,
        residue_list=residue_list,
    )
    fasta_paths = seq_gen.generate_all_fastas(
        mutation_list=mutation_list,
        output_dir=output_dir,
        residue_list=residue_list,
    )

    # step 2: structure prediction with colabfold for each mutant
    # mutation info
    # pdb structure location directory
    # kd_pred_mean, kd_pred_std

    df_results = pd.DataFrame(
        columns=[
            "mutation",
            "pdb_file_paths",
            "kd_mean_prodigy_μM",
            "kd_std_prodigy_μM",
            "kd_mean_gp_μM",
            "kd_std_gp_μM",
            "AF2_status",
        ]
    )
    for idx, fasta_path in enumerate(fasta_paths):
        df_results.loc[idx, "mutation"] = fasta_path.stem

        colabfold_predictor = ColabFoldPredictor(
            colabfold_command=colabfold_cmd,
            num_recycles=num_recycles,
            num_models=num_models,
            mutation_name=fasta_path.stem,
        )
        colabfold_status = colabfold_predictor.predict_structure(
            fasta_path=fasta_path,
            output_dir=Path(output_dir).resolve(),
        )

        # if colabfold_status:
        #     df_results.loc[idx, "AF2_status"] = "Success"
        # else:
        #     df_results.loc[idx, "AF2_status"] = "Failed"

        if colabfold_status:
            df_results.loc[idx, "AF2_status"] = "Success"
            logging.info("Structure prediction succeeded for %s", fasta_path.stem)
            pdb_fpaths = colabfold_predictor.get_pdb_files(output_dir=output_dir)
            # record the location of the pdb files
            df_results.loc[idx, "pdb_file_paths"] = str(pdb_fpaths[0].parent)

            # step 3: Kd prediction with prodigy and ML models
            if job_type == "prodigy":
                prodigy_predictor = ProdigyPredictor(
                    temperature=temperature,
                    distance_cutoff=distance_cutoff,
                    acc_threshold=acc_threshold,
                )
                kd_values = prodigy_predictor.predict_kd_multiple(pdb_paths=pdb_fpaths)
                kd_pred_mean = np.mean(kd_values)
                kd_pred_std = np.std(kd_values)
                df_results.loc[idx, "kd_mean_prodigy_μM"] = kd_pred_mean
                df_results.loc[idx, "kd_std_prodigy_μM"] = kd_pred_std

            elif job_type == "gp_multiple":
                gp_predictor = GaussianProcessPredictor(
                    wdir=output_dir / fasta_path.stem,
                    model_type=job_type,
                    temperature=temperature,
                    distance_cutoff=distance_cutoff,
                    acc_threshold=acc_threshold,
                )
                kd_pred_mean, kd_pred_std = gp_predictor.predict_kd(pdb_fpath=None)
                df_results.loc[idx, "kd_mean_gp_μM"] = kd_pred_mean
                df_results.loc[idx, "kd_std_gp_μM"] = kd_pred_std
            elif job_type == "gp_single":
                gp_predictor = GaussianProcessPredictor(
                    wdir=output_dir / fasta_path.stem,
                    model_type=job_type,
                    temperature=temperature,
                    distance_cutoff=distance_cutoff,
                    acc_threshold=acc_threshold,
                )
                kd_pred_mean, kd_pred_std = gp_predictor.predict_kd(pdb_fpath=None)
                df_results.loc[idx, "kd_mean_gp_μM"] = kd_pred_mean
                df_results.loc[idx, "kd_std_gp_μM"] = kd_pred_std
            else:
                raise ValueError(
                    f"Unknown job type: {job_type}. Supported types are 'prodigy' and 'gp'."
                )

        # when the structure prediction fails
        else:
            df_results.loc[idx, "AF2_status"] = "Failed"
            df_results.loc[idx, "kd_mean_prodigy_μM"] = np.nan
            df_results.loc[idx, "kd_std_prodigy_μM"] = np.nan
            df_results.loc[idx, "kd_mean_gp_μM"] = np.nan
            df_results.loc[idx, "kd_std_gp_μM"] = np.nan
            logging.warning("Structure prediction failed for %s", fasta_path.stem)
            continue

    # step 5: save the summary results
    if summary_results_fpath is None:
        summary_results_fpath = output_dir / f"dms_results_{datetime.now().strftime('%Y%b%d')}.xlsx"

    df_results.to_csv(
        Path(summary_results_fpath).expanduser().resolve(),
        index=False,
    )
    logging.info("Summary results saved to %s", summary_results_fpath)

    return df_results


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description=(
            "Deep mutational scanning tool for protein-protein " "binding affinity prediction"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Full pipeline
  kdpred scan --protein sequences.txt --mutations mutations.txt \\
    --output results/

  # Only generate mutation sequences
  kdpred scan --protein sequences.txt --mutations mutations.txt \\
    --output results/ --skip-structure --skip-kd

Mutation format:
  Single mutation: Chain.Wildtype.Position.Mutant (e.g., "B.H.68.F")
  Multiple mutations: comma-separated (e.g., "B.H.68.F,A.K.42.R")
  Saturation mutation: Chain.Wildtype.Position (e.g., "B.H.68")
        """,
    )

    parser.add_argument(
        "--protein",
        type=str,
        required=True,
        help="Path to file containing protein sequences",
    )
    parser.add_argument(
        "--mutations", type=str, required=True, help="Path to file containing mutations"
    )
    parser.add_argument("--output", type=str, required=True, help="Output directory for results")
    parser.add_argument(
        "--residues",
        type=str,
        default=None,
        help="Path to file containing residues for saturation mutations",
    )
    parser.add_argument(
        "--colabfold-cmd",
        type=str,
        default="colabfold_batch",
        help="ColabFold command (default: colabfold_batch)",
    )
    parser.add_argument(
        "--prodigy-cmd",
        type=str,
        default="prodigy",
        help="Prodigy command (default: prodigy)",
    )
    parser.add_argument(
        "--num-recycles",
        type=int,
        default=3,
        help="Number of recycles for ColabFold (default: 3)",
    )
    parser.add_argument(
        "--num-models",
        type=int,
        default=5,
        help="Number of models for ColabFold (default: 5)",
    )
    parser.add_argument(
        "--skip-mutations",
        action="store_true",
        help="Skip mutation sequence generation",
    )
    parser.add_argument("--skip-structure", action="store_true", help="Skip structure prediction")
    parser.add_argument("--skip-kd", action="store_true", help="Skip Kd prediction")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable verbose logging")

    args = parser.parse_args()
    setup_logging(args.verbose)
    logger = logging.getLogger(__name__)

    # Validate input files
    protein_path = Path(args.protein)
    mutations_path = Path(args.mutations)
    output_dir = Path(args.output)

    if not protein_path.exists():
        logger.error("Protein file not found: %s", protein_path)
        sys.exit(1)

    if not mutations_path.exists():
        logger.error("Mutations file not found: %s", mutations_path)
        sys.exit(1)

    # Read input files
    logger.info("Reading input files...")
    protein_sequences = read_lines(str(protein_path))
    mutation_strings = parse_mutations_file(str(mutations_path))

    if not protein_sequences:
        logger.error("No protein sequences found in input file")
        sys.exit(1)

    if not mutation_strings:
        logger.error("No mutations found in input file")
        sys.exit(1)

    logger.info("Loaded %d protein chain(s)", len(protein_sequences))
    logger.info("Loaded %d mutation(s)", len(mutation_strings))

    # Validate mutations
    logger.info("Validating mutations...")
    all_valid, errors = validate_mutations(mutation_strings, protein_sequences)
    if not all_valid:
        logger.error("Mutation validation failed:")
        for error in errors:
            logger.error("  %s", error)
        sys.exit(1)

    logger.info("All mutations are valid")

    # Setup output directories
    ensure_directory(output_dir)
    mutations_dir = output_dir / "mutations"
    structures_dir = output_dir / "structures"
    ensure_directory(mutations_dir)
    ensure_directory(structures_dir)

    # Step 1: Generate mutation sequences
    if not args.skip_mutations:
        logger.info("=" * 60)
        logger.info("Step 1: Generating mutation sequences")
        logger.info("=" * 60)

        residue_list = None
        if args.residues:
            residue_path = Path(args.residues)
            if residue_path.exists():
                residue_list = read_lines(str(residue_path))
                logger.info("Using %d residues for saturation", len(residue_list))
            else:
                logger.warning("Residue file not found: %s, using default", residue_path)

        generator = MutationGenerator(protein_sequences)
        fasta_paths = generator.generate_all_fastas(
            mutation_strings, str(mutations_dir), residue_list
        )
        logger.info("Generated %d FASTA file(s)", len(fasta_paths))
    else:
        logger.info("Skipping mutation sequence generation")
        fasta_paths = list(mutations_dir.glob("*.fasta"))
        logger.info("Found %d existing FASTA file(s)", len(fasta_paths))

    # Step 2: Structure prediction
    if not args.skip_structure:
        logger.info("=" * 60)
        logger.info("Step 2: Predicting structures with ColabFold")
        logger.info("=" * 60)

        predictor = ColabFoldPredictor(
            colabfold_command=args.colabfold_cmd,
            num_recycles=args.num_recycles,
            num_models=args.num_models,
        )

        if not predictor.is_available():
            logger.error("ColabFold is not available")
            sys.exit(1)

        results = predictor.predict_structures([str(p) for p in fasta_paths], str(structures_dir))
        successful = sum(results)
        logger.info("Successfully predicted %d/%d structure(s)", successful, len(fasta_paths))

        if successful == 0:
            logger.error("No structures were successfully predicted")
            sys.exit(1)
    else:
        logger.info("Skipping structure prediction")

    # Step 3: Kd prediction
    if not args.skip_kd:
        logger.info("=" * 60)
        logger.info("Step 3: Predicting Kd values with Prodigy")
        logger.info("=" * 60)

        kd_predictor = ProdigyPredictor(prodigy_command=args.prodigy_cmd)

        if not kd_predictor.is_available():
            logger.error("Prodigy is not available")
            sys.exit(1)

        all_results = {}
        for fasta_path in fasta_paths:
            mutation_name = fasta_path.stem
            pdb_dir = structures_dir / mutation_name
            pdb_files = list(pdb_dir.glob("*.pdb")) if pdb_dir.exists() else []

            if not pdb_files:
                logger.warning("No PDB files found for %s", mutation_name)
                continue

            kd_dict = kd_predictor.predict_kd_for_mutation(
                [str(p) for p in pdb_files], mutation_name
            )
            kd_values = list(kd_dict.values())

            if kd_values:
                stats = kd_predictor.calculate_statistics(kd_values)
                all_results[mutation_name] = {"kd_values": kd_values, "statistics": stats}
                logger.info(
                    "%s: avg Kd = %.2f ± %.2f uM (n=%d)",
                    mutation_name,
                    stats["mean"],
                    stats["stdev"],
                    len(kd_values),
                )
            else:
                logger.warning("No Kd values obtained for %s", mutation_name)

        if all_results:
            output_file = output_dir / "kd_results.xlsx"
            kd_predictor.save_results(all_results, str(output_file))
            logger.info("=" * 60)
            logger.info("Pipeline completed successfully!")
            logger.info("Results saved to: %s", output_file)
        else:
            logger.error("No Kd predictions were obtained")
            sys.exit(1)
    else:
        logger.info("Skipping Kd prediction")
        logger.info("=" * 60)
        logger.info("Pipeline completed!")


if __name__ == "__main__":
    main()
