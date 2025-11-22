"""Command-line interface for deep mutational scanning."""

import argparse
import logging
import sys
from pathlib import Path
from typing import List

from kdpred.mutations import MutationGenerator
from kdpred.structure import ColabFoldPredictor
from kdpred.kd_prediction import ProdigyPredictor
from kdpred.utils import (
    read_lines,
    validate_mutations,
    ensure_directory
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
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )


def parse_mutations_file(filepath: Path) -> List[str]:
    """Parse mutations from a file.

    Each line can contain:
    - Single mutation: "B.H.68.F"
    - Multiple mutations (comma-separated): "B.H.68.F,A.K.42.R"
    - Saturation mutation (3 parts): "B.H.68"

    Parameters
    ----------
    filepath : Path
        Path to mutations file.

    Returns
    -------
    List[str]
        List of mutation strings.
    """
    lines = read_lines(str(filepath))
    mutations = []

    for line in lines:
        # Remove comments
        if "#" in line:
            line = line.split("#")[0].strip()
        if not line:
            continue

        mutations.append(line)

    return mutations


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Deep mutational scanning tool for protein-protein binding affinity prediction",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Full pipeline
  kdpred scan --protein sequences.txt --mutations mutations.txt --output results/

  # Only generate mutation sequences
  kdpred scan --protein sequences.txt --mutations mutations.txt --output results/ --skip-structure --skip-kd

  # Only structure prediction (assuming FASTA files exist)
  kdpred scan --protein sequences.txt --mutations mutations.txt --output results/ --skip-mutations --skip-kd

  # Only Kd prediction (assuming structures exist)
  kdpred scan --protein sequences.txt --mutations mutations.txt --output results/ --skip-mutations --skip-structure

Mutation format:
  Single mutation: Chain.Wildtype.Position.Mutant (e.g., "B.H.68.F")
  Multiple mutations: comma-separated (e.g., "B.H.68.F,A.K.42.R")
  Saturation mutation: Chain.Wildtype.Position (e.g., "B.H.68")
        """
    )

    # Required arguments
    parser.add_argument(
        "--protein",
        type=str,
        required=True,
        help="Path to file containing protein sequences (one per line, one per chain)"
    )
    parser.add_argument(
        "--mutations",
        type=str,
        required=True,
        help="Path to file containing mutations (one per line)"
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output directory for results"
    )

    # Optional arguments
    parser.add_argument(
        "--residues",
        type=str,
        default=None,
        help="Path to file containing residues for saturation mutations (default: all 20 amino acids)"
    )
    parser.add_argument(
        "--colabfold-cmd",
        type=str,
        default="colabfold_batch",
        help="ColabFold command (default: colabfold_batch)"
    )
    parser.add_argument(
        "--prodigy-cmd",
        type=str,
        default="prodigy",
        help="Prodigy command (default: prodigy)"
    )
    parser.add_argument(
        "--prodigy-env",
        type=str,
        default=None,
        help="Path to Prodigy virtual environment (optional)"
    )
    parser.add_argument(
        "--num-recycles",
        type=int,
        default=3,
        help="Number of recycles for ColabFold (default: 3)"
    )
    parser.add_argument(
        "--num-models",
        type=int,
        default=5,
        help="Number of models for ColabFold (default: 5)"
    )

    # Skip options
    parser.add_argument(
        "--skip-mutations",
        action="store_true",
        help="Skip mutation sequence generation (assume FASTA files exist)"
    )
    parser.add_argument(
        "--skip-structure",
        action="store_true",
        help="Skip structure prediction (assume PDB files exist)"
    )
    parser.add_argument(
        "--skip-kd",
        action="store_true",
        help="Skip Kd prediction"
    )

    # Other options
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable verbose logging"
    )

    args = parser.parse_args()
    setup_logging(args.verbose)
    logger = logging.getLogger(__name__)

    # Validate input files
    protein_path = Path(args.protein)
    mutations_path = Path(args.mutations)
    output_dir = Path(args.output)

    if not protein_path.exists():
        logger.error(f"Protein file not found: {protein_path}")
        sys.exit(1)

    if not mutations_path.exists():
        logger.error(f"Mutations file not found: {mutations_path}")
        sys.exit(1)

    # Read input files
    logger.info("Reading input files...")
    protein_sequences = read_lines(str(protein_path))
    mutation_strings = parse_mutations_file(mutations_path)

    if not protein_sequences:
        logger.error("No protein sequences found in input file")
        sys.exit(1)

    if not mutation_strings:
        logger.error("No mutations found in input file")
        sys.exit(1)

    logger.info(f"Loaded {len(protein_sequences)} protein chain(s)")
    logger.info(f"Loaded {len(mutation_strings)} mutation(s)")

    # Validate mutations
    logger.info("Validating mutations...")
    all_valid, errors = validate_mutations(mutation_strings, protein_sequences)
    if not all_valid:
        logger.error("Mutation validation failed:")
        for error in errors:
            logger.error(f"  {error}")
        sys.exit(1)

    logger.info("All mutations are valid")

    # Setup output directories
    ensure_directory(output_dir)
    mutations_dir = output_dir / "mutations"
    structures_dir = output_dir / "structures"
    ensure_directory(mutations_dir)
    ensure_directory(structures_dir)

    # Step 1: Generate mutation sequences
    fasta_paths = []
    if not args.skip_mutations:
        logger.info("=" * 60)
        logger.info("Step 1: Generating mutation sequences")
        logger.info("=" * 60)

        # Read residue list if provided
        residue_list = None
        if args.residues:
            residue_path = Path(args.residues)
            if residue_path.exists():
                residue_list = read_lines(str(residue_path))
                logger.info(f"Using {len(residue_list)} residues for saturation")
            else:
                logger.warning(f"Residue file not found: {residue_path}, using default")

        generator = MutationGenerator(protein_sequences)
        fasta_paths = generator.generate_all_fastas(
            mutation_strings,
            mutations_dir,
            residue_list
        )
        logger.info(f"Generated {len(fasta_paths)} FASTA file(s)")
    else:
        logger.info("Skipping mutation sequence generation")
        # Find existing FASTA files
        fasta_paths = list(mutations_dir.glob("*.fasta"))
        logger.info(f"Found {len(fasta_paths)} existing FASTA file(s)")

    # Step 2: Structure prediction
    predictor = ColabFoldPredictor(
        colabfold_command=args.colabfold_cmd,
        num_recycles=args.num_recycles,
        num_models=args.num_models
    )

    if not args.skip_structure:
        logger.info("=" * 60)
        logger.info("Step 2: Predicting structures with ColabFold")
        logger.info("=" * 60)

        if not predictor.check_colabfold_available():
            logger.error("ColabFold is not available. Please install it or check your PATH.")
            sys.exit(1)

        results = predictor.predict_structures(fasta_paths, structures_dir)
        successful = sum(results)
        logger.info(f"Successfully predicted {successful}/{len(fasta_paths)} structure(s)")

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

        kd_predictor = ProdigyPredictor(
            prodigy_command=args.prodigy_cmd,
            prodigy_env_path=args.prodigy_env
        )

        if not kd_predictor.check_prodigy_available():
            logger.error("Prodigy is not available. Please install it or check your PATH.")
            sys.exit(1)

        # Collect results
        all_results = {}

        for fasta_path in fasta_paths:
            mutation_name = fasta_path.stem
            pdb_files = predictor.get_pdb_files(structures_dir, mutation_name)

            if not pdb_files:
                logger.warning(f"No PDB files found for {mutation_name}")
                continue

            kd_values_dict = kd_predictor.predict_kd_for_mutation(pdb_files, mutation_name)
            kd_values = list(kd_values_dict.values())

            if kd_values:
                stats = kd_predictor.calculate_statistics(kd_values)
                all_results[mutation_name] = {
                    "kd_values": kd_values,
                    "statistics": stats
                }
                logger.info(
                    f"{mutation_name}: avg Kd = {stats['mean']:.2f} ± {stats['stdev']:.2f} uM "
                    f"(n={len(kd_values)})"
                )
            else:
                logger.warning(f"No Kd values obtained for {mutation_name}")

        # Save results
        if all_results:
            output_file = output_dir / "kd_results.xlsx"
            kd_predictor.save_results(all_results, output_file)
            logger.info("=" * 60)
            logger.info("Pipeline completed successfully!")
            logger.info(f"Results saved to: {output_file}")
        else:
            logger.error("No Kd predictions were obtained")
            sys.exit(1)
    else:
        logger.info("Skipping Kd prediction")
        logger.info("=" * 60)
        logger.info("Pipeline completed!")


if __name__ == "__main__":
    main()

