"""Structure prediction module using ColabFold."""

import subprocess
from pathlib import Path
from typing import List, Optional
import logging

logger = logging.getLogger(__name__)


class ColabFoldPredictor:
    """Wrapper for ColabFold batch structure prediction."""

    def __init__(
        self,
        colabfold_command: str = "colabfold_batch",
        num_recycles: int = 3,
        num_models: int = 5
    ):
        """Initialize ColabFold predictor.

        Parameters
        ----------
        colabfold_command : str, optional
            Command to run ColabFold, by default "colabfold_batch".
        num_recycles : int, optional
            Number of recycles for structure prediction, by default 3.
        num_models : int, optional
            Number of models to generate, by default 5.
        """
        self.colabfold_command = colabfold_command
        self.num_recycles = num_recycles
        self.num_models = num_models

    def check_colabfold_available(self) -> bool:
        """Check if ColabFold is available in PATH.

        Returns
        -------
        bool
            True if colabfold_batch is available, False otherwise.
        """
        try:
            result = subprocess.run(
                [self.colabfold_command, "--help"],
                capture_output=True,
                timeout=10
            )
            return result.returncode == 0
        except (subprocess.TimeoutExpired, FileNotFoundError):
            return False

    def predict_structure(
        self,
        fasta_path: Path,
        output_dir: Path,
        mutation_name: str
    ) -> bool:
        """Predict structure for a single FASTA file.

        Parameters
        ----------
        fasta_path : Path
            Path to input FASTA file.
        output_dir : Path
            Directory to save structure predictions.
        mutation_name : str
            Name/identifier for the mutation.

        Returns
        -------
        bool
            True if prediction succeeded, False otherwise.
        """
        output_path = output_dir / mutation_name

        cmd = [
            self.colabfold_command,
            str(fasta_path),
            str(output_path),
            "--num-recycle", str(self.num_recycles),
            "--num-models", str(self.num_models)
        ]

        logger.info(f"Running ColabFold for {mutation_name}...")
        logger.debug(f"Command: {' '.join(cmd)}")

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=True
            )
            logger.info(f"Successfully predicted structure for {mutation_name}")
            return True
        except subprocess.CalledProcessError as e:
            logger.error(f"ColabFold failed for {mutation_name}: {e.stderr}")
            return False
        except Exception as e:
            logger.error(f"Unexpected error during ColabFold prediction: {e}")
            return False

    def predict_structures(
        self,
        fasta_paths: List[Path],
        output_dir: Path
    ) -> List[bool]:
        """Predict structures for multiple FASTA files.

        Parameters
        ----------
        fasta_paths : List[Path]
            List of paths to FASTA files.
        output_dir : Path
            Directory to save structure predictions.

        Returns
        -------
        List[bool]
            List of success flags (True/False) for each prediction.
        """
        if not self.check_colabfold_available():
            logger.error(f"ColabFold command '{self.colabfold_command}' not found in PATH")
            return [False] * len(fasta_paths)

        results = []
        for fasta_path in fasta_paths:
            mutation_name = fasta_path.stem
            success = self.predict_structure(fasta_path, output_dir, mutation_name)
            results.append(success)

        return results

    def get_pdb_files(self, output_dir: Path, mutation_name: str) -> List[Path]:
        """Get all PDB files generated for a mutation.

        Parameters
        ----------
        output_dir : Path
            Directory containing structure predictions.
        mutation_name : str
            Name/identifier for the mutation.

        Returns
        -------
        List[Path]
            List of paths to PDB files.
        """
        mutation_dir = output_dir / mutation_name
        if not mutation_dir.exists():
            return []

        pdb_files = sorted(mutation_dir.rglob("*.pdb"))
        return pdb_files

