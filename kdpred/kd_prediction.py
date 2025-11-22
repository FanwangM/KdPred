"""Kd prediction module using Prodigy."""

import subprocess
import statistics
from pathlib import Path
from typing import List, Dict, Optional
import pandas as pd
import logging

logger = logging.getLogger(__name__)


class ProdigyPredictor:
    """Wrapper for Prodigy Kd prediction."""

    def __init__(
        self,
        prodigy_command: str = "prodigy",
        prodigy_env_path: Optional[str] = None
    ):
        """Initialize Prodigy predictor.

        Parameters
        ----------
        prodigy_command : str, optional
            Command to run Prodigy, by default "prodigy".
        prodigy_env_path : Optional[str], optional
            Optional path to Prodigy virtual environment, by default None.
        """
        self.prodigy_command = prodigy_command
        self.prodigy_env_path = prodigy_env_path

    def check_prodigy_available(self) -> bool:
        """Check if Prodigy is available.

        Returns
        -------
        bool
            True if Prodigy is available, False otherwise.
        """
        try:
            if self.prodigy_env_path:
                # Check with virtual environment activation
                cmd = f"source {self.prodigy_env_path}/bin/activate && {self.prodigy_command} --help"
                result = subprocess.run(
                    cmd,
                    shell=True,
                    capture_output=True,
                    timeout=10
                )
            else:
                result = subprocess.run(
                    [self.prodigy_command, "--help"],
                    capture_output=True,
                    timeout=10
                )
            return result.returncode == 0
        except (subprocess.TimeoutExpired, FileNotFoundError):
            return False

    def predict_kd(self, pdb_path: Path) -> Optional[float]:
        """Predict Kd for a single PDB structure.

        Parameters
        ----------
        pdb_path : Path
            Path to PDB file.

        Returns
        -------
        Optional[float]
            Kd value in uM, or None if prediction failed.
        """
        try:
            if self.prodigy_env_path:
                # Use virtual environment
                cmd = (
                    f"source {self.prodigy_env_path}/bin/activate && "
                    f"cd {pdb_path.parent} && "
                    f"{self.prodigy_command} {pdb_path.name}"
                )
                result = subprocess.run(
                    cmd,
                    shell=True,
                    capture_output=True,
                    text=True,
                    check=True
                )
            else:
                # Run directly
                result = subprocess.run(
                    [self.prodigy_command, str(pdb_path)],
                    capture_output=True,
                    text=True,
                    check=True,
                    cwd=str(pdb_path.parent)
                )

            # Parse output - Prodigy outputs Kd in M, we convert to uM
            # Output format: "AG = -X.XX kcal/mol  (Kd = X.XXe-XX M at 25.0 C)"
            output_lines = result.stdout.split("\n")
            for line in output_lines:
                if "Kd =" in line and "M at" in line:
                    # Extract Kd value
                    kd_part = line.split("Kd =")[1].split("M at")[0].strip()
                    kd_molar = float(kd_part)
                    kd_um = kd_molar * 1e6  # Convert to uM
                    return kd_um

            logger.warning(f"Could not parse Kd from Prodigy output for {pdb_path}")
            return None

        except subprocess.CalledProcessError as e:
            logger.error(f"Prodigy failed for {pdb_path}: {e.stderr}")
            return None
        except Exception as e:
            logger.error(f"Unexpected error during Kd prediction: {e}")
            return None

    def predict_kd_for_mutation(
        self,
        pdb_files: List[Path],
        mutation_name: str
    ) -> Dict[str, float]:
        """Predict Kd for all PDB files of a mutation.

        Parameters
        ----------
        pdb_files : List[Path]
            List of PDB file paths.
        mutation_name : str
            Name/identifier for the mutation.

        Returns
        -------
        Dict[str, float]
            Dictionary mapping PDB file names to Kd values (in uM).
        """
        kd_values = {}

        for pdb_path in sorted(pdb_files):
            logger.info(f"Predicting Kd for {pdb_path.name} ({mutation_name})...")
            kd = self.predict_kd(pdb_path)
            if kd is not None:
                kd_values[pdb_path.name] = kd

        return kd_values

    def calculate_statistics(self, kd_values: List[float]) -> Dict[str, float]:
        """Calculate statistics for Kd values.

        Parameters
        ----------
        kd_values : List[float]
            List of Kd values in uM.

        Returns
        -------
        Dict[str, float]
            Dictionary with mean and standard deviation.
        """
        if not kd_values:
            return {"mean": 0.0, "stdev": 0.0}

        if len(kd_values) == 1:
            return {"mean": kd_values[0], "stdev": 0.0}

        return {
            "mean": statistics.mean(kd_values),
            "stdev": statistics.stdev(kd_values)
        }

    def save_results(
        self,
        results: Dict[str, Dict],
        output_path: Path
    ) -> None:
        """Save Kd prediction results to Excel file.

        Parameters
        ----------
        results : Dict[str, Dict]
            Dictionary mapping mutation names to their results.
            Each result dict contains 'kd_values' (list) and 'statistics' (dict).
        output_path : Path
            Path to save Excel file.
        """
        rows = []
        header = ["Mutation", "KD1 (uM)", "KD2 (uM)", "KD3 (uM)", "KD4 (uM)", "KD5 (uM)", "avg KD (uM)", "SD"]
        rows.append(header)

        for mutation_name, result in sorted(results.items()):
            kd_values = result.get("kd_values", [])
            stats = result.get("statistics", {})

            # Pad kd_values to 5 columns
            kd_row = kd_values[:5] + [None] * (5 - len(kd_values))

            row = [
                mutation_name,
                *kd_row,
                stats.get("mean", 0.0),
                stats.get("stdev", 0.0)
            ]
            rows.append(row)

        df = pd.DataFrame(rows[1:], columns=header)
        df.to_excel(output_path, index=False)
        logger.info(f"Saved Kd prediction results to {output_path}")

