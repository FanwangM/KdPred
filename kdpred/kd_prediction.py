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
        prodigy_command: str = "prodigy"
    ):
        """Initialize Prodigy predictor.

        Parameters
        ----------
        prodigy_command : str, optional
            Command to run Prodigy, by default "prodigy".

        """
        self.prodigy_command = prodigy_command

        # check if prodigy is installed in the current environment
        try:
            subprocess.run(
                [self.prodigy_command, "--help"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
                check=True
            )
        except Exception:
            raise FileNotFoundError(
                f"Prodigy command '{self.prodigy_command}' not found or not working in current environment."
            )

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
        result = subprocess.run(
            [self.prodigy_command, str(pdb_path)],
            capture_output=True,
            text=True,
            check=True,
            cwd=str(pdb_path.parent)
        )
        # Parse output - Prodigy outputs Kd in M, we convert to uM
        # Output format: [++] Predicted binding affinity (kcal.mol-1):     -9.4
        output_lines = result.stdout.split("\n")
        kd = float(output_lines[-3].split()[-1]) * 1000000

        return kd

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

