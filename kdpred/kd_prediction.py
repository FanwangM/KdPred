"""Kd prediction module using Prodigy."""

import subprocess
import numpy as np
from collections import OrderedDict
from pathlib import Path
from typing import List, Dict, Optional
import pandas as pd
import logging
from prodigy_prot.modules.prodigy import Prodigy
from prodigy_prot.modules.parsers import parse_structure
from joblib import Parallel, delayed

logger = logging.getLogger(__name__)


class ProdigyPredictor:
    """Wrapper for Prodigy Kd prediction."""

    def __init__(
        self,
        temp: float = 25.0, distance_cutoff: float = 5.5, acc_threshold: float = 0.05,
    ):
        """Initialize Prodigy predictor.

        Parameters
        ----------
        temp : float, optional
            Temperature in Celsius, by default 25.0.
        distance_cutoff : float, optional
            Distance cutoff with default 5.5.
        acc_threshold : float, optional
            Acceptance threshold, by default 0.05.

        """
        self.temp = temp
        self.distance_cutoff = distance_cutoff
        self.acc_threshold = acc_threshold

    def predict_kd_single(self, pdb_path: Path) -> float:
        """Predict Kd for a single PDB structure.

        Parameters
        ----------
        pdb_path : Path
            Path to PDB file. Supports ".pdb", ".cif", ".ent" formats.

        Returns
        -------
        kd : float
            Kd value in uM.

        """
        structures, _, _ = parse_structure(pdb_path)
        prodigy_model = Prodigy(
            model=structures[0],
            name=pdb_path.name,
            selection=None,
            temp=self.temp,
        ) # type: ignore
        logger.info(f"Predicting Kd for {pdb_path.name}...")

        prodigy_model.predict(
            temp=self.temp,
            distance_cutoff=self.distance_cutoff,
            acc_threshold=self.acc_threshold,
        )
        kd = prodigy_model.kd_val * 1.e6

        return kd

    def predict_kd_multiple(self, pdb_paths: List[Path]) -> List[float]:
        """Predict Kd for multiple PDB structures.

        Parameters
        ----------
        pdb_paths : List[Path]
            List of PDB file paths.
        """

        kd_values = Parallel(n_jobs=-1)(
            delayed(self.predict_kd_single)(pdb_path) for pdb_path in pdb_paths
        )
        # convert kd_values to list
        kd_values = list(kd_values)
        kd_values = [float(kd) if kd is not None else float("NaN") for kd in kd_values]
        logger.info(f"Predicted Kd values for {len(kd_values)} PDB structures")

        self.kd_values = kd_values

        return kd_values

    def aggregate_kd_values(self, mutation_name: str) -> dict:
        """Aggregate Kd values and return a dictionary.

        Returns
        -------
        float
            Aggregated Kd value in uM.
        """
        # build a dictionary so that we can convert to pandas dataframe in the future

        kd_dict = OrderedDict()
        kd_dict["Mutation"] = mutation_name
        for idx, kd in enumerate(self.kd_values):
            kd_dict[f"Kd{idx + 1} (µM)"] = kd

        kd_dict["avg Kd (µM)"] = np.nanmean(self.kd_values)
        kd_dict["SD (µM)"] = np.nanstd(self.kd_values)

        return kd_dict


class GaussianProcessPredictor:
    """Gaussian Process regression model for Kd prediction."""

    def __init__(self, wdir: Path):
        """Initialize Gaussian Process predictor."""
        self.wdir = Path(wdir).expanduser().resolve()

    def predict_kd(self, ) -> np.ndarray:
        """Predict Kd values for a given input."""

        # predict the Kd values

        #

        pass

    def prepare_feat(self, ) -> np.ndarray:
        """Prepare features for Gaussian Process model."""
        # get all the pdb files in the working directory
        pdb_fpaths = list(self.wdir.glob("*.pdb"))
        # sort the pdb files
        pdb_fpaths.sort()

        # load the data


        # process the data

        # generate the features

        # post-process the features

        pass
