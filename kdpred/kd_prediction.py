"""Kd prediction module using Prodigy."""

import subprocess
import numpy as np
from collections import OrderedDict
from pathlib import Path
from typing import List, Dict, Optional
import pandas as pd
import logging
import joblib
from prodigy_prot.modules.prodigy import Prodigy
from prodigy_prot.modules.parsers import parse_structure
from joblib import Parallel, delayed

logger = logging.getLogger(__name__)

# load the GP models into memory for efficiency
GP_SINGLE_MODEL = joblib.load(Path(__file__).parent / "gp_model_single_AF2.pkl")
GP_MULTIPLE_MODEL = joblib.load(Path(__file__).parent / "gp_model_multiple_AF2.pkl")
PCA_SINGLE_MODEL = joblib.load(Path(__file__).parent / "pca_single_AF2.joblib")
PCA_MULTIPLE_MODEL = joblib.load(Path(__file__).parent / "pca_multiple_AF2.joblib")


class ProdigyPredictor:
    """Wrapper for Prodigy Kd prediction."""

    def __init__(
        self,
        temperature: float = 25.0,
        distance_cutoff: float = 5.5,
        acc_threshold: float = 0.05,
    ):
        """Initialize Prodigy predictor.

        Parameters
        ----------
        temperature : float, optional
            temperatureerature in Celsius, by default 25.0.
        distance_cutoff : float, optional
            Distance cutoff with default 5.5.
        acc_threshold : float, optional
            Acceptance threshold, by default 0.05.

        """
        self.temperature = temperature
        self.distance_cutoff = distance_cutoff
        self.acc_threshold = acc_threshold

    def feature_gen_single(self, pdb_path: Path | str) -> dict:
        """Predict Kd for a single PDB structure.

        Parameters
        ----------
        pdb_path : Path
            Path to PDB file. Supports ".pdb", ".cif", ".ent" formats.

        Returns
        -------
        prodigy_results : dict
            Dictionary of Prodigy features.

        """
        pdb_path = Path(pdb_path).expanduser().resolve()
        structures, _, _ = parse_structure(pdb_path)
        prodigy_model = Prodigy(
            model=structures[0],
            name=pdb_path.name,
            selection=None,
            temp=self.temperature,
        )  # type: ignore
        logger.info(f"Predicting Kd for {pdb_path.name}...")

        prodigy_model.predict(
            temp=self.temperature,
            distance_cutoff=self.distance_cutoff,
            acc_threshold=self.acc_threshold,
        )
        prodigy_results = prodigy_model.as_dict()
        # convert the unit of kd to µM
        prodigy_results["kd_val"] = prodigy_model.kd_val * 1.0e6
        prodigy_results.pop("model", None)
        prodigy_results.pop("selection", None)

        return prodigy_results

    def predict_kd_multiple(self, pdb_paths: List[Path]) -> List[float]:
        """Predict Kd for multiple PDB structures.

        Parameters
        ----------
        pdb_paths : List[Path]
            List of PDB file paths.

        """
        prodigy_results = Parallel(n_jobs=-1)(
            delayed(self.feature_gen_single)(pdb_path) for pdb_path in pdb_paths
        )
        kd_values = [
            float(result["kd_val"]) if result is not None else float("NaN")
            for result in prodigy_results
        ]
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

    def __init__(
        self,
        wdir: Path,
        model_type: str = "multiple",
        temperature: float = 25.0,
        distance_cutoff: float = 5.5,
        acc_threshold: float = 0.05,
    ):
        """Initialize Gaussian Process predictor."""
        self.wdir = Path(wdir).expanduser().resolve()
        self.model_type = model_type
        self.temperature = temperature
        self.distance_cutoff = distance_cutoff
        self.acc_threshold = acc_threshold
        # load the GP model
        self.gp_model, self.pca_model = self.load_model()

    def load_model(self):
        """Load the Gaussian Process model."""
        # TODO: add pkl files to the package data
        if self.model_type.lower() == "gp_multiple":
            gp_model = GP_MULTIPLE_MODEL
            pca_model = PCA_MULTIPLE_MODEL
        elif self.model_type.lower() == "gp_single":
            gp_model = GP_SINGLE_MODEL
            pca_model = PCA_SINGLE_MODEL
        else:
            raise ValueError("model_type must be either 'gp_multiple' or 'gp_single'")

        return gp_model, pca_model

    def _predict_kd_single_pdb(self, pdb_fpath: Path) -> float:
        # check if pdb_fpath is a directory or a file
        pdb_fpath = Path(pdb_fpath).expanduser().resolve()
        if pdb_fpath.is_dir():
            # get all the pdb files in the working directory
            pdb_fpaths = list(pdb_fpath.glob("*.pdb"))
            # get the top pdb file
            pdb_fpaths.sort()
            pdb_fpath = [
                pdb_fpath for pdb_fpath in pdb_fpaths if "rank_001" in pdb_fpath.name
            ][0]

        # prepare features
        prodigy_pred = ProdigyPredictor(
            temperature=self.temperature,
            distance_cutoff=self.distance_cutoff,
            acc_threshold=self.acc_threshold,
        )
        prodigy_features = prodigy_pred.feature_gen_single(pdb_fpath)
        prodigy_features.pop("kd_val", None)
        # convert the features to a pandas dataframe
        df_feat_sub = pd.DataFrame([prodigy_features]).to_numpy()
        # post-process the features
        # pca object for single-feature case
        feats_pca = self.pca_model.transform(df_feat_sub)
        # perform the inference
        kd_pred = self.gp_model.predict(feats_pca)

        return kd_pred

    def _predict_kd_multiple_pdbs(
        self,
        temperature: float = 25.0,
        distance_cutoff: float = 5.5,
        acc_threshold: float = 0.05,
    ) -> np.ndarray:
        """Prepare features for Gaussian Process model."""
        # get all the pdb files in the working directory
        pdb_fpaths = list(self.wdir.glob("*.pdb"))
        # sort the pdb files
        pdb_fpaths.sort()

        df_feats_list = []
        # load the data
        for pdb_fpath in pdb_fpaths:
            prodigy_pred = ProdigyPredictor(
                temperature=self.temperature,
                distance_cutoff=self.distance_cutoff,
                acc_threshold=self.acc_threshold,
            )
            prodigy_features = prodigy_pred.feature_gen_single(pdb_fpath)
            prodigy_features.pop("kd_val", None)
            # convert the features to a pandas dataframe
            df_feat_sub = pd.DataFrame([prodigy_features])
            df_feats_list.append(df_feat_sub)

        # combine the dataframes vertically
        df_feats = pd.concat(df_feats_list, ignore_index=True)

        # post-process the features
        # pca object for multiple-feature case

        feats_pca = self.pca_model.transform(df_feats)

        # perform the inference
        kd_pred = self.gp_model.predict(feats_pca)

        return kd_pred
