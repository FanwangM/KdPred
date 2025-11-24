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
PCA_SINGLE_MODEL = joblib.load(Path(__file__).parent / "pca_single_AF2.pkl")
PCA_MULTIPLE_MODEL = joblib.load(Path(__file__).parent / "pca_multiple_AF2.pkl")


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
        model_type: str = "gp_multiple",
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

    def predict_kd(
        self,
        pdb_fpath: Optional[Path] = None,
    ) -> float | np.ndarray:
        """Predict Kd values for one or many PDBs in a single batch (one mutant type)."""

        if pdb_fpath is None:
            pdb_paths = sorted(self.wdir.glob("*.pdb"))
        else:
            pdb_source = Path(pdb_fpath).expanduser().resolve()
            if pdb_source.is_dir():
                pdb_paths = sorted(pdb_source.glob("*.pdb"))
                rank_001 = [p for p in pdb_paths if "rank_001" in p.name]
                pdb_paths = (
                    [rank_001[0] if rank_001 else pdb_paths[0]] if pdb_paths else []
                )
            else:
                pdb_paths = [pdb_source]

        if not pdb_paths:
            raise FileNotFoundError("No PDB files found for prediction.")

        prodigy_pred = ProdigyPredictor(
            temperature=self.temperature,
            distance_cutoff=self.distance_cutoff,
            acc_threshold=self.acc_threshold,
        )

        df_feat_list = []
        for idx, pdb_path in enumerate(pdb_paths):
            feat_dict = prodigy_pred.feature_gen_single(pdb_path)
            print(f"logkd from prodigy: {np.log10(float(feat_dict['kd_val']))} µM")
            feat_dict.pop("kd_val", None)
            df_features_tmp = pd.DataFrame(feat_dict, index=[0])
            df_features_tmp = df_features_tmp[
                [
                    "ICs",
                    "nis_a",
                    "nis_c",
                    "ba_val",
                    "AA",
                    "PP",
                    "CC",
                    "AP",
                    "CP",
                    "AC",
                ]
            ]
            df_features_tmp.columns = [
                col + f"_{idx}" for col in df_features_tmp.columns
            ]

            df_feat_list.append(df_features_tmp)

        df_feats = pd.concat(df_feat_list, axis=1)
        print(df_feats.head())
        # check if df_feats has nan values
        if df_feats.isnull().values.any():
            print("Feature matrix contains NaN values. Cannot proceed.")

        feats_pca = self.pca_model.transform(df_feats.to_numpy())
        kd_pred = self.gp_model.predict(feats_pca)

        return kd_pred
