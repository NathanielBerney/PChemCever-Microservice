import os
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, List, Optional

from rdkit import Chem
from rdkit.Chem import Descriptors, MolSurf, GraphDescriptors, Fragments
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from xgboost import XGBRegressor

class PChemCeverHandler:
    """Handles LogP and LogD predictions using Zaw's JIT-trained models."""

    # These are the descriptors Zaw selected in the MLP scripts
    REQUIRED_DESCRIPTORS = [
        'PEOE_VSA7', 'VSA_EState6', 'PEOE_VSA6', 'MolMR', 'BCUT2D_LOGPLOW',
        'NumAromaticRings', 'SMR_VSA7', 'EState_VSA8', 'SlogP_VSA2', 'VSA_EState8',
        'VSA_EState10', 'BCUT2D_LOGPHI', 'SlogP_VSA10', 'SlogP_VSA5', 'Kappa3',
        'fr_Ar_OH', 'EState_VSA1', 'fr_halogen'
    ]

    def __init__(self, base_path: str = "./pchemcever/p_chem_CEVR") -> None:
        self.base_path = Path(base_path)
        self.models = {}
        self.scalers = {} # Stores {prop_model: {'min': val, 'max': val}}
        
        # Define the matrix of available properties and algorithms
        self.tasks = {
            "LogP": ["MLP", "RF", "SVM", "XGB"],
            "LogD": ["MLP", "RF", "SVM", "XGB"]
        }
        
        self.AVAILABLE_PROPERTIES = [f"{t}{a}" for t in self.tasks for a in self.tasks[t]]
        self._initialize_all_models()

    def _initialize_all_models(self) -> None:
        """Trains models in-memory using saved hyperparameters and reference data."""
        for task in self.tasks:
            data_path = self.base_path / task.lower() / "data"
            hp_path = self.base_path / task.lower() / "hyperparameters"
            
            # 1. Load Training Data to build the Scaling Anchors and fit the model
            try:
                # Assuming descriptors.csv and extract_data.csv are aligned by index
                desc_df = pd.read_csv(data_path / "descriptors1.csv", usecols=self.REQUIRED_DESCRIPTORS) #need to make sure it works for both, so just using descriptors1
                label_df = pd.read_csv(data_path / "extract_data.csv")
                y = label_df[task] # LogP or LogD

                # Calculate Scaling Anchors (Crucial for single SMILES prediction)
                self.scalers[task] = {
                    'min': desc_df.min(),
                    'max': desc_df.max()
                }

                # Normalize training data
                X_scaled = (desc_df - self.scalers[task]['min']) / (self.scalers[task]['max'] - self.scalers[task]['min'])
                X_scaled = X_scaled.fillna(0) # Handle zero variance

                for algo in self.tasks[task]:
                    model_id = f"{task}{algo}"
                    hp_file = hp_path / f"{algo.lower()}_no_lc.pkl"
                    
                    if hp_file.exists():
                        with open(hp_file, 'rb') as f:
                            params = pickle.load(f)
                        
                        # Instantiate the correct engine
                        model = self._create_model_engine(algo, params)
                        model.fit(X_scaled, y)
                        self.models[model_id] = model
                        print(f"Initialized {model_id}")

            except Exception as e:
                print(f"Failed to initialize {task} models: {e}")

    def _create_model_engine(self, algo: str, params: dict):
        """Maps saved hyperparameter indices to Scikit-Learn objects."""
        if algo == "MLP":
            # Map Zaw's choice indices back to actual values
            h_layers = [(150,100,50), (120,80,40) ,(100,50,30)][params.get('hidden_layer_sizes', 0)]
            act = ['relu', 'tanh', 'logistic'][params.get('activation', 0)]
            return MLPRegressor(hidden_layer_sizes=h_layers, activation=act, max_iter=500)
        elif algo == "RF":
            return RandomForestRegressor() # Expand with param mapping if needed
        elif algo == "SVM":
            return SVR()
        elif algo == "XGB":
            return XGBRegressor()
        return None

    def _compute_descriptors(self, smiles: str) -> pd.DataFrame:
        """Computes the specific 18 RDKit descriptors Zaw required."""
        mol = Chem.MolFromSmiles(smiles)
        if not mol: return None
        
        d = {
            'PEOE_VSA7': MolSurf.PEOE_VSA7(mol),
            'VSA_EState6': MolSurf.VSA_EState6(mol),
            'PEOE_VSA6': MolSurf.PEOE_VSA6(mol),
            'MolMR': Descriptors.MolMR(mol),
            'BCUT2D_LOGPLOW': Descriptors.BCUT2D_LOGPLOW(mol),
            'NumAromaticRings': Descriptors.NumAromaticRings(mol),
            'SMR_VSA7': MolSurf.SMR_VSA7(mol),
            'EState_VSA8': MolSurf.EState_VSA8(mol),
            'SlogP_VSA2': MolSurf.SlogP_VSA2(mol),
            'VSA_EState8': MolSurf.VSA_EState8(mol),
            'VSA_EState10': MolSurf.VSA_EState10(mol),
            'BCUT2D_LOGPHI': Descriptors.BCUT2D_LOGPHI(mol),
            'SlogP_VSA10': MolSurf.SlogP_VSA10(mol),
            'SlogP_VSA5': MolSurf.SlogP_VSA5(mol),
            'Kappa3': GraphDescriptors.Kappa3(mol),
            'fr_Ar_OH': Fragments.fr_Ar_OH(mol),
            'EState_VSA1': MolSurf.EState_VSA1(mol),
            'fr_halogen': Fragments.fr_halogen(mol)
        }
        return pd.DataFrame([d])

    def process_multiple_properties_batch(self, smiles_list: List[str], property_list: List[str]) -> List[Dict[str, Any]]:
        valid_props = [p for p in property_list if p in self.AVAILABLE_PROPERTIES]
        final_results = []

        for smiles in smiles_list:
            res_entry = {"smiles": smiles, "status": "success", "results": {}, "error": None}
            try:
                raw_desc = self._compute_descriptors(smiles)
                if raw_desc is None:
                    raise ValueError("Invalid SMILES")

                for prop in valid_props:
                    # Identify if it's LogP or LogD task to get correct scaler
                    task_type = "LogP" if "LogP" in prop else "LogD"
                    
                    # Scale using the Training Anchors
                    X = (raw_desc - self.scalers[task_type]['min']) / (self.scalers[task_type]['max'] - self.scalers[task_type]['min'])
                    X = X.fillna(0)
                    
                    pred = self.models[prop].predict(X)[0]
                    res_entry["results"][prop] = {
                        "property": prop, "status": "success", "results": float(pred), "error": None
                    }
            except Exception as e:
                res_entry.update({"status": "error", "error": str(e)})
            
            final_results.append(res_entry)
        return final_results

    def process_multiple_properties(self, smiles: str, property_list: List[str]) -> Dict[str, Any]:
        results = self.process_multiple_properties_batch([smiles], property_list)
        return results[0] if results else {}