import os
import pickle
import numpy as np
np.float = float    # Fix for RDKit/NumPy compatibility
np.int = int        # Just in case RDKit looks for this too
import pandas as pd
from pathlib import Path
from typing import Dict, Any, List, Optional

from rdkit import Chem
from rdkit.Chem import Descriptors, MolSurf, GraphDescriptors, Fragments
from rdkit.ML.Descriptors import MoleculeDescriptors
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from xgboost import XGBRegressor

class PChemCeverHandler:
    """Handles LogP and LogD predictions using Zaw's JIT-trained models."""

    ALL_DESCRIPTORS = "MaxEStateIndex,MinEStateIndex,MaxAbsEStateIndex,MinAbsEStateIndex,qed,MolWt,HeavyAtomMolWt,ExactMolWt,NumValenceElectrons,NumRadicalElectrons,FpDensityMorgan1,FpDensityMorgan2,FpDensityMorgan3,BCUT2D_MWHI,BCUT2D_MWLOW,BCUT2D_CHGHI,BCUT2D_CHGLO,BCUT2D_LOGPHI,BCUT2D_LOGPLOW,BCUT2D_MRHI,BCUT2D_MRLOW,BalabanJ,BertzCT,Chi0,Chi0n,Chi0v,Chi1,Chi1n,Chi1v,Chi2n,Chi2v,Chi3n,Chi3v,Chi4n,Chi4v,HallKierAlpha,Ipc,Kappa1,Kappa2,Kappa3,LabuteASA,PEOE_VSA1,PEOE_VSA10,PEOE_VSA11,PEOE_VSA12,PEOE_VSA13,PEOE_VSA14,PEOE_VSA2,PEOE_VSA3,PEOE_VSA4,PEOE_VSA5,PEOE_VSA6,PEOE_VSA7,PEOE_VSA8,PEOE_VSA9,SMR_VSA1,SMR_VSA10,SMR_VSA2,SMR_VSA3,SMR_VSA4,SMR_VSA5,SMR_VSA6,SMR_VSA7,SMR_VSA8,SMR_VSA9,SlogP_VSA1,SlogP_VSA10,SlogP_VSA11,SlogP_VSA12,SlogP_VSA2,SlogP_VSA3,SlogP_VSA4,SlogP_VSA5,SlogP_VSA6,SlogP_VSA7,SlogP_VSA8,SlogP_VSA9,TPSA,EState_VSA1,EState_VSA10,EState_VSA11,EState_VSA2,EState_VSA3,EState_VSA4,EState_VSA5,EState_VSA6,EState_VSA7,EState_VSA8,EState_VSA9,VSA_EState1,VSA_EState10,VSA_EState2,VSA_EState3,VSA_EState4,VSA_EState5,VSA_EState6,VSA_EState7,VSA_EState8,VSA_EState9,FractionCSP3,HeavyAtomCount,NHOHCount,NOCount,NumAliphaticCarbocycles,NumAliphaticHeterocycles,NumAliphaticRings,NumAromaticCarbocycles,NumAromaticHeterocycles,NumAromaticRings,NumHAcceptors,NumHDonors,NumHeteroatoms,NumRotatableBonds,NumSaturatedCarbocycles,NumSaturatedHeterocycles,NumSaturatedRings,RingCount,MolLogP,MolMR,fr_Al_COO,fr_Al_OH,fr_Al_OH_noTert,fr_ArN,fr_Ar_COO,fr_Ar_N,fr_Ar_NH,fr_Ar_OH,fr_COO,fr_COO2,fr_C_O,fr_C_O_noCOO,fr_C_S,fr_HOCCN,fr_Imine,fr_NH0,fr_NH1,fr_NH2,fr_N_O,fr_Ndealkylation1,fr_Ndealkylation2,fr_Nhpyrrole,fr_SH,fr_aldehyde,fr_alkyl_carbamate,fr_alkyl_halide,fr_allylic_oxid,fr_amide,fr_amidine,fr_aniline,fr_aryl_methyl,fr_azide,fr_azo,fr_barbitur,fr_benzene,fr_benzodiazepine,fr_bicyclic,fr_diazo,fr_dihydropyridine,fr_epoxide,fr_ester,fr_ether,fr_furan,fr_guanido,fr_halogen,fr_hdrzine,fr_hdrzone,fr_imidazole,fr_imide,fr_isocyan,fr_isothiocyan,fr_ketone,fr_ketone_Topliss,fr_lactam,fr_lactone,fr_methoxy,fr_morpholine,fr_nitrile,fr_nitro,fr_nitro_arom,fr_nitro_arom_nonortho,fr_nitroso,fr_oxazole,fr_oxime,fr_para_hydroxylation,fr_phenol,fr_phenol_noOrthoHbond,fr_phos_acid,fr_phos_ester,fr_piperdine,fr_piperzine,fr_priamide,fr_prisulfonamd,fr_pyridine,fr_quatN,fr_sulfide,fr_sulfonamd,fr_sulfone,fr_term_acetylene,fr_tetrazole,fr_thiazole,fr_thiocyan,fr_thiophene,fr_unbrch_alkane,fr_urea"

    # These are the descriptors Zaw selected in the MLP scripts
    AVAILABLE_PROPERTIES = [
        'PEOE_VSA7', 'VSA_EState6', 'PEOE_VSA6', 'MolMR', 'BCUT2D_LOGPLOW',
        'NumAromaticRings', 'SMR_VSA7', 'EState_VSA8', 'SlogP_VSA2', 'VSA_EState8',
        'VSA_EState10', 'BCUT2D_LOGPHI', 'SlogP_VSA10', 'SlogP_VSA5', 'Kappa3',
        'fr_Ar_OH', 'EState_VSA1', 'fr_halogen'
    ]
    REQUIRED_DESCRIPTORS = ALL_DESCRIPTORS.split(",")

    def __init__(self) -> None:
        script_dir = Path(__file__).resolve().parent
        self.base_path = script_dir / "pchemcever/p_chem_CEVR"
        self.models = {}
        self.scalers = {} # Stores {prop_model: {'min': val, 'max': val}}
        
        # Define the matrix of available properties and algorithms
        self.tasks = {
            "logP": ["MLP", "RF", "SVM", "XGB"],
            "logD": ["MLP", "RF", "SVM", "XGB"]
        }
        
        self.AVAILABLE_PROPERTIES = [f"{t}{a}" for t in self.tasks for a in self.tasks[t]]
        self._initialize_all_models()

    def _initialize_all_models(self) -> None:
        """Trains models in-memory using saved hyperparameters and reference data."""
        for task in self.tasks:
            data_path = self.base_path / task / "data"
            hp_path = self.base_path / task / "hyperparameters"
            
            # 1. Load Training Data to build the Scaling Anchors and fit the model
            try:
                desc_df = pd.read_csv(data_path / "descriptors.csv", usecols=self.REQUIRED_DESCRIPTORS)
                label_df = pd.read_csv(data_path / "extract_data.csv")

                # 1. Select the correct column based on task
                target_col = "LogP" if task == 'logP' else "LogD"
                y_raw = label_df[target_col]

                # 2. IDENTIFY VALID ROWS (where y is not NaN)
                valid_idx = y_raw.notna()
                
                # 3. Filter both X and y so they stay aligned
                desc_df = desc_df[valid_idx]
                y = y_raw[valid_idx]

                if len(y) == 0:
                    raise ValueError(f"No valid training labels found for {task} after dropping NaNs.")

                # Calculate Scaling Anchors using ONLY the valid rows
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
        """Computes all descriptors defined in REQUIRED_DESCRIPTORS automatically."""
        mol = Chem.MolFromSmiles(smiles)
        if not mol: 
            return None
        
        # 1. Initialize the calculator with your list of 200+ descriptor names
        calc = MoleculeDescriptors.MolecularDescriptorCalculator(self.REQUIRED_DESCRIPTORS)
        
        # 2. Compute the values
        try:
            ds = calc.CalcDescriptors(mol)
        except Exception as e:
            print(f"Descriptor calculation failed: {e}")
            return None
        
        # 3. Return as a DataFrame with correct column names
        return pd.DataFrame([ds], columns=self.REQUIRED_DESCRIPTORS)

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
                    task_type = "logP" if "logP" in prop else "logD"
                    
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

if __name__ == '__main__':
    handler = PChemCeverHandler()
    print(handler.process_multiple_properties("CCCCCOCOCCCNCO", ["logPMLP", "logPRF", "logDXGB"]))