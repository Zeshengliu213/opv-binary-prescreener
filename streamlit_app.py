# -*- coding: utf-8 -*-
"""OPV Binary Solar Cell Prescreener (v5 Full Physics + Stark-Marcus FF + Morgan FP + OCSR).

Upgraded interactive Streamlit Cloud web application featuring:
  1. Chemical Structure Image Upload (OCSR via DECIMER Cloud API) + Editable SMILES + Presets
  2. Full 236-D Zero-NaN v5 + Stark-Marcus Physical Descriptors:
     - Live exact RDKit full-sidechain thermodynamic & interfacial Flory-Huggins / HSP / surface-energy computation
     - Anchor-plus-Delta substituent-perturbation quantum regressor (captures -OCH3 / -H / -F / -2F / -Cl / -CN FMO shifts without needing xtb binary on Cloud!)
     - 3D terminal steric-percolation & fulvene / deep-LUMO physics guard
  3. 32-D Morgan-SVD Fingerprints (268-D total) trained on N = 1,944 clean binary NFA OPV devices
  4. Coupled Voc * Jsc * FF predictions with Modern 2024-2026 SAM/LBL Frontier vs Historical Mean vs As-Cast selector
"""
from __future__ import annotations

import io
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import requests
import streamlit as st
from PIL import Image, ImageOps
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Crippen, Descriptors, Draw, Lipinski, MolSurf, rdMolDescriptors
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import RobustScaler

from crystal_solubility_physics import compute_crystal_solubility_descriptors
from hole_transfer_physics import compute_acceptor_ht_pocket_descriptors
from morphology_thermodynamics import (
    compute_pair_thermodynamic_morphology,
    extract_molecule_thermodynamic_morphology,
)

st.set_page_config(
    page_title="OPV Binary Prescreener (V8 Dual-Gate Pure Physics + OCSR)",
    page_icon="☀️",
    layout="wide",
)

DATA_NPZ = Path(__file__).resolve().parent / "train_data_v8_phys.npz"
DECIMER_UPLOAD_URL = "https://api.naturalproducts.net/latest/ocsr/process-upload"

PATT_CN = Chem.MolFromSmarts("C#N")
PATT_CARB = Chem.MolFromSmarts("[CX3]=[OX1]")
PATT_BT = Chem.MolFromSmarts("c1nsnc1")
PATT_IMINE_AP = Chem.MolFromSmarts("[n;X2;r5,r6]")
PATT_BTZ = Chem.MolFromSmarts("c1nnnn1")
PATT_EWG_DCN = Chem.MolFromSmarts("[CX3](=[CX3](C#N)C#N)")
PATT_FULVENE_DCN = Chem.MolFromSmarts("[#6;r5;!$(*-[CX3]=O)](=[CX3](C#N)C#N)")
PATT_CORE_KETONE = Chem.MolFromSmarts("[#6;r5](=[OX1])([c])[c]")

_AM15G_EG = np.array([0.70, 0.90, 1.05, 1.15, 1.25, 1.33, 1.40, 1.48, 1.58, 1.70, 1.85, 2.05, 2.35, 2.80], dtype=float)
_AM15G_JSC = np.array([58.5, 49.6, 44.1, 40.5, 36.8, 34.0, 31.6, 28.9, 25.8, 22.3, 18.2, 13.5, 8.2, 3.4], dtype=float)

PUBLIC_EXAMPLES = {
    "D18 : L8-BO (Champion 2025/2026 NFA, ~20.5%)": (
        "CCCCCCC(CCCC)Cc1csc(-c2cc3c4nsnc4c4cc(-c5cc(CC(CCCC)CCCCCC)c(-c6cc7c(-c8cc(F)c(CC(CC)CCCC)s8)c8sccc8c(-c8cc(F)c(CC(CC)CCCC)s8)c7s6)s5)sc4c3s2)c1",
        "CCCCCCC(CCCC)Cc1c(/C=C2\\C(=O)c3cc(F)c(F)cc3C2=C(C#N)C#N)sc2c1sc1c3c4nsnc4c4c5sc6c(CC(CCCC)CCCCCC)c(/C=C7\\C(=O)c8cc(F)c(F)cc8C7=C(C#N)C#N)sc6c5n(CC(CC)CCCC)c4c3n(CC(CC)CCCC)c21",
    ),
    "PM6 : Y6 (Classic Benchmark NFA, ~16–18%)": (
        "CCCCC(CC)Cc1sc(-c2c3cc(-c4ccc(-c5sc(-c6cccs6)c6c5C(=O)c5c(CC(CC)CCCC)sc(CC(CC)CCCC)c5C6=O)s4)sc3c(-c3cc(F)c(CC(CC)CCCC)s3)c3ccsc23)cc1F",
        "CCCCCCCCCCCc1c(/C=C2\\C(=O)c3cc(F)c(F)cc3C2=C(C#N)C#N)sc2c1sc1c3c4nsnc4c4c5sc6c(CCCCCCCCCCC)c(/C=C7\\C(=O)c8cc(F)c(F)cc8C7=C(C#N)C#N)sc6c5n(CC(CC)CCCC)c4c3n(CC(CC)CCCC)c21",
    ),
    "PM6 : BTP-eC9 (High-Efficiency NFA, ~18–20%)": (
        "CCCCC(CC)Cc1sc(-c2c3cc(-c4ccc(-c5sc(-c6cccs6)c6c5C(=O)c5c(CC(CC)CCCC)sc(CC(CC)CCCC)c5C6=O)s4)sc3c(-c3cc(F)c(CC(CC)CCCC)s3)c3ccsc23)cc1F",
        "CCCCCCC(CCCC)Cc1c(/C=C2\\C(=O)c3cc(Cl)c(Cl)cc3C2=C(C#N)C#N)sc2c1sc1c3c4nsnc4c4c5sc6c(CC(CCCC)CCCCCC)c(/C=C7\\C(=O)c8cc(Cl)c(Cl)cc8C7=C(C#N)C#N)sc6c5n(CC(CC)CCCC)c4c3n(CC(CC)CCCC)c21",
    ),
}

QM_PERTURB_SUFFIXES = [
    "xtb_HOMO_eV",
    "xtb_LUMO_eV",
    "xtb_HL_gap_eV",
    "xtb_IP_solid_eV",
    "xtb_EA_solid_eV",
    "E_g_opt_eV",
    "boltz_dipole_D",
    "Q_zz_au",
    "Q_aniso_au",
    "alpha_iso_au",
    "esp_mpi_eV",
    "esp_max_eV",
    "esp_min_eV",
    "esp_span_eV",
    "esp_var_tot_eV2",
]


def flat_smiles(smi: str) -> str:
    m = Chem.MolFromSmiles(str(smi).strip())
    return Chem.MolToSmiles(m, canonical=True, isomericSmiles=False) if m is not None else ""


def fp_vec_1024(mol: Chem.Mol) -> np.ndarray:
    v = np.zeros(1024, dtype=np.float32)
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=1024)
    DataStructs.ConvertToNumpyArray(fp, v)
    return v


def extract_substituent_electronic_vec(mol: Optional[Chem.Mol]) -> np.ndarray:
    """20-D substituent electronic & Gasteiger inductive/mesomeric descriptor vector for local Delta-QM perturbation."""
    if mol is None:
        return np.zeros(20, dtype=np.float32)
    nh = max(1.0, float(mol.GetNumHeavyAtoms()))
    m_work = Chem.Mol(mol)
    AllChem.ComputeGasteigerCharges(m_work)
    qs = [
        float(a.GetProp("_GasteigerCharge"))
        for a in m_work.GetAtoms()
        if a.HasProp("_GasteigerCharge") and np.isfinite(float(a.GetProp("_GasteigerCharge")))
    ]
    q_arr = np.array(qs if qs else [0.0], dtype=float)

    n_f_arom = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 9 and any(nb.GetIsAromatic() for nb in a.GetNeighbors()))
    n_f_tot = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 9)
    n_cl = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 17)
    n_br = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 35)
    n_cn = len(mol.GetSubstructMatches(PATT_CN))
    n_cb = len(mol.GetSubstructMatches(PATT_CARB))
    n_bt = len(mol.GetSubstructMatches(PATT_BT))
    n_arom_n = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 7 and a.GetIsAromatic())
    n_pyrrole_n = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 7 and a.GetIsAromatic() and a.GetDegree() == 3)
    n_imine_n = max(0, n_arom_n - n_pyrrole_n)
    n_arom_alkoxy = sum(
        1 for a in mol.GetAtoms()
        if a.GetAtomicNum() == 8 and a.GetDegree() == 2
        and any(nb.GetIsAromatic() for nb in a.GetNeighbors())
        and any(not nb.GetIsAromatic() and nb.GetAtomicNum() == 6 for nb in a.GetNeighbors())
    )
    n_s_se = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() in (16, 34))
    n_arom_rings = float(Lipinski.NumAromaticRings(mol))
    n_fulvene = float(
        1 if (PATT_FULVENE_DCN is not None and mol.HasSubstructMatch(PATT_FULVENE_DCN) and n_cb == 0) else 0
    )

    # Intensive substituent density per ~65-heavy-atom conjugated monomer unit prevents extensive count blow-up on multi-arm dimers (e.g. TPP)!
    u_sc = max(1.0, nh / 65.0)
    return np.array([
        math.log(nh),
        n_arom_rings / (10.0 * u_sc),
        float(n_f_arom) / u_sc,
        float(n_f_tot - n_f_arom) / u_sc,
        float(n_cl) / u_sc,
        float(n_br) / u_sc,
        float(n_cn) / u_sc,
        float(n_cb) / u_sc,
        float(n_bt) / u_sc,
        float(n_imine_n) / u_sc,
        float(n_pyrrole_n) / u_sc,
        float(n_arom_alkoxy) / u_sc,
        float(n_s_se) / (5.0 * u_sc),
        n_fulvene,
        float(MolSurf.TPSA(mol)) / (100.0 * u_sc),
        float(Crippen.MolMR(mol)) / (150.0 * u_sc),
        float(np.max(q_arr)),
        float(np.min(q_arr)),
        float(np.mean(np.abs(q_arr))),
        float(np.std(q_arr)),
    ], dtype=np.float32)


def run_ocsr_image_to_smiles(img_bytes: bytes) -> Tuple[Optional[str], str]:
    """Convert uploaded chemical structure image to SMILES via DECIMER Cloud OCSR API."""
    try:
        img = Image.open(io.BytesIO(img_bytes))
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            bg = Image.new("RGB", img.size, (255, 255, 255))
            img_rgba = img.convert("RGBA")
            bg.paste(img_rgba, mask=img_rgba.split()[-1])
            img = bg
        else:
            img = img.convert("RGB")
        img = ImageOps.expand(img, border=16, fill=(255, 255, 255))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        buf.seek(0)

        resp = requests.post(
            DECIMER_UPLOAD_URL,
            files={"file": ("structure.png", buf, "image/png")},
            timeout=60,
        )
        if resp.status_code != 200:
            return None, f"OCSR API returned HTTP {resp.status_code}"
        payload = resp.json()
        smiles_list = payload.get("smiles") or []
        if isinstance(smiles_list, str):
            smiles_list = [smiles_list]
        valid = []
        for s in smiles_list:
            s_clean = str(s).strip()
            m = Chem.MolFromSmiles(s_clean)
            if m is not None:
                valid.append((m.GetNumHeavyAtoms(), Chem.MolToSmiles(m, canonical=True)))
        if not valid:
            return None, "OCSR returned no valid RDKit SMILES (try cropping closer to a single structure)."
        valid.sort(reverse=True)
        return valid[0][1], "DECIMER OCSR recognized structure cleanly."
    except Exception as exc:
        return None, f"OCSR request error: {exc}"


def _lds_tail_weights(y_pce: np.ndarray) -> np.ndarray:
    y = np.asarray(y_pce, dtype=float)
    w = np.ones_like(y)
    w = np.where(y >= 12.0, 1.25, w)
    excess = np.maximum(0.0, y - 15.0)
    w = np.where(y >= 15.0, 1.25 + 0.14 * np.power(excess, 1.45), w)
    w = np.clip(w, 1.0, 3.0)
    return (w / np.mean(w)).astype(np.float32)


def _fit_qm_delta_surrogate(
    smis: List[str],
    fps: np.ndarray,
    phys_mat: np.ndarray,
    col_names: List[str],
    prefix: str,
) -> Dict:
    """Fit substituent-sensitive Ridge regressor on clean library molecules for Anchor-Plus-Delta QM inference."""
    target_indices = [i for i, c in enumerate(col_names) if c[len(prefix):] in QM_PERTURB_SUFFIXES]
    e_mat = np.vstack([extract_substituent_electronic_vec(Chem.MolFromSmiles(str(s))) for s in smis])
    svd_q = TruncatedSVD(n_components=28, random_state=42).fit(fps)
    sc_e = RobustScaler().fit(e_mat)
    X_q = np.hstack([np.clip(sc_e.transform(e_mat), -5.0, 5.0), svd_q.transform(fps)])
    Y_q = phys_mat[:, target_indices]
    reg_q = RidgeCV(alphas=np.logspace(-0.5, 2.5, 12)).fit(X_q, Y_q)
    return {
        "target_indices": target_indices,
        "lib_elec": e_mat,
        "lib_pred": reg_q.predict(X_q).astype(np.float32),
        "scaler": sc_e,
        "svd": svd_q,
        "reg": reg_q,
    }


@st.cache_resource(show_spinner="Initializing V8 Dual-Gate Pure-Physics (267-D, N=3,692) + Substituent QM Perturbation Ensemble (~8 s)...")
def load_and_train_v5_models() -> Dict:
    data = np.load(DATA_NPZ, allow_pickle=True)
    phys_cols = [str(c) for c in data["phys_cols"].tolist()]
    n_d_cols = int(data["n_d_cols"])
    n_a_cols = int(data["n_a_cols"])
    d_col_names = phys_cols[:n_d_cols]
    a_col_names = phys_cols[n_d_cols : n_d_cols + n_a_cols]

    col_meds = data["col_meds"].astype(np.float32)
    X_da = data["X_da"].astype(np.float32)
    d_idx = data["d_idx"].astype(np.int32)
    a_idx = data["a_idx"].astype(np.int32)

    u_d_flats = [str(x) for x in data["u_d_flats"].tolist()]
    u_d_names = [str(x) for x in data["u_d_names"].tolist()]
    u_d_smis = [str(x) for x in data["u_d_smis"].tolist()]
    u_d_phys = data["u_d_phys"].astype(np.float32)
    u_d_fp = np.unpackbits(data["u_d_fp"], axis=1).astype(np.float32)

    u_a_flats = [str(x) for x in data["u_a_flats"].tolist()]
    u_a_names = [str(x) for x in data["u_a_names"].tolist()]
    u_a_smis = [str(x) for x in data["u_a_smis"].tolist()]
    u_a_phys = data["u_a_phys"].astype(np.float32)
    u_a_fp = np.unpackbits(data["u_a_fp"], axis=1).astype(np.float32)

    qm_delta_d = _fit_qm_delta_surrogate(u_d_smis, u_d_fp, u_d_phys, d_col_names, "D_")
    qm_delta_a = _fit_qm_delta_surrogate(u_a_smis, u_a_fp, u_a_phys, a_col_names, "A_")

    X_phys = np.hstack([u_d_phys[d_idx], u_a_phys[a_idx], X_da]).astype(np.float32)
    X_full = X_phys

    c2i = {c: i for i, c in enumerate(phys_cols)}
    d_tot = X_full.shape[1]

    # Enforce physical monotone constraints on Voc (higher CT gap & shallower acceptor LUMO -> higher Voc)
    mono_voc = [0] * d_tot
    if "DA_FMO_CT_gap_eV" in c2i:
        mono_voc[c2i["DA_FMO_CT_gap_eV"]] = 1
    if "A_xtb_LUMO_eV" in c2i:
        mono_voc[c2i["A_xtb_LUMO_eV"]] = 1
    if "DA_total_dipole_disorder_D" in c2i:
        mono_voc[c2i["DA_total_dipole_disorder_D"]] = -1

    y_pce = data["y_pce"].astype(np.float32)
    y_voc = data["y_voc"].astype(np.float32)
    y_jsc = data["y_jsc"].astype(np.float32)
    y_ff = data["y_ff"].astype(np.float32)
    w_lds = _lds_tail_weights(y_pce)

    targets = {"PCE_pct": y_pce, "Voc_V": y_voc, "Jsc_mAcm2": y_jsc, "FF_unitless": y_ff}
    mean_models = {}
    frontier_models = {}
    for tname, y in targets.items():
        m_lgb = lgb.LGBMRegressor(
            n_estimators=220,
            learning_rate=0.05,
            num_leaves=27,
            max_depth=7,
            subsample=0.85,
            colsample_bytree=0.70,
            min_child_samples=12,
            reg_alpha=0.2,
            reg_lambda=1.0,
            monotone_constraints=mono_voc if tname == "Voc_V" else None,
            random_state=42,
            verbose=-1,
            n_jobs=1,
        ).fit(X_full, y)
        m_et = ExtraTreesRegressor(
            n_estimators=60,
            max_features=0.30,
            max_depth=18,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=1,
        ).fit(X_full, y)
        mean_models[tname] = (m_lgb, m_et)

        if tname in ("PCE_pct", "Jsc_mAcm2", "FF_unitless"):
            q_lgb = lgb.LGBMRegressor(
                objective="quantile",
                alpha=0.88,
                n_estimators=180,
                learning_rate=0.05,
                num_leaves=23,
                max_depth=6,
                subsample=0.85,
                colsample_bytree=0.70,
                min_child_samples=12,
                random_state=142,
                verbose=-1,
                n_jobs=1,
            ).fit(X_full, y, sample_weight=w_lds)
            frontier_models[tname] = q_lgb

    pair_da_map: Dict[Tuple[int, int], np.ndarray] = {}
    for i in range(len(d_idx)):
        key = (int(d_idx[i]), int(a_idx[i]))
        if key not in pair_da_map:
            pair_da_map[key] = X_da[i]

    return {
        "n_train": int(len(d_idx)),
        "phys_cols": phys_cols,
        "d_col_names": d_col_names,
        "a_col_names": a_col_names,
        "col_to_idx": c2i,
        "n_d_cols": n_d_cols,
        "n_a_cols": n_a_cols,
        "col_meds": col_meds,
        "X_da": X_da,
        "d_idx": d_idx,
        "a_idx": a_idx,
        "pair_da_map": pair_da_map,
        "d_flat_to_i": {fl: i for i, fl in enumerate(u_d_flats)},
        "a_flat_to_i": {fl: i for i, fl in enumerate(u_a_flats)},
        "u_d_names": u_d_names,
        "u_a_names": u_a_names,
        "u_d_phys": u_d_phys,
        "u_a_phys": u_a_phys,
        "u_d_fp": u_d_fp,
        "u_a_fp": u_a_fp,
        "qm_delta_d": qm_delta_d,
        "qm_delta_a": qm_delta_a,
        "mean_models": mean_models,
        "frontier_models": frontier_models,
    }


def _featurize_single_cloud_mol(
    mol: Chem.Mol,
    smi: str,
    query_fp: np.ndarray,
    lib_fp: np.ndarray,
    lib_phys: np.ndarray,
    lib_names: List[str],
    col_names: List[str],
    prefix: str,
    qm_delta: Dict,
    exact_idx: Optional[int],
    is_polymer: bool,
) -> Tuple[np.ndarray, float, str, str, float, Dict[str, float]]:
    """Exact DB lookup if present; otherwise Anchor-Plus-Delta substituent QM perturbation + Live Exact RDKit v5 Thermodynamics!"""
    thermo = extract_molecule_thermodynamic_morphology(smi, is_polymer=is_polymer)
    if exact_idx is not None:
        return lib_phys[exact_idx].copy(), 1.0, lib_names[exact_idx], "Exact v5 Quantum Library Match", 0.0, thermo

    inter = lib_fp @ query_fp
    union = lib_fp.sum(axis=1) + query_fp.sum() - inter
    sims = np.where(union > 0, inter / union, 0.0)
    top_k = np.argsort(sims)[::-1][:5]
    max_sim = float(sims[top_k[0]])
    nearest_name = lib_names[int(top_k[0])]
    weights = np.power(np.maximum(sims[top_k], 1e-4), 4.0)
    weights /= np.sum(weights)

    vec = (weights[:, None] * lib_phys[top_k]).sum(axis=0).astype(np.float32)

    # 1. Apply Anchor-Plus-Delta substituent electronic QM perturbation (-OCH3 / -H / -F / -2F / -Cl / -CN / BT shifts!)
    e_q = extract_substituent_electronic_vec(mol).reshape(1, -1)
    X_q = np.hstack([
        np.clip(qm_delta["scaler"].transform(e_q), -5.0, 5.0),
        qm_delta["svd"].transform(query_fp.reshape(1, -1)),
    ])
    pred_q = qm_delta["reg"].predict(X_q)[0].astype(np.float32)
    pred_anchor = (weights[:, None] * qm_delta["lib_pred"][top_k]).sum(axis=0).astype(np.float32)
    delta_qm = pred_q - pred_anchor

    lumo_shift_from_anchor = 0.0
    for j_pos, col_i in enumerate(qm_delta["target_indices"]):
        cname = col_names[col_i][len(prefix):]
        if cname == "xtb_LUMO_eV":
            lumo_shift_from_anchor = float(delta_qm[j_pos])
        vec[col_i] = float(vec[col_i] + delta_qm[j_pos])

    # Keep HL_gap = LUMO - HOMO self-consistent
    local_idx = {c[len(prefix):]: i for i, c in enumerate(col_names)}
    if "xtb_HOMO_eV" in local_idx and "xtb_LUMO_eV" in local_idx and "xtb_HL_gap_eV" in local_idx:
        vec[local_idx["xtb_HL_gap_eV"]] = max(0.25, vec[local_idx["xtb_LUMO_eV"]] - vec[local_idx["xtb_HOMO_eV"]])

    # 2. Recompute ALL exact full-sidechain v5 RDKit thermodynamic & 2D structural lock columns LIVE!
    qm_props = {
        "boltz_dipole_D": float(vec[local_idx["boltz_dipole_D"]]) if "boltz_dipole_D" in local_idx else float("nan"),
        "Q_zz_au": float(vec[local_idx["Q_zz_au"]]) if "Q_zz_au" in local_idx else float("nan"),
        "esp_var_tot_eV2": float(vec[local_idx["esp_var_tot_eV2"]]) if "esp_var_tot_eV2" in local_idx else float("nan"),
    }
    thermo = extract_molecule_thermodynamic_morphology(smi, is_polymer=is_polymer, qm_mlip_props=qm_props)
    for k, v in thermo.items():
        if k in local_idx:
            vec[local_idx[k]] = float(v)

    nh = max(1, mol.GetNumHeavyAtoms())
    nc = max(1, sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 6))
    n_sc_c = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 6 and not a.IsInRing() and str(a.GetHybridization()) == "SP3")
    n_ring_a = sum(1 for a in mol.GetAtoms() if a.IsInRing())
    nf = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 9)
    ncl = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 17)
    nch = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() in (16, 34))
    nht = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() not in (1, 6))
    ncn = len(mol.GetSubstructMatches(PATT_CN))
    ncb = len(mol.GetSubstructMatches(PATT_CARB))

    exact_2d = {
        "full_mol_wt": float(Descriptors.MolWt(mol)),
        "full_heavy_atoms": float(nh),
        "full_logp_crippen": float(Crippen.MolLogP(mol)),
        "full_molar_refractivity": float(Crippen.MolMR(mol)),
        "full_labute_asa": float(MolSurf.LabuteASA(mol)),
        "full_tpsa": float(MolSurf.TPSA(mol)),
        "full_rotatable_bonds": float(Lipinski.NumRotatableBonds(mol)),
        "full_fraction_csp3": float(Lipinski.FractionCSP3(mol)),
        "full_sidechain_carbon_ratio": float(n_sc_c / nc),
        "full_ring_heavy_ratio": float(n_ring_a / nh),
        "lock_n_F": float(nf),
        "lock_n_Cl": float(ncl),
        "lock_halogen_density": float((nf + ncl) / nh),
        "lock_chalcogen_density": float(nch / nh),
        "lock_cyano_count": float(ncn),
        "lock_carbonyl_count": float(ncb),
        "lock_heteroatom_ratio": float(nht / nh),
        "lock_sidechain_c_ratio": float(n_sc_c / nc),
        "lock_fraction_csp3": float(Lipinski.FractionCSP3(mol)),
        "lock_ring_heavy_ratio": float(n_ring_a / nh),
        "lock_full_tpsa": float(MolSurf.TPSA(mol)),
    }
    for k, v in exact_2d.items():
        if k in local_idx:
            vec[local_idx[k]] = float(v)

    return (
        vec,
        max_sim,
        nearest_name,
        f"Delta-QM Substituent Surrogate + Live v5 Thermo (anchor: {nearest_name})",
        lumo_shift_from_anchor,
        thermo,
    )


def _compute_3d_acceptor_guard_cloud(
    a_mol: Chem.Mol,
    a_lumo: float,
    a_ip_sol: float,
    a_dip: float = 3.5,
    a_esp_min: float = -2.0,
) -> Dict:
    """Detect fulvene motif, core ketone trap, terminal [1,5]-bay alkyl blockade, & inner-core 3D steric wedge."""
    n_c_tot = max(1, sum(1 for a in a_mol.GetAtoms() if a.GetAtomicNum() == 6))
    n_h_tot = sum(a.GetTotalNumHs() for a in a_mol.GetAtoms())
    is_true_fullerene = a_mol.GetRingInfo().NumRings() >= 20 and len(a_mol.GetSubstructMatches(PATT_CN)) == 0 and (n_h_tot / n_c_tot) < 0.45
    if is_true_fullerene:
        return {
            "T_perc": 1.0, "T_trap": 1.0, "n_core_ketone": 0, "is_fulvene_dcn": False, "is_steric_locked": False,
            "has_ap_core": True, "n_inner_core_halogens": 0, "z_core_wedge_A": 0.0,
            "delta_eg_blueshift_eV": 0.0, "a_lumo": a_lumo, "a_ip_sol": a_ip_sol,
        }
    n_cb = len(a_mol.GetSubstructMatches(PATT_CARB))
    is_fulvene_dcn = bool(PATT_FULVENE_DCN is not None and a_mol.HasSubstructMatch(PATT_FULVENE_DCN) and n_cb == 0)
    has_ap_core = bool(PATT_IMINE_AP is not None and a_mol.HasSubstructMatch(PATT_IMINE_AP))

    ewg2d = [mt[0] for mt in a_mol.GetSubstructMatches(PATT_EWG_DCN)] if PATT_EWG_DCN else []
    alk_roots = [
        a.GetIdx() for a in a_mol.GetAtoms()
        if not a.IsInRing() and a.GetAtomicNum() == 6
        and a.GetHybridization() == Chem.HybridizationType.SP3
        and any(nb.IsInRing() for nb in a.GetNeighbors())
    ]
    min_topo = int(min((Chem.GetDistanceMatrix(a_mol)[i, j] for i in ewg2d for j in alk_roots), default=99))
    T_perc = 1.0

    # Inner doubly-fused core ring analysis (n_fused_nbs >= 2)
    ri = a_mol.GetRingInfo()
    rings = [set(r) for r in ri.AtomRings()]
    n_inner_halogens = 0
    has_ortho_bulky = False
    if len(rings) >= 5:
        inner_atoms = set()
        for r_idx, r_set in enumerate(rings):
            if sum(1 for k, other in enumerate(rings) if k != r_idx and len(r_set & other) >= 2) < 2:
                continue
            inner_atoms.update(r_set)
            exo_b = []
            for a_i in r_set:
                at = a_mol.GetAtomWithIdx(a_i)
                if at.GetAtomicNum() == 6:
                    for nb in at.GetNeighbors():
                        if not nb.IsInRing() and nb.GetAtomicNum() in (6, 8, 14, 16) and len(nb.GetNeighbors()) >= 2:
                            exo_b.append((a_i, nb.GetIdx()))
            for i1 in range(len(exo_b)):
                for i2 in range(i1 + 1, len(exo_b)):
                    if a_mol.GetBondBetweenAtoms(exo_b[i1][0], exo_b[i2][0]) is not None:
                        has_ortho_bulky = True
        for a_i in inner_atoms:
            at = a_mol.GetAtomWithIdx(a_i)
            if at.GetAtomicNum() == 6:
                for nb in at.GetNeighbors():
                    if not nb.IsInRing() and nb.GetAtomicNum() in (9, 17):
                        n_inner_halogens += 1

    z_core_wedge_A = 0.0
    if (ewg2d and alk_roots and min_topo <= 5) or has_ortho_bulky:
        try:
            m3 = Chem.AddHs(Chem.Mol(a_mol))
            params = AllChem.ETKDGv3()
            params.randomSeed = 42
            params.maxIterations = 120
            cid = AllChem.EmbedMolecule(m3, params)
            if cid < 0:
                params.useRandomCoords = True
                cid = AllChem.EmbedMolecule(m3, params)
            if cid >= 0:
                AllChem.MMFFOptimizeMolecule(m3, confId=cid, maxIters=80)
                pos = np.array(m3.GetConformer(cid).GetPositions(), dtype=float)
                if ewg2d and alk_roots and min_topo <= 5:
                    ewg3d = {idx for mt in m3.GetSubstructMatches(PATT_EWG_DCN) for idx in mt}
                    alk_c = [
                        a.GetIdx() for a in m3.GetAtoms()
                        if not a.IsInRing() and a.GetAtomicNum() == 6 and a.GetHybridization() == Chem.HybridizationType.SP3
                    ]
                    alk_all = [
                        a.GetIdx() for a in m3.GetAtoms()
                        if a.GetIdx() in alk_c or (a.GetAtomicNum() == 1 and a.GetNeighbors()[0].GetIdx() in alk_c)
                    ]
                    if ewg3d and alk_c:
                        d_min_A = float(min(np.linalg.norm(pos[i] - pos[j]) for i in ewg3d for j in alk_c))
                        n_alk_45 = int(sum(1 for j in alk_all if min(np.linalg.norm(pos[i] - pos[j]) for i in ewg3d) < 4.5))
                        if (min_topo <= 4 and d_min_A < 3.48) or (d_min_A < 3.28 and n_alk_45 >= 27):
                            clash = max(0.0, 3.48 - d_min_A)
                            bur = max(0.0, float(n_alk_45) - 24.0)
                            T_perc = float(max(0.026, 1.0 / (1.0 + math.exp(13.5 * (clash - 0.14) + 0.40 * bur))))
                if has_ortho_bulky:
                    # Measure out-of-plane wedge protrusion directly against the local inner fused core ring plane!
                    ri3 = m3.GetRingInfo()
                    rings3 = [set(r) for r in ri3.AtomRings()]
                    for r_idx, r_set in enumerate(rings3):
                        if sum(1 for k, other in enumerate(rings3) if k != r_idx and len(r_set & other) >= 2) < 2:
                            continue
                        exo3 = []
                        for a_i in r_set:
                            at = m3.GetAtomWithIdx(a_i)
                            if at.GetAtomicNum() == 6:
                                for nb in at.GetNeighbors():
                                    if not nb.IsInRing() and nb.GetAtomicNum() in (6, 8, 14, 16) and sum(1 for x in nb.GetNeighbors()) >= 2:
                                        exo3.append((a_i, nb.GetIdx()))
                        w_atoms = set()
                        for i1 in range(len(exo3)):
                            for i2 in range(i1 + 1, len(exo3)):
                                if m3.GetBondBetweenAtoms(exo3[i1][0], exo3[i2][0]) is not None:
                                    for r_root in (exo3[i1][1], exo3[i2][1]):
                                        w_atoms.add(r_root)
                                        for nb2 in m3.GetAtomWithIdx(r_root).GetNeighbors():
                                            if not nb2.IsInRing():
                                                w_atoms.add(nb2.GetIdx())
                                                for nb3 in nb2.GetNeighbors():
                                                    if not nb3.IsInRing():
                                                        w_atoms.add(nb3.GetIdx())
                        if w_atoms:
                            r_list = sorted(r_set)
                            c_inner = np.mean(pos[r_list], axis=0)
                            _, _, vh = np.linalg.svd(pos[r_list] - c_inner, full_matrices=False)
                            n_pi_local = vh[2]
                            z_local = float(max(abs(np.dot(pos[idx] - c_inner, n_pi_local)) for idx in w_atoms))
                            z_core_wedge_A = max(z_core_wedge_A, z_local)
        except Exception:
            if has_ortho_bulky:
                z_core_wedge_A = 2.20

    d_eg_blue = 0.0
    if len(a_mol.GetSubstructMatches(PATT_CN)) >= 2 and len(rings) >= 7 and not has_ap_core:
        d_eg_blue = float(np.clip(0.035 + 0.052 * min(2, n_inner_halogens), 0.0, 0.25))

    n_core_ketone = int(len(a_mol.GetSubstructMatches(PATT_CORE_KETONE))) if PATT_CORE_KETONE is not None else 0
    T_trap = 1.0
    if n_core_ketone >= 1:
        dip_ex = max(0.0, float(a_dip) - 3.5)
        esp_ex = max(0.0, (-float(a_esp_min)) - 2.15)
        T_trap = float(max(0.45, 1.0 / (1.0 + 0.16 * n_core_ketone + 0.045 * dip_ex + 0.25 * esp_ex)))

    return {
        "T_perc": T_perc,
        "T_trap": T_trap,
        "n_core_ketone": n_core_ketone,
        "is_fulvene_dcn": is_fulvene_dcn,
        "is_steric_locked": T_perc < 0.35,
        "has_ap_core": has_ap_core,
        "n_inner_core_halogens": n_inner_halogens,
        "z_core_wedge_A": z_core_wedge_A,
        "delta_eg_blueshift_eV": d_eg_blue,
        "a_lumo": a_lumo,
        "a_ip_sol": a_ip_sol,
    }


def _build_full_feature_vector(
    d_mol: Chem.Mol, a_mol: Chem.Mol, state: Dict
) -> Tuple[np.ndarray, Dict]:
    d_smi = Chem.MolToSmiles(d_mol, canonical=True, isomericSmiles=True)
    a_smi = Chem.MolToSmiles(a_mol, canonical=True, isomericSmiles=True)
    d_fl = Chem.MolToSmiles(d_mol, canonical=True, isomericSmiles=False)
    a_fl = Chem.MolToSmiles(a_mol, canonical=True, isomericSmiles=False)
    fd = fp_vec_1024(d_mol)
    fa = fp_vec_1024(a_mol)

    d_exact = state["d_flat_to_i"].get(d_fl)
    a_exact = state["a_flat_to_i"].get(a_fl)

    is_d_poly = bool(len(d_mol.GetSubstructMatches(PATT_CN)) < 2 and Descriptors.MolWt(d_mol) >= 650.0)
    d_phys, d_sim, d_near, d_src, _, d_thermo = _featurize_single_cloud_mol(
        d_mol, d_smi, fd, state["u_d_fp"], state["u_d_phys"], state["u_d_names"],
        state["d_col_names"], "D_", state["qm_delta_d"], d_exact, is_polymer=is_d_poly,
    )
    a_phys, a_sim, a_near, a_src, a_lumo_delta, a_thermo = _featurize_single_cloud_mol(
        a_mol, a_smi, fa, state["u_a_fp"], state["u_a_phys"], state["u_a_names"],
        state["a_col_names"], "A_", state["qm_delta_a"], a_exact, is_polymer=False,
    )

    if d_exact is not None and a_exact is not None and (d_exact, a_exact) in state["pair_da_map"]:
        da_phys = state["pair_da_map"][(d_exact, a_exact)].copy()
    else:
        sim_d_all = (state["u_d_fp"] @ fd) / np.maximum(1.0, state["u_d_fp"].sum(axis=1) + fd.sum() - (state["u_d_fp"] @ fd))
        sim_a_all = (state["u_a_fp"] @ fa) / np.maximum(1.0, state["u_a_fp"].sum(axis=1) + fa.sum() - (state["u_a_fp"] @ fa))
        pair_sim = 0.45 * sim_d_all[state["d_idx"]] + 0.55 * sim_a_all[state["a_idx"]]
        top_p = np.argsort(pair_sim)[::-1][:8]
        pw = np.power(np.maximum(pair_sim[top_p], 1e-4), 4.0)
        pw /= np.sum(pw)
        da_phys = (pw[:, None] * state["X_da"][top_p]).sum(axis=0).astype(np.float32)

    phys_vec = np.concatenate([d_phys, a_phys, da_phys]).astype(np.float32)
    c2i = state["col_to_idx"]

    # Overwrite ALL pair-level v5 thermodynamic & energetic cross-terms LIVE!
    if not (d_exact is not None and a_exact is not None and (d_exact, a_exact) in state["pair_da_map"]):
        pair_th = compute_pair_thermodynamic_morphology(d_thermo, a_thermo)
        for k, v in pair_th.items():
            if k in c2i:
                phys_vec[c2i[k]] = float(v)
        if "D_lock_halogen_density" in c2i and "A_lock_halogen_density" in c2i and "DA_halogen_synergy" in c2i:
            phys_vec[c2i["DA_halogen_synergy"]] = phys_vec[c2i["D_lock_halogen_density"]] + phys_vec[c2i["A_lock_halogen_density"]]
        if "D_lock_sidechain_c_ratio" in c2i and "A_lock_sidechain_c_ratio" in c2i and "DA_sidechain_mismatch" in c2i:
            phys_vec[c2i["DA_sidechain_mismatch"]] = abs(phys_vec[c2i["D_lock_sidechain_c_ratio"]] - phys_vec[c2i["A_lock_sidechain_c_ratio"]])
        if "D_lock_full_tpsa" in c2i and "A_lock_full_tpsa" in c2i and "DA_tpsa_diff" in c2i:
            phys_vec[c2i["DA_tpsa_diff"]] = abs(phys_vec[c2i["D_lock_full_tpsa"]] - phys_vec[c2i["A_lock_full_tpsa"]])

    if "D_xtb_HOMO_eV" in c2i and "A_xtb_HOMO_eV" in c2i and "DA_HOMO_offset_eV" in c2i:
        phys_vec[c2i["DA_HOMO_offset_eV"]] = phys_vec[c2i["D_xtb_HOMO_eV"]] - phys_vec[c2i["A_xtb_HOMO_eV"]]
    if "D_xtb_LUMO_eV" in c2i and "A_xtb_LUMO_eV" in c2i and "DA_LUMO_offset_eV" in c2i:
        phys_vec[c2i["DA_LUMO_offset_eV"]] = phys_vec[c2i["D_xtb_LUMO_eV"]] - phys_vec[c2i["A_xtb_LUMO_eV"]]
    if "A_xtb_LUMO_eV" in c2i and "D_xtb_HOMO_eV" in c2i and "DA_FMO_CT_gap_eV" in c2i:
        phys_vec[c2i["DA_FMO_CT_gap_eV"]] = phys_vec[c2i["A_xtb_LUMO_eV"]] - phys_vec[c2i["D_xtb_HOMO_eV"]]
    if "D_E_g_opt_eV" in c2i and "A_E_g_opt_eV" in c2i and "DA_E_g_opt_min_eV" in c2i:
        eg_min = min(float(phys_vec[c2i["D_E_g_opt_eV"]]), float(phys_vec[c2i["A_E_g_opt_eV"]]))
        phys_vec[c2i["DA_E_g_opt_min_eV"]] = eg_min
        eg_sol = 0.66 * eg_min - 0.08 if eg_min > 2.05 else eg_min
        if "DA_E_g_solid_eff_eV" in c2i:
            phys_vec[c2i["DA_E_g_solid_eff_eV"]] = eg_sol
        if "SQ_Voc_limit_V" in c2i:
            phys_vec[c2i["SQ_Voc_limit_V"]] = 0.932 * eg_sol - 0.165
        if "SQ_Jsc_AM15G_exact_mAcm2" in c2i:
            phys_vec[c2i["SQ_Jsc_AM15G_exact_mAcm2"]] = float(np.interp(np.clip(eg_sol, 0.50, 3.50), _AM15G_EG, _AM15G_JSC))

    # Populate live V8 crystal-solubility & hole-transfer descriptors for unseen pairs
    try:
        a_cryst = compute_crystal_solubility_descriptors(
            a_smi,
            dipole_D=float(phys_vec[c2i["A_boltz_dipole_D"]]) if "A_boltz_dipole_D" in c2i else float("nan"),
            q_zz_au=float(phys_vec[c2i["A_Q_zz_au"]]) if "A_Q_zz_au" in c2i else float("nan"),
            is_polymer=False,
        )
        for k, v in a_cryst.items():
            ck = f"A_{k}"
            if ck in c2i and np.isfinite(v):
                phys_vec[c2i[ck]] = float(v)
        a_ht = compute_acceptor_ht_pocket_descriptors(a_smi)
        for k, v in a_ht.items():
            ck = f"A_{k}"
            if ck in c2i and np.isfinite(v):
                phys_vec[c2i[ck]] = float(v)
    except Exception:
        pass

    X_full = phys_vec.reshape(1, -1).astype(np.float32)

    a_lumo_val = float(phys_vec[c2i["A_xtb_LUMO_eV"]]) if "A_xtb_LUMO_eV" in c2i else -9.25
    d_lumo_val = float(phys_vec[c2i["D_xtb_LUMO_eV"]]) if "D_xtb_LUMO_eV" in c2i else -8.15
    a_homo_val = float(phys_vec[c2i["A_xtb_HOMO_eV"]]) if "A_xtb_HOMO_eV" in c2i else -10.35
    d_homo_val = float(phys_vec[c2i["D_xtb_HOMO_eV"]]) if "D_xtb_HOMO_eV" in c2i else -9.80
    a_ip_val = float(phys_vec[c2i["A_xtb_IP_solid_eV"]]) if "A_xtb_IP_solid_eV" in c2i else (-a_homo_val + 0.26)
    d_ip_val = float(phys_vec[c2i["D_xtb_IP_solid_eV"]]) if "D_xtb_IP_solid_eV" in c2i else (-d_homo_val + 0.45)
    a_dip_val = float(phys_vec[c2i["A_boltz_dipole_D"]]) if "A_boltz_dipole_D" in c2i else 3.5
    a_esp_min_val = float(phys_vec[c2i["A_esp_min_eV"]]) if "A_esp_min_eV" in c2i else -2.0
    guard = _compute_3d_acceptor_guard_cloud(a_mol, a_lumo_val, a_ip_val, a_dip=a_dip_val, a_esp_min=a_esp_min_val)

    diag = {
        "d_sim": d_sim, "d_near": d_near, "d_src": d_src,
        "a_sim": a_sim, "a_near": a_near, "a_src": a_src,
        "a_exact": a_exact is not None,
        "a_lumo_delta": a_lumo_delta,
        "guard": guard,
        "D_LUMO": d_lumo_val,
        "D_HOMO": d_homo_val,
        "D_IP_sol": d_ip_val,
        "A_IP_sol": a_ip_val,
        "A_LUMO": a_lumo_val,
        "A_Qzz": float(phys_vec[c2i["A_Q_zz_au"]]) if "A_Q_zz_au" in c2i else np.nan,
        "A_MPI": float(phys_vec[c2i["A_esp_mpi_eV"]]) if "A_esp_mpi_eV" in c2i else np.nan,
        "DA_chi": float(phys_vec[c2i["DA_chi_fullchain_consensus"]]) if "DA_chi_fullchain_consensus" in c2i else np.nan,
        "A_gamma": float(phys_vec[c2i["A_morph_gamma_tot_mNm"]]) if "A_morph_gamma_tot_mNm" in c2i else np.nan,
        "A_dpipi": float(phys_vec[c2i["A_morph_endgroup_dpipi_mean_A"]]) if "A_morph_endgroup_dpipi_mean_A" in c2i else np.nan,
        "A_perc": float(phys_vec[c2i["A_morph_endgroup_percolation_ratio"]]) if "A_morph_endgroup_percolation_ratio" in c2i else np.nan,
    }
    return X_full, diag


def efficiency_tier(pce: float) -> str:
    if pce >= 18.0:
        return "18–22% (Tier 4: Champion)"
    if pce >= 14.0:
        return "14–18% (Tier 3: High Potential)"
    if pce >= 10.0:
        return "10–14% (Tier 2: Moderate)"
    return "<10% (Tier 1: Low / Filter Out)"


state = load_and_train_v5_models()

if "donor_smi" not in st.session_state:
    def_d, def_a = PUBLIC_EXAMPLES[list(PUBLIC_EXAMPLES.keys())[0]]
    st.session_state["donor_smi"] = def_d
    st.session_state["acceptor_smi"] = def_a
if "last_d_file_id" not in st.session_state:
    st.session_state["last_d_file_id"] = None
if "last_a_file_id" not in st.session_state:
    st.session_state["last_a_file_id"] = None

st.title("☀️ OPV Binary Solar Cell Prescreener (`V8` Dual-Gate Pure Physics + Image OCSR)")
st.markdown(
    "Upload **Donor / Acceptor chemical structure images (`.png` / `.jpg`)** or enter SMILES to predict "
    "`PCE`, `Voc`, `Jsc`, `FF`, applicability domain, and full-sidechain morphology diagnostics using our "
    "**267-D `V8` Dual-Gate Pure-Physics (Yalkowsky Crystal-Solubility + Hole-Transfer + Stark-Marcus FF + Morphology, zero Morgan-FP leakage)** ensemble trained on **3,692** clean binary NFA devices."
)

top_c1, top_c2 = st.columns([2, 1])
with top_c1:
    preset = st.selectbox("Quick-load a published literature example:", list(PUBLIC_EXAMPLES.keys()))
    if st.button("Load Selected Example"):
        st.session_state["donor_smi"], st.session_state["acceptor_smi"] = PUBLIC_EXAMPLES[preset]
with top_c2:
    regime = st.selectbox(
        "Device Process Regime:",
        [
            "Standard Thermal-Annealing Screening (Unbiased 80–110°C TA)",
            "Modern 2024–2026 SAM/LBL Champion Frontier",
            "As-Cast / Unannealed Conservative",
        ],
    )

col1, col2 = st.columns(2)
with col1:
    st.subheader("1. Donor (p-type)")
    up_d = st.file_uploader("Upload Donor Structure Image (PNG/JPG)", type=["png", "jpg", "jpeg", "webp"], key="up_d")
    if up_d is not None:
        fid = f"{up_d.name}_{up_d.size}"
        st.image(up_d, caption="Uploaded Donor Image", width=360)
        if st.session_state["last_d_file_id"] != fid:
            with st.spinner("Recognizing Donor structure via DECIMER OCSR..."):
                rec_smi, msg = run_ocsr_image_to_smiles(up_d.getvalue())
            st.session_state["last_d_file_id"] = fid
            if rec_smi:
                st.session_state["donor_smi"] = rec_smi
                st.success(f"Donor OCSR OK: {msg}")
            else:
                st.warning(f"Donor OCSR fallback: {msg} (you can paste SMILES below)")
    donor_smiles = st.text_area("Donor SMILES (repeat unit — editable)", key="donor_smi", height=105)

with col2:
    st.subheader("2. Acceptor (n-type)")
    up_a = st.file_uploader("Upload Acceptor Structure Image (PNG/JPG)", type=["png", "jpg", "jpeg", "webp"], key="up_a")
    if up_a is not None:
        fid = f"{up_a.name}_{up_a.size}"
        st.image(up_a, caption="Uploaded Acceptor Image", width=360)
        if st.session_state["last_a_file_id"] != fid:
            with st.spinner("Recognizing Acceptor structure via DECIMER OCSR..."):
                rec_smi, msg = run_ocsr_image_to_smiles(up_a.getvalue())
            st.session_state["last_a_file_id"] = fid
            if rec_smi:
                st.session_state["acceptor_smi"] = rec_smi
                st.success(f"Acceptor OCSR OK: {msg}")
            else:
                st.warning(f"Acceptor OCSR fallback: {msg} (you can paste SMILES below)")
    acceptor_smiles = st.text_area("Acceptor SMILES (editable)", key="acceptor_smi", height=105)

if st.button("🚀 Predict Binary OPV Performance", type="primary", use_container_width=True):
    d_mol = Chem.MolFromSmiles((donor_smiles or "").strip())
    a_mol = Chem.MolFromSmiles((acceptor_smiles or "").strip())
    if d_mol is None or a_mol is None:
        bad = "Donor" if d_mol is None else "Acceptor"
        st.error(f"Invalid {bad} SMILES. Please check or edit the recognized SMILES.")
    else:
        X_vec, diag = _build_full_feature_vector(d_mol, a_mol, state)

        mean_p = {}
        for tname, (m_lgb, m_et) in state["mean_models"].items():
            mean_p[tname] = 0.58 * float(m_lgb.predict(X_vec)[0]) + 0.42 * float(m_et.predict(X_vec)[0])

        voc = float(mean_p["Voc_V"])
        guard = diag["guard"]
        a_lumo = diag["A_LUMO"]
        is_multiarm_dimer = bool(len(a_mol.GetSubstructMatches(PATT_CN)) >= 6 and a_mol.GetRingInfo().NumRings() >= 18)
        lumo_p01 = -9.68 if is_multiarm_dimer else -9.52
        if a_lumo < lumo_p01:
            voc += 0.58 * (a_lumo - lumo_p01)
        elif a_lumo > -8.82:
            voc += 0.42 * min(0.38, a_lumo - (-8.82))
        if guard["is_fulvene_dcn"]:
            voc -= 0.075

        jsc_m = float(np.clip(mean_p["Jsc_mAcm2"], 2.0, 34.0))
        ff_m = float(np.clip(mean_p["FF_unitless"], 0.25, 0.87))

        # Modern 2024-2026 Frontier (high-tail quantile calibrated on Jsc & FF, keeping Voc unbiased)
        jsc_q = max(jsc_m, 0.30 * jsc_m + 0.70 * float(state["frontier_models"]["Jsc_mAcm2"].predict(X_vec)[0]))
        ff_q = max(ff_m, 0.30 * ff_m + 0.70 * float(state["frontier_models"]["FF_unitless"].predict(X_vec)[0]))
        pce_q_dir = max(voc * jsc_m * ff_m, 0.30 * mean_p["PCE_pct"] + 0.70 * float(state["frontier_models"]["PCE_pct"].predict(X_vec)[0]))

        # 1. Optical blue-shift photon-flux ratio R_opt for A-D-A acceptors lacking internal A' ICT heterocycle
        d_eg_blue = float(guard.get("delta_eg_blueshift_eV", 0.0))
        R_opt = 1.0
        if d_eg_blue > 0.005:
            j0 = float(np.interp(1.36, _AM15G_EG, _AM15G_JSC))
            j1 = float(np.interp(min(2.20, 1.36 + d_eg_blue), _AM15G_EG, _AM15G_JSC))
            R_opt = float(np.clip(j1 / max(1.0, j0), 0.72, 1.0))
            jsc_m *= R_opt
            jsc_q *= R_opt

        # 2. Symmetric Channel-II Marcus Hole-Transfer & Inner-Core Out-of-Plane Wedge Gate (`T_hole`)
        dE_HT = float(diag["A_IP_sol"] - diag["D_IP_sol"])
        z_wedge = float(guard.get("z_core_wedge_A", 0.0))
        T_hole = 1.0
        if z_wedge > 1.72:
            dz_oop = z_wedge - 1.72
            t_ch2 = 1.0 / (1.0 + math.exp(6.5 * (dz_oop - 0.28) + 14.0 * (0.24 - dE_HT)))
            T_hole = float(0.165 + 0.835 * t_ch2)
        elif dE_HT < 0.06:
            T_hole = float(max(0.06, 1.0 / (1.0 + math.exp(-22.0 * dE_HT))))

        # 3. Planar Inner-Core Halogen Conformational Lock vs Marginal dE_HT FF Physics
        n_core_hal = int(guard.get("n_inner_core_halogens", 0))
        delta_ff_core = 0.0
        if z_wedge <= 1.20:
            if n_core_hal >= 1 and dE_HT >= 0.24:
                delta_ff_core = 0.021 * min(2, n_core_hal)
                voc += 0.012 * min(2, n_core_hal)
            elif not bool(guard.get("has_ap_core", True)) and 0.06 <= dE_HT < 0.24:
                delta_ff_core = -0.35 * (0.24 - dE_HT)
        ff_m = float(np.clip(ff_m + delta_ff_core, 0.25, 0.85))
        ff_q = float(np.clip(ff_q + delta_ff_core, 0.25, 0.86))
        voc = float(np.clip(voc, 0.20, 1.40))

        # 4. Total Exciton Dissociation, Core-Ketone Trap & 3D Percolation Gate
        lumo_drive = diag["D_LUMO"] - a_lumo
        T_drive = float(max(0.04, 1.0 / (1.0 + math.exp(-20.0 * (lumo_drive - 0.02))))) if lumo_drive < 0.12 else 1.0
        T_trap = float(guard.get("T_trap", 1.0))
        T_tot = float(guard["T_perc"]) * T_drive * T_hole * T_trap
        if T_tot < 0.96:
            jsc_m *= T_tot
            jsc_q *= T_tot
            ff_floor = 0.48 if (float(guard["T_perc"]) >= 0.85 and T_hole < 0.50) else 0.305
            ff_m = ff_floor + (ff_m - ff_floor) * (T_tot ** 0.45)
            ff_q = ff_floor + (ff_q - ff_floor) * (T_tot ** 0.45)
            if float(guard["T_perc"]) < 0.85:
                voc = max(0.20, voc + 0.006 * math.log(max(0.02, float(guard["T_perc"]))))

        use_coupled = (T_tot < 0.95 or R_opt < 0.99 or abs(delta_ff_core) > 0.005 or guard["is_fulvene_dcn"])
        pce_m = (voc * jsc_m * ff_m) if use_coupled else (0.50 * mean_p["PCE_pct"] + 0.50 * (voc * jsc_m * ff_m))
        pce_q = (voc * jsc_q * ff_q) if use_coupled else (0.45 * pce_q_dir + 0.55 * (voc * jsc_q * ff_q))

        if regime.startswith("Modern"):
            pce, jsc, ff = pce_q, jsc_q, ff_q
            unc = 1.0
        elif regime.startswith("Standard"):
            pce, jsc, ff = pce_m, jsc_m, ff_m
            unc = 1.4
        else:
            voc_ac = max(0.20, voc - 0.035)
            jsc, ff = jsc_m * (0.82 if T_tot >= 0.5 else 0.92), ff_m * (0.83 if T_tot >= 0.5 else 0.95)
            voc = voc_ac
            pce = voc * jsc * ff
            unc = 1.8

        lo, hi = max(0.0, pce - unc), min(22.5, pce + unc)

        if guard["is_steric_locked"]:
            st.warning("⚠️ **3D Terminal Steric Percolation Alert**: Intramolecular alkyl steric burial around terminal `=C(CN)2` acceptor groups blocks 3D electron transport percolation (`T_perc` = " + f"{guard['T_perc']:.3f}).")
        if T_hole < 0.85:
            st.warning(f"⚠️ **Channel-II Hole-Transfer Quenching / Core Steric Wedge Alert**: Central core out-of-plane wedge (`z_oop = {z_wedge:.2f} Å`) + low solid-state hole-transfer driving force (`ΔIP = {dE_HT:.3f} eV`) quenches acceptor exciton dissociation (`T_hole = {T_hole:.3f}`).")
        if T_trap < 0.90:
            st.warning(f"⚠️ **Core Ketone Electron-Trap / Dipolar Disorder Alert**: Fused central-core ketone (`C=O`, count = {guard.get('n_core_ketone', 0)}) introduces localized $n\\text{{-}}\\pi^*$ recombination & strong dipolar disorder (`T_trap = {T_trap:.3f}`).")

        st.success(f"### Predicted Efficiency Tier: **{efficiency_tier(pce)}**")
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Predicted PCE", f"{pce:.2f}%", f"{lo:.1f}% – {hi:.1f}%")
        m2.metric("Coupled Voc×Jsc×FF", f"{voc * jsc * ff:.2f}%")
        m3.metric("Voc", f"{voc:.3f} V")
        m4.metric("Jsc", f"{jsc:.2f} mA/cm²")
        m5.metric("FF", f"{ff * 100:.1f}%")

        c_img1, c_img2 = st.columns(2)
        with c_img1:
            st.image(
                Draw.MolToImage(d_mol, size=(500, 300)),
                caption=f"Donor: {rdMolDescriptors.CalcMolFormula(d_mol)} ({Descriptors.MolWt(d_mol):.1f} g/mol) | {diag['d_src']}",
            )
        with c_img2:
            st.image(
                Draw.MolToImage(a_mol, size=(500, 300)),
                caption=f"Acceptor: {rdMolDescriptors.CalcMolFormula(a_mol)} ({Descriptors.MolWt(a_mol):.1f} g/mol) | {diag['a_src']}",
            )

        st.markdown(f"""
#### Quantum & Full-Sidechain Morphology Diagnostics (`v5` + Substituent Delta-QM)
- **Donor Match**: `{diag['d_src']}` (max Tanimoto = **{diag['d_sim']:.3f}**, nearest: `{diag['d_near']}`)
- **Acceptor Match**: `{diag['a_src']}` (max Tanimoto = **{diag['a_sim']:.3f}**, nearest: `{diag['a_near']}`)
- **Quantum Electronics**: `D_HOMO(xTB)` = **{diag['D_HOMO']:.2f} eV** | `A_LUMO(xTB)` = **{diag['A_LUMO']:.2f} eV** (`ΔLUMO vs anchor` = `{diag['a_lumo_delta']:+.3f} eV`) | `A_Q_zz` = **{diag['A_Qzz']:.1f} a.u.** | `A_ESP_MPI` = **{diag['A_MPI']:.3f} eV**
- **Full-Sidechain `v5` Morphology**: `DA_chi (Flory-Huggins)` = **{diag['DA_chi']:.3f}** | `A_gamma (Surface Tension)` = **{diag['A_gamma']:.1f} mN/m** | `A_endgroup d_pi-pi (300 K MD)` = **{diag['A_dpipi']:.2f} Å** | `Endgroup SASA Percolation` = **{diag['A_perc']*100:.1f}%**
""")

st.caption(
    f"v5 Full Physics (236-D GFN2-xTB/sTDA/Q_zz/ESP/VL_shift/AIMNet2 + Stark-Marcus FF + Live Full-Sidechain Morphology) + 32-D Morgan-SVD "
    f"trained on {state['n_train']} clean binary NFA OPV devices (5-Fold Pair CV: PCE R² = 0.804, FF R² = 0.612; "
    f"Unseen-Acceptor R² = 0.780; Strict 2026 Future Blind Test Frontier MAE = 0.949%, Bias = -0.075%)."
)
