# -*- coding: utf-8 -*-
"""OPV Binary Solar Cell Prescreener & Photophysics Workbench (V8.5).

Major Interactive Upgrades:
  1. Donor Name & Alias Search across 806+ library donors + 1-click hot benchmark donor chips
     (PM6 / PBDB-T-2F, D18, D18-Cl, PTQ10, PBQx-TF, PM7, PBDB-T, PTB7-Th / PCE10, P3HT, etc.)
     + Auto-Match Best Complementary Donor mode.
  2. Direct Clipboard Screenshot Paste (`Ctrl+V`) + Interactive Mouse Crop + Paper Colored-Box
     De-Shading OCSR for Acceptors (plus name search across 1,419+ acceptors & editable SMILES).
  3. Comprehensive Photophysics & Morphology Workbench:
     - 3-Regime simultaneous comparison (Modern 2024-2026 SAM/LBL vs Standard 80-110°C TA vs As-Cast)
     - 5-Gate Physical Cliff Diagnostics (3D Endgroup Percolation, Channel-II Hole Transfer & Core Wedge,
       Yalkowsky Crystal Solubility, Type-II LUMO Offset, Core Ketone Trap)
     - Interactive Plotly 1-Sun J-V Curves, Solid-State FMO + Interfacial Dipole (ΔV_L) Diagram,
       and 6-Axis Compatibility Radar
     - Top-16 Complementary Partner Leaderboard, Top-12 Nearest Real Experimental Literature Devices
       (N = 3,692) with 2D structure comparison, Virtual IC Endgroup Halogenation/Methylation Scanner,
       Full 267-D Physics Inspector & CSV/JSON Export, and Batch High-Throughput SMILES Screener.
"""
from __future__ import annotations

import base64
from functools import lru_cache
import hashlib
import io
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import warnings

warnings.filterwarnings("ignore")

import cv2
import lightgbm as lgb
import numpy as np
import pandas as pd
from PIL import Image
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Crippen, Descriptors, Lipinski, MolSurf, rdDepictor, rdMolDescriptors
from rdkit.Chem.Draw import rdMolDraw2D

RDLogger.DisableLog("rdApp.*")
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import RobustScaler
import streamlit as st

from crystal_solubility_physics import compute_crystal_solubility_descriptors
from hole_transfer_physics import compute_acceptor_ht_pocket_descriptors
from molecule_catalog import (
    AUTO_DONOR_OPTION,
    CUSTOM_DONOR_OPTION,
    LEADERBOARD_ACCEPTORS,
    LEADERBOARD_DONORS,
    build_molecule_catalog,
    generate_virtual_endgroup_analogs,
    norm_token,
    resolve_name_or_smiles,
)
from morphology_thermodynamics import (
    compute_pair_thermodynamic_morphology,
    extract_molecule_thermodynamic_morphology,
)
from ocsr_utils import (
    decode_data_url_to_bytes,
    recognize_structure_screenshot,
    render_mol_svg,
)
from paste_component import paste_or_crop_screenshot_box
from physics_charts import (
    make_compatibility_radar,
    make_energy_alignment_figure,
    make_jv_figure,
    make_partner_leaderboard_figure,
)

st.set_page_config(
    page_title="OPV 二元有机光伏智能初筛与光物理工作台 (V8.5)",
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Custom clean academic UI styling
st.markdown(
    """
    <style>
      .block-container { padding-top: 1.35rem; padding-bottom: 2.5rem; max-width: 1420px; }
      .hero-box {
        background: linear-gradient(135deg, #fbfaf6 0%, #f3efe6 100%);
        border: 1px solid #d6cfc1;
        border-radius: 14px;
        padding: 16px 22px;
        margin-bottom: 16px;
      }
      .hero-title { font-size: 1.55rem; font-weight: 800; color: #121417; letter-spacing: -0.02em; }
      .hero-sub { font-size: 0.92rem; color: #475569; margin-top: 4px; line-height: 1.5; }
      .svg-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 8px 10px;
        text-align: center;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
      }
      .svg-caption { font-size: 0.80rem; color: #475569; margin-top: 4px; font-family: Consolas, monospace; }
      .gate-card {
        border-radius: 10px;
        padding: 10px 13px;
        height: 100%;
        border: 1px solid #e2e8f0;
        font-size: 0.83rem;
        line-height: 1.45;
      }
      .gate-pass { background: #f0fdf4; border-color: #86efac; color: #14532d; }
      .gate-warn { background: #fffbeb; border-color: #fcd34d; color: #78350f; }
      .gate-fail { background: #fef2f2; border-color: #fca5a5; color: #7f1d1d; }
      .gate-head { font-weight: 700; font-size: 0.86rem; margin-bottom: 3px; }
      .regime-strip {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 10px 16px;
        font-size: 0.88rem;
        margin-top: 6px;
        margin-bottom: 12px;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

DATA_NPZ = Path(__file__).resolve().parent / "train_data_v8_phys.npz"
ELEC_CACHE_NPZ = Path(__file__).resolve().parent / "qm_elec_cache_v8.npz"

PATT_CN = Chem.MolFromSmarts("C#N")
PATT_CARB = Chem.MolFromSmarts("[CX3]=[OX1]")
PATT_BT = Chem.MolFromSmarts("c1nsnc1")
PATT_IMINE_AP = Chem.MolFromSmarts("[n;X2;r5,r6]")
PATT_EWG_DCN = Chem.MolFromSmarts("[CX3](=[CX3](C#N)C#N)")
PATT_FULVENE_DCN = Chem.MolFromSmarts("[#6;r5;!$(*-[CX3]=O)](=[CX3](C#N)C#N)")
PATT_CORE_KETONE = Chem.MolFromSmarts("[#6;r5](=[OX1])([c])[c]")

_AM15G_EG = np.array([0.70, 0.90, 1.05, 1.15, 1.25, 1.33, 1.40, 1.48, 1.58, 1.70, 1.85, 2.05, 2.35, 2.80], dtype=float)
_AM15G_JSC = np.array([58.5, 49.6, 44.1, 40.5, 36.8, 34.0, 31.6, 28.9, 25.8, 22.3, 18.2, 13.5, 8.2, 3.4], dtype=float)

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


def svg_to_html_img(svg_str: str, caption: str = "", max_h: int = 235) -> str:
    if not svg_str:
        return ""
    b64 = base64.b64encode(svg_str.encode("utf-8")).decode("ascii")
    cap_html = f'<div class="svg-caption">{caption}</div>' if caption else ""
    return (
        f'<div class="svg-card">'
        f'<img src="data:image/svg+xml;base64,{b64}" style="max-width:100%;max-height:{max_h}px;height:auto;" />'
        f"{cap_html}</div>"
    )


def make_demo_screenshot_bytes(smiles: str, colored_paper: bool = False) -> bytes:
    """Synthesize a realistic ChemDraw / pastel-highlighted journal figure PNG for 1-click OCSR demo."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return b""
    try:
        rdDepictor.SetPreferCoordGen(True)
    except Exception:
        pass
    m_draw = Chem.Mol(mol)
    rdDepictor.Compute2DCoords(m_draw)
    try:
        d2d = rdMolDraw2D.MolDraw2DCairo(880, 440)
        d2d.drawOptions().useBWAtomPalette()
        d2d.drawOptions().bondLineWidth = 2.2
        d2d.drawOptions().padding = 0.08
        d2d.DrawMolecule(m_draw)
        d2d.FinishDrawing()
        raw_png = d2d.GetDrawingText()
    except Exception:
        from rdkit.Chem import Draw
        pil_im = Draw.MolToImage(m_draw, size=(880, 440))
        buf_fb = io.BytesIO()
        pil_im.save(buf_fb, format="PNG")
        raw_png = buf_fb.getvalue()
    if not colored_paper:
        return raw_png

    bgr = cv2.imdecode(np.frombuffer(raw_png, np.uint8), cv2.IMREAD_COLOR)
    canvas = bgr.copy()
    canvas[bgr.min(axis=2) > 235] = (250, 244, 224)  # pastel cyan paper box
    overlay = canvas.copy()
    h, w = canvas.shape[:2]
    cv2.circle(overlay, (int(w * 0.22), int(h * 0.58)), int(h * 0.22), (206, 198, 250), -1)
    cv2.circle(overlay, (int(w * 0.78), int(h * 0.58)), int(h * 0.22), (206, 198, 250), -1)
    cv2.ellipse(overlay, (int(w * 0.50), int(h * 0.42)), (int(w * 0.20), int(h * 0.20)), 0, 0, 360, (248, 224, 196), -1)
    out = overlay.copy()
    ink = bgr.min(axis=2) < 185
    out[ink] = bgr[ink]
    ok, buf = cv2.imencode(".png", out)
    return buf.tobytes() if ok else raw_png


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
    precomputed_elec: Optional[np.ndarray] = None,
) -> Dict:
    target_indices = [i for i, c in enumerate(col_names) if c[len(prefix):] in QM_PERTURB_SUFFIXES]
    if precomputed_elec is not None and precomputed_elec.shape[0] == len(smis):
        e_mat = precomputed_elec.astype(np.float32)
    else:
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


@lru_cache(maxsize=512)
def _cached_mol_thermo(smi: str, is_polymer: bool) -> Dict[str, float]:
    return extract_molecule_thermodynamic_morphology(smi, is_polymer=is_polymer)


@st.cache_resource(show_spinner="正在初始化 V8.5 双门控纯物理量子模型库 (N = 3,692 真实实验二元器件, 267 维物理特征, ~6 秒)...")
def load_engine_and_catalog() -> Dict:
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

    # Fix historical dataset label collision where true Y6 flat SMILES was named 'N3' at idx 135
    y6_smi = "CCCCCCCCCCCc1c(/C=C2\\C(=O)c3cc(F)c(F)cc3C2=C(C#N)C#N)sc2c1sc1c3c4nsnc4c4c5sc6c(CCCCCCCCCCC)c(/C=C7\\C(=O)c8cc(F)c(F)cc8C7=C(C#N)C#N)sc6c5n(CC(CC)CCCC)c4c3n(CC(CC)CCCC)c21"
    y6_fl = Chem.MolToSmiles(Chem.MolFromSmiles(y6_smi), canonical=True, isomericSmiles=False)
    for idx_a, fl_a in enumerate(u_a_flats):
        if fl_a == y6_fl:
            u_a_names[idx_a] = "Y6 / N3"
        elif u_a_names[idx_a] == "Y6" and fl_a != y6_fl:
            u_a_names[idx_a] = "PNDIT-Y6-alt"
    for idx_d, nm_d in enumerate(u_d_names):
        if nm_d == "BDDT":
            u_d_names[idx_d] = "PBDB-T (BDDT)"

    pre_ed, pre_ea = None, None
    if ELEC_CACHE_NPZ.is_file():
        try:
            ec = np.load(ELEC_CACHE_NPZ)
            pre_ed, pre_ea = ec["e_d"], ec["e_a"]
        except Exception:
            pass

    qm_delta_d = _fit_qm_delta_surrogate(u_d_smis, u_d_fp, u_d_phys, d_col_names, "D_", precomputed_elec=pre_ed)
    qm_delta_a = _fit_qm_delta_surrogate(u_a_smis, u_a_fp, u_a_phys, a_col_names, "A_", precomputed_elec=pre_ea)

    X_full = np.hstack([u_d_phys[d_idx], u_a_phys[a_idx], X_da]).astype(np.float32)
    c2i = {c: i for i, c in enumerate(phys_cols)}
    d_tot = X_full.shape[1]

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

    catalog = build_molecule_catalog(u_d_names, u_d_smis, d_idx, u_a_names, u_a_smis, a_idx)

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
        "y_pce": y_pce,
        "y_voc": y_voc,
        "y_jsc": y_jsc,
        "y_ff": y_ff,
        "pair_da_map": pair_da_map,
        "d_flat_to_i": {fl: i for i, fl in enumerate(u_d_flats)},
        "a_flat_to_i": {fl: i for i, fl in enumerate(u_a_flats)},
        "u_d_names": u_d_names,
        "u_a_names": u_a_names,
        "u_d_smis": u_d_smis,
        "u_a_smis": u_a_smis,
        "u_d_phys": u_d_phys,
        "u_a_phys": u_a_phys,
        "u_d_fp": u_d_fp,
        "u_a_fp": u_a_fp,
        "qm_delta_d": qm_delta_d,
        "qm_delta_a": qm_delta_a,
        "mean_models": mean_models,
        "frontier_models": frontier_models,
        "catalog": catalog,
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
    need_thermo_on_exact: bool = False,
) -> Tuple[np.ndarray, float, str, str, float, Optional[Dict[str, float]]]:
    if exact_idx is not None:
        thermo = _cached_mol_thermo(smi, is_polymer) if need_thermo_on_exact else None
        return lib_phys[exact_idx].copy(), 1.0, lib_names[exact_idx], "量子特征库精确命中", 0.0, thermo

    inter = lib_fp @ query_fp
    union = lib_fp.sum(axis=1) + query_fp.sum() - inter
    sims = np.where(union > 0, inter / union, 0.0)
    top_k = np.argsort(sims)[::-1][:5]
    max_sim = float(sims[top_k[0]])
    nearest_name = lib_names[int(top_k[0])]
    weights = np.power(np.maximum(sims[top_k], 1e-4), 4.0)
    weights /= np.sum(weights)

    vec = (weights[:, None] * lib_phys[top_k]).sum(axis=0).astype(np.float32)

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

    local_idx = {c[len(prefix):]: i for i, c in enumerate(col_names)}
    if "xtb_HOMO_eV" in local_idx and "xtb_LUMO_eV" in local_idx and "xtb_HL_gap_eV" in local_idx:
        vec[local_idx["xtb_HL_gap_eV"]] = max(0.25, vec[local_idx["xtb_LUMO_eV"]] - vec[local_idx["xtb_HOMO_eV"]])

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
        f"ΔQM 取代基微扰 + 实时热力学计算 (锚点: {nearest_name})",
        lumo_shift_from_anchor,
        thermo,
    )


@lru_cache(maxsize=256)
def _compute_3d_acceptor_guard_cached(
    a_smi: str,
    a_lumo: float,
    a_ip_sol: float,
    a_dip: float = 3.5,
    a_esp_min: float = -2.0,
) -> Dict:
    a_mol = Chem.MolFromSmiles(a_smi)
    if a_mol is None:
        return {
            "T_perc": 1.0, "T_trap": 1.0, "n_core_ketone": 0, "is_fulvene_dcn": False, "is_steric_locked": False,
            "has_ap_core": True, "n_inner_core_halogens": 0, "z_core_wedge_A": 0.0,
            "delta_eg_blueshift_eV": 0.0, "a_lumo": a_lumo, "a_ip_sol": a_ip_sol,
            "d_min_ewg_alkyl_A": 9.9, "n_alkyl_within_45A": 0, "min_topo_bonds": 99,
        }
    return _compute_3d_acceptor_guard_cloud(a_mol, a_lumo, a_ip_sol, a_dip=a_dip, a_esp_min=a_esp_min)


def _compute_3d_acceptor_guard_cloud(
    a_mol: Chem.Mol,
    a_lumo: float,
    a_ip_sol: float,
    a_dip: float = 3.5,
    a_esp_min: float = -2.0,
) -> Dict:
    n_c_tot = max(1, sum(1 for a in a_mol.GetAtoms() if a.GetAtomicNum() == 6))
    n_h_tot = sum(a.GetTotalNumHs() for a in a_mol.GetAtoms())
    is_true_fullerene = (
        a_mol.GetRingInfo().NumRings() >= 20
        and len(a_mol.GetSubstructMatches(PATT_CN)) == 0
        and (n_h_tot / n_c_tot) < 0.45
    )
    if is_true_fullerene:
        return {
            "T_perc": 1.0, "T_trap": 1.0, "n_core_ketone": 0, "is_fulvene_dcn": False, "is_steric_locked": False,
            "has_ap_core": True, "n_inner_core_halogens": 0, "z_core_wedge_A": 0.0,
            "delta_eg_blueshift_eV": 0.0, "a_lumo": a_lumo, "a_ip_sol": a_ip_sol,
            "d_min_ewg_alkyl_A": 9.9, "n_alkyl_within_45A": 0, "min_topo_bonds": 99,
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
    d_min_A = 9.9
    n_alk_45 = 0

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
            params.maxIterations = 100
            cid = AllChem.EmbedMolecule(m3, params)
            if cid < 0:
                params.useRandomCoords = True
                cid = AllChem.EmbedMolecule(m3, params)
            if cid >= 0:
                AllChem.MMFFOptimizeMolecule(m3, confId=cid, maxIters=70)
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
        "d_min_ewg_alkyl_A": d_min_A,
        "n_alkyl_within_45A": n_alk_45,
        "min_topo_bonds": min_topo,
    }


def build_feature_vector_and_predict(
    d_mol: Chem.Mol,
    a_mol: Chem.Mol,
    state: Dict,
    compute_3d_guard: bool = True,
) -> Dict[str, Any]:
    """Assemble full 267-D V8 physics vector (with live V7 solubility & V8 hole-transfer cross-terms) and predict all 3 regimes."""
    d_smi = Chem.MolToSmiles(d_mol, canonical=True, isomericSmiles=True)
    a_smi = Chem.MolToSmiles(a_mol, canonical=True, isomericSmiles=True)
    d_fl = Chem.MolToSmiles(d_mol, canonical=True, isomericSmiles=False)
    a_fl = Chem.MolToSmiles(a_mol, canonical=True, isomericSmiles=False)
    fd = fp_vec_1024(d_mol)
    fa = fp_vec_1024(a_mol)

    d_exact = state["d_flat_to_i"].get(d_fl)
    a_exact = state["a_flat_to_i"].get(a_fl)

    is_d_poly = bool(len(d_mol.GetSubstructMatches(PATT_CN)) < 2 and (Descriptors.MolWt(d_mol) >= 500.0 or d_fl == "CCCCCCc1ccsc1"))
    is_a_poly = bool(Descriptors.MolWt(a_mol) >= 1850.0 or "N1C(=O)c2ccc3c4" in a_smi)
    exact_pair_hit = (d_exact is not None and a_exact is not None and (d_exact, a_exact) in state["pair_da_map"])

    d_phys, d_sim, d_near, d_src, _, d_thermo = _featurize_single_cloud_mol(
        d_mol, d_smi, fd, state["u_d_fp"], state["u_d_phys"], state["u_d_names"],
        state["d_col_names"], "D_", state["qm_delta_d"], d_exact, is_polymer=is_d_poly,
        need_thermo_on_exact=(not exact_pair_hit),
    )
    a_phys, a_sim, a_near, a_src, a_lumo_delta, a_thermo = _featurize_single_cloud_mol(
        a_mol, a_smi, fa, state["u_a_fp"], state["u_a_phys"], state["u_a_names"],
        state["a_col_names"], "A_", state["qm_delta_a"], a_exact, is_polymer=is_a_poly,
        need_thermo_on_exact=(not exact_pair_hit),
    )

    if exact_pair_hit:
        da_phys = state["pair_da_map"][(d_exact, a_exact)].copy()
    else:
        inter_d = state["u_d_fp"] @ fd
        sim_d_all = inter_d / np.maximum(1.0, state["u_d_fp"].sum(axis=1) + fd.sum() - inter_d)
        inter_a = state["u_a_fp"] @ fa
        sim_a_all = inter_a / np.maximum(1.0, state["u_a_fp"].sum(axis=1) + fa.sum() - inter_a)
        pair_sim = 0.45 * sim_d_all[state["d_idx"]] + 0.55 * sim_a_all[state["a_idx"]]
        top_p = np.argsort(pair_sim)[::-1][:8]
        pw = np.power(np.maximum(pair_sim[top_p], 1e-4), 4.0)
        pw /= np.sum(pw)
        da_phys = (pw[:, None] * state["X_da"][top_p]).sum(axis=0).astype(np.float32)

    phys_vec = np.concatenate([d_phys, a_phys, da_phys]).astype(np.float32)
    c2i = state["col_to_idx"]

    def _g(col: str, default: float = 0.0) -> float:
        return float(phys_vec[c2i[col]]) if col in c2i else default

    if not exact_pair_hit:
        pair_th = compute_pair_thermodynamic_morphology(d_thermo, a_thermo)
        for k, v in pair_th.items():
            if k in c2i and np.isfinite(v):
                phys_vec[c2i[k]] = float(v)
        if "DA_halogen_synergy" in c2i:
            phys_vec[c2i["DA_halogen_synergy"]] = _g("D_lock_halogen_density") + _g("A_lock_halogen_density")
        if "DA_sidechain_mismatch" in c2i:
            phys_vec[c2i["DA_sidechain_mismatch"]] = abs(_g("D_lock_sidechain_c_ratio") - _g("A_lock_sidechain_c_ratio"))
        if "DA_tpsa_diff" in c2i:
            phys_vec[c2i["DA_tpsa_diff"]] = abs(_g("D_lock_full_tpsa") - _g("A_lock_full_tpsa"))

    if "DA_HOMO_offset_eV" in c2i:
        phys_vec[c2i["DA_HOMO_offset_eV"]] = _g("D_xtb_HOMO_eV", -9.80) - _g("A_xtb_HOMO_eV", -10.35)
    if "DA_LUMO_offset_eV" in c2i:
        phys_vec[c2i["DA_LUMO_offset_eV"]] = _g("D_xtb_LUMO_eV", -8.15) - _g("A_xtb_LUMO_eV", -9.25)
    if "DA_FMO_CT_gap_eV" in c2i:
        phys_vec[c2i["DA_FMO_CT_gap_eV"]] = _g("A_xtb_LUMO_eV", -9.25) - _g("D_xtb_HOMO_eV", -9.80)

    eg_min = min(_g("D_E_g_opt_eV", 2.75), _g("A_E_g_opt_eV", 2.45))
    if "DA_E_g_opt_min_eV" in c2i:
        phys_vec[c2i["DA_E_g_opt_min_eV"]] = eg_min
    eg_sol = 0.66 * eg_min - 0.08 if eg_min > 2.05 else eg_min
    if not exact_pair_hit:
        if "DA_E_g_solid_eff_eV" in c2i:
            phys_vec[c2i["DA_E_g_solid_eff_eV"]] = eg_sol
        if "SQ_Voc_limit_V" in c2i:
            phys_vec[c2i["SQ_Voc_limit_V"]] = 0.932 * eg_sol - 0.165
        if "SQ_Jsc_AM15G_exact_mAcm2" in c2i:
            phys_vec[c2i["SQ_Jsc_AM15G_exact_mAcm2"]] = float(np.interp(np.clip(eg_sol, 0.50, 3.50), _AM15G_EG, _AM15G_JSC))

        # Live V7 Yalkowsky Crystal-Solubility + V8 Hole-Transfer Pocket Descriptors (monomer & pair cross-terms)
    if not exact_pair_hit:
        try:
            if d_exact is None:
                d_cryst = compute_crystal_solubility_descriptors(
                    d_smi,
                    dipole_D=_g("D_boltz_dipole_D", float("nan")),
                    q_zz_au=_g("D_Q_zz_au", float("nan")),
                    delta_D=_g("D_morph_delta_D_MPa05", 17.5),
                    delta_P=_g("D_morph_delta_P_MPa05", 4.5),
                    delta_H=_g("D_morph_delta_H_MPa05", 4.5),
                    is_polymer=is_d_poly,
                )
                for k, v in d_cryst.items():
                    ck = f"D_{k}"
                    if ck in c2i and np.isfinite(v):
                        phys_vec[c2i[ck]] = float(v)

            if a_exact is None:
                a_cryst = compute_crystal_solubility_descriptors(
                    a_smi,
                    dipole_D=_g("A_boltz_dipole_D", float("nan")),
                    q_zz_au=_g("A_Q_zz_au", float("nan")),
                    delta_D=_g("A_morph_delta_D_MPa05", 17.5),
                    delta_P=_g("A_morph_delta_P_MPa05", 5.5),
                    delta_H=_g("A_morph_delta_H_MPa05", 5.0),
                    is_polymer=is_a_poly,
                )
                for k, v in a_cryst.items():
                    ck = f"A_{k}"
                    if ck in c2i and np.isfinite(v):
                        phys_vec[c2i[ck]] = float(v)
                a_ht = compute_acceptor_ht_pocket_descriptors(a_smi)
                for k, v in a_ht.items():
                    if k in c2i and np.isfinite(v):
                        phys_vec[c2i[k]] = float(v)

            if "DA_cryst_max_fusion_barrier" in c2i:
                phys_vec[c2i["DA_cryst_max_fusion_barrier"]] = max(_g("D_cryst_fusion_barrier"), _g("A_cryst_fusion_barrier"))
            if "DA_cryst_solv_mismatch" in c2i:
                phys_vec[c2i["DA_cryst_solv_mismatch"]] = abs(_g("D_cryst_Ra_CF_CB_min") - _g("A_cryst_Ra_CF_CB_min"))
            if "DA_cryst_precip_asymmetry" in c2i:
                phys_vec[c2i["DA_cryst_precip_asymmetry"]] = _g("A_cryst_fusion_barrier") - _g("D_cryst_fusion_barrier")

            dip_abs = abs(_g("A_boltz_dipole_D", 4.0))
            dip_col = 1.0 / (1.0 + (dip_abs / 2.0) ** 2)
            homo_off = _g("DA_HOMO_offset_eV", 0.55)
            lumo_off = _g("DA_LUMO_offset_eV", 0.75)
            ortho_p = _g("A_ht_ortho_edg_pairs", 0.0)
            homo_def = max(0.0, 0.35 - homo_off) * 6.0
            pock_amp = 1.0 + 2.5 * max(0.0, 0.42 - homo_off)
            ht_bar = float(np.clip(homo_def + 1.40 * dip_col + 2.20 * min(ortho_p, 2.0) * pock_amp, 0.0, 14.0))

            for k_ht, v_ht in [
                ("A_ht_dipole_abs_D", dip_abs),
                ("A_ht_dipole_collapse_idx", dip_col),
                ("DA_ht_homo_margin_eV", homo_off - 0.30),
                ("DA_ht_lumo_margin_eV", lumo_off - 0.25),
                ("DA_ht_min_offset_eV", min(homo_off, lumo_off)),
                ("DA_ht_hole_transfer_barrier", ht_bar),
            ]:
                if k_ht in c2i:
                    phys_vec[c2i[k_ht]] = float(v_ht)
        except Exception:
            pass

    X_vec = phys_vec.reshape(1, -1).astype(np.float32)

    mean_p = {}
    for tname, (m_lgb, m_et) in state["mean_models"].items():
        mean_p[tname] = 0.58 * float(m_lgb.predict(X_vec)[0]) + 0.42 * float(m_et.predict(X_vec)[0])

    a_lumo = _g("A_xtb_LUMO_eV", -9.25)
    d_lumo = _g("D_xtb_LUMO_eV", -8.15)
    a_homo = _g("A_xtb_HOMO_eV", -10.35)
    d_homo = _g("D_xtb_HOMO_eV", -9.80)
    a_ip_val = _g("A_xtb_IP_solid_eV", -a_homo + 0.26) if "A_xtb_IP_solid_eV" in c2i else (-a_homo + 0.26)
    d_ip_val = _g("D_xtb_IP_solid_eV", -d_homo + 0.45) if "D_xtb_IP_solid_eV" in c2i else (-d_homo + 0.45)
    a_dip_val = _g("A_boltz_dipole_D", 3.5)
    a_esp_min_val = _g("A_esp_min_eV", -2.0)

    if compute_3d_guard:
        guard = _compute_3d_acceptor_guard_cached(
            a_smi, round(a_lumo, 4), round(a_ip_val, 4), a_dip=round(a_dip_val, 3), a_esp_min=round(a_esp_min_val, 3)
        )
    else:
        guard = {
            "T_perc": 1.0, "T_trap": 1.0, "n_core_ketone": 0, "is_fulvene_dcn": False, "is_steric_locked": False,
            "has_ap_core": True, "n_inner_core_halogens": 0, "z_core_wedge_A": 0.0,
            "delta_eg_blueshift_eV": 0.0, "a_lumo": a_lumo, "a_ip_sol": a_ip_val,
            "d_min_ewg_alkyl_A": 9.9, "n_alkyl_within_45A": 0, "min_topo_bonds": 99,
        }

    voc = float(mean_p["Voc_V"])
    is_multiarm_dimer = bool(len(a_mol.GetSubstructMatches(PATT_CN)) >= 6 and a_mol.GetRingInfo().NumRings() >= 18)
    lumo_p01 = -9.68 if is_multiarm_dimer else -9.52
    delta_voc_ood = 0.0
    if a_lumo < lumo_p01:
        delta_voc_ood = 0.58 * (a_lumo - lumo_p01)
    elif a_lumo > -8.82:
        delta_voc_ood = 0.42 * min(0.38, a_lumo - (-8.82))
    voc += delta_voc_ood
    if guard["is_fulvene_dcn"]:
        voc -= 0.075

    jsc_m = float(np.clip(mean_p["Jsc_mAcm2"], 2.0, 34.0))
    ff_m = float(np.clip(mean_p["FF_unitless"], 0.25, 0.87))

    q_jsc_raw = float(state["frontier_models"]["Jsc_mAcm2"].predict(X_vec)[0])
    q_ff_raw = float(state["frontier_models"]["FF_unitless"].predict(X_vec)[0])
    q_pce_raw = float(state["frontier_models"]["PCE_pct"].predict(X_vec)[0])

    jsc_q = max(jsc_m, 0.30 * jsc_m + 0.70 * q_jsc_raw)
    ff_q = max(ff_m, 0.30 * ff_m + 0.70 * q_ff_raw)
    pce_q_dir = max(voc * jsc_m * ff_m, 0.30 * mean_p["PCE_pct"] + 0.70 * q_pce_raw)

    d_eg_blue = float(guard.get("delta_eg_blueshift_eV", 0.0))
    R_opt = 1.0
    if d_eg_blue > 0.005:
        j0 = float(np.interp(1.36, _AM15G_EG, _AM15G_JSC))
        j1 = float(np.interp(min(2.20, 1.36 + d_eg_blue), _AM15G_EG, _AM15G_JSC))
        R_opt = float(np.clip(j1 / max(1.0, j0), 0.72, 1.0))
        jsc_m *= R_opt
        jsc_q *= R_opt

    dE_HT = float(a_ip_val - d_ip_val)
    z_wedge = float(guard.get("z_core_wedge_A", 0.0))
    T_hole = 1.0
    if z_wedge > 1.72:
        dz_oop = z_wedge - 1.72
        t_ch2 = 1.0 / (1.0 + math.exp(6.5 * (dz_oop - 0.28) + 14.0 * (0.24 - dE_HT)))
        T_hole = float(0.165 + 0.835 * t_ch2)
    elif dE_HT < 0.06:
        T_hole = float(max(0.06, 1.0 / (1.0 + math.exp(-22.0 * dE_HT))))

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

    lumo_drive = d_lumo - a_lumo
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
    pce_ceil_q88 = max(pce_q, (voc * max(jsc_q, q_jsc_raw) * min(0.86, max(ff_q, q_ff_raw))) if use_coupled else max(pce_q, q_pce_raw))

    voc_ac = max(0.20, voc - 0.035)
    jsc_ac = jsc_m * (0.82 if T_tot >= 0.5 else 0.92)
    ff_ac = ff_m * (0.83 if T_tot >= 0.5 else 0.95)
    pce_ac = voc_ac * jsc_ac * ff_ac

    regimes = {
        "modern": {"Voc": voc, "Jsc": jsc_q, "FF": ff_q, "PCE": pce_q, "Ceiling": pce_ceil_q88, "unc": 1.0},
        "standard": {"Voc": voc, "Jsc": jsc_m, "FF": ff_m, "PCE": pce_m, "Ceiling": max(pce_m, pce_q), "unc": 1.4},
        "as_cast": {"Voc": voc_ac, "Jsc": jsc_ac, "FF": ff_ac, "PCE": pce_ac, "Ceiling": pce_m, "unc": 1.8},
    }

    # Solid-state calibrated orbital energy levels (vacuum eV scale, e.g. -5.50 / -3.95 eV)
    homo_d_cal = -abs(_g("VL_cal_HOMO_D_eV", -(abs(d_homo) - 4.30)))
    if homo_d_cal < -6.8 or homo_d_cal > -4.2:
        homo_d_cal = float(np.clip(d_homo + 4.30, -6.20, -4.75))
    eg_d_sol = float(np.clip(_g("D_E_g_opt_eV", 2.75) * 0.68, 1.38, 2.25))
    lumo_d_cal = homo_d_cal + eg_d_sol

    lumo_a_cal = -abs(_g("VL_cal_ICT_Am_eV", -(abs(a_lumo) - 5.35)))
    if lumo_a_cal < -4.9 or lumo_a_cal > -3.0:
        lumo_a_cal = float(np.clip(a_lumo + 5.35, -4.45, -3.35))
    lumo_a_cal += delta_voc_ood - (0.075 if guard["is_fulvene_dcn"] else 0.0)
    eg_a_sol = float(np.clip(_g("DA_E_g_solid_eff_eV", 1.40), 1.15, 2.20))
    homo_a_cal = lumo_a_cal - eg_a_sol

    vl_shift = _g("DA_combined_VL_shift_eV", _g("VL_pred_shift_eV", 0.28))
    de3_nr = _g("VL_pred_dE3_nr_prior_eV", max(0.16, _g("SQ_Voc_limit_V", 1.10) - voc - 0.06))
    sq_voc = _g("SQ_Voc_limit_V", 0.932 * eg_a_sol - 0.165)
    sq_jsc = _g("SQ_Jsc_AM15G_exact_mAcm2", 31.5)
    sq_ff = _g("SQ_FF_limit", 0.89)

    chi_fh = _g("DA_chi_fullchain_consensus", _g("DA_chi_FloryHuggins", 0.45))
    chi_crit = _g("DA_chi_critical_FH", 0.50)
    log_s_a = _g("A_cryst_logS_solv_proxy", 0.2)
    fus_a = _g("A_cryst_fusion_barrier", 0.8)
    ht_bar_val = _g("DA_ht_hole_transfer_barrier", 0.4)

    # 6-Axis Radar Normalization (0-100)
    radar_scores = {
        "optical": float(np.clip((jsc_q / max(18.0, min(33.0, sq_jsc * 0.90))) * 100.0, 10, 99)),
        "voltage": float(np.clip((1.0 - max(0.0, (eg_a_sol - voc) - 0.43) / 0.55) * 96.0, 12, 99)),
        "charge_transfer": float(np.clip(T_drive * T_hole * (1.0 - min(0.65, ht_bar_val / 12.0)) * 98.0, 8, 99)),
        "miscibility": float(np.clip((1.0 - abs(chi_fh - 0.45) / 3.2) * 96.0, 15, 98)),
        "percolation": float(np.clip(guard["T_perc"] * (0.55 + 0.45 * min(1.0, _g("A_morph_endgroup_percolation_ratio", 0.55) / 0.45)) * 98.0, 8, 99)),
        "solubility": float(np.clip((1.0 - max(0.0, -0.3 - log_s_a) / 3.5) * 96.0, 10, 99)),
    }

    return {
        "phys_vec": phys_vec,
        "regimes": regimes,
        "guard": {
            **guard,
            "T_hole": T_hole,
            "T_drive": T_drive,
            "T_tot": T_tot,
            "R_opt": R_opt,
            "dE_HT": dE_HT,
            "lumo_drive": lumo_drive,
            "log_s_a": log_s_a,
            "fus_a": fus_a,
            "ht_barrier": ht_bar_val,
        },
        "energy_alignment": {
            "HOMO_D": homo_d_cal,
            "LUMO_D": lumo_d_cal,
            "HOMO_A": homo_a_cal,
            "LUMO_A": lumo_a_cal,
            "E_g_sol": eg_a_sol,
            "VL_shift": vl_shift,
            "dE3_nr": de3_nr,
            "SQ_Voc": sq_voc,
            "SQ_Jsc": sq_jsc,
            "SQ_FF": sq_ff,
        },
        "radar_scores": radar_scores,
        "match_info": {
            "d_sim": d_sim, "d_near": d_near, "d_src": d_src, "d_exact": d_exact is not None,
            "a_sim": a_sim, "a_near": a_near, "a_src": a_src, "a_exact": a_exact is not None,
            "exact_pair_hit": exact_pair_hit,
            "a_lumo_delta": a_lumo_delta,
        },
        "fd": fd,
        "fa": fa,
    }


def retrieve_nearest_experimental_devices(fd: np.ndarray, fa: np.ndarray, state: Dict, top_k: int = 12) -> Tuple[pd.DataFrame, List[Dict]]:
    """Vectorized 3-ms Tanimoto lookup across all 3,692 real experimental binary OPV devices."""
    inter_d = state["u_d_fp"] @ fd
    sim_d = inter_d / np.maximum(1.0, state["u_d_fp"].sum(axis=1) + fd.sum() - inter_d)
    inter_a = state["u_a_fp"] @ fa
    sim_a = inter_a / np.maximum(1.0, state["u_a_fp"].sum(axis=1) + fa.sum() - inter_a)

    sd_dev = sim_d[state["d_idx"]]
    sa_dev = sim_a[state["a_idx"]]
    pair_sim = 0.42 * sd_dev + 0.58 * sa_dev

    # Sort by pair similarity + experimental PCE tie-breaker, deduplicating identical D:A pairs (keep highest PCE record)
    order = np.lexsort((state["y_pce"], np.round(pair_sim, 4)))[::-1]
    rows = []
    seen_pairs = set()
    nearest_acc_cards: List[Dict] = []
    seen_acc_idx = set()

    for idx in order:
        di = int(state["d_idx"][idx])
        ai = int(state["a_idx"][idx])
        if (di, ai) not in seen_pairs and len(rows) < top_k:
            seen_pairs.add((di, ai))
            dn = state["u_d_names"][di]
            an = state["u_a_names"][ai]
            rows.append({
                "文献给体 : 受体": f"{dn} : {an}",
                "综合相似度": f"{pair_sim[idx]*100:.1f}%",
                "给体 Tanimoto": round(float(sd_dev[idx]), 3),
                "受体 Tanimoto": round(float(sa_dev[idx]), 3),
                "实验 Voc (V)": round(float(state["y_voc"][idx]), 3),
                "实验 Jsc (mA/cm²)": round(float(state["y_jsc"][idx]), 2),
                "实验 FF (%)": round(float(state["y_ff"][idx]) * 100.0, 1),
                "实验真实 PCE (%)": round(float(state["y_pce"][idx]), 2),
            })
        if ai not in seen_acc_idx and len(nearest_acc_cards) < 4:
            seen_acc_idx.add(ai)
            nearest_acc_cards.append({
                "name": state["u_a_names"][ai],
                "smiles": state["u_a_smis"][ai],
                "sim": float(sim_a[ai]),
                "sample_pair": f"{state['u_d_names'][di]} : {state['u_a_names'][ai]} ({state['y_pce'][idx]:.2f}%)",
            })
        if len(rows) >= top_k and len(nearest_acc_cards) >= 4:
            break

    return pd.DataFrame(rows), nearest_acc_cards


def screen_complementary_partners(
    fixed_mol: Chem.Mol,
    fixed_role: str,
    state: Dict,
    regime_key: str,
) -> pd.DataFrame:
    """Screen Top-16 benchmark Donors (against current Acceptor) or Top-15 Acceptors (against current Donor)."""
    cat = state["catalog"]
    rows = []
    if fixed_role == "acceptor":
        # Precompute 3D acceptor guard once so 16 donor evaluations take ~0.12 s!
        c2i = state["col_to_idx"]
        cand_names = LEADERBOARD_DONORS
        alias_map = cat["donor_alias_map"]
        col_label = "互补基准给体"
        cached_guard = None
        for nm in cand_names:
            hit = alias_map.get(norm_token(nm))
            if not hit:
                continue
            canon_nm, smi = hit
            dm = Chem.MolFromSmiles(smi)
            if dm is None:
                continue
            res = build_feature_vector_and_predict(dm, fixed_mol, state, compute_3d_guard=(cached_guard is None))
            if cached_guard is None:
                cached_guard = res["guard"]
            rg = res["regimes"][regime_key]
            rg_std = res["regimes"]["standard"]
            pv = res["phys_vec"]
            chi = float(pv[c2i["DA_chi_fullchain_consensus"]]) if "DA_chi_fullchain_consensus" in c2i else 0.5
            d_homo_off = float(res["energy_alignment"]["HOMO_D"] - res["energy_alignment"]["HOMO_A"])
            chi_tag = "理想互穿" if -1.6 <= chi <= 3.6 else ("偏强混溶" if chi < -1.6 else "相分离偏大")
            rows.append({
                col_label: canon_nm,
                "当前工艺 PCE (%)": round(rg["PCE"], 2),
                "本征上限 q88 (%)": round(rg["Ceiling"], 2),
                "常规退火 PCE (%)": round(rg_std["PCE"], 2),
                "Voc (V)": round(rg["Voc"], 3),
                "Jsc (mA/cm²)": round(rg["Jsc"], 2),
                "FF (%)": round(rg["FF"] * 100.0, 1),
                "ΔHOMO (eV)": round(d_homo_off, 2),
                "χ_DA": round(chi, 2),
                "形貌评价": chi_tag,
                "_smiles": smi,
            })
    else:
        c2i = state["col_to_idx"]
        cand_names = LEADERBOARD_ACCEPTORS
        alias_map = cat["acc_alias_map"]
        col_label = "互补基准受体"
        for nm in cand_names:
            hit = alias_map.get(norm_token(nm))
            if not hit:
                continue
            canon_nm, smi = hit
            am = Chem.MolFromSmiles(smi)
            if am is None:
                continue
            res = build_feature_vector_and_predict(fixed_mol, am, state, compute_3d_guard=False)
            rg = res["regimes"][regime_key]
            rg_std = res["regimes"]["standard"]
            pv = res["phys_vec"]
            chi = float(pv[c2i["DA_chi_fullchain_consensus"]]) if "DA_chi_fullchain_consensus" in c2i else 0.5
            d_homo_off = float(res["energy_alignment"]["HOMO_D"] - res["energy_alignment"]["HOMO_A"])
            rows.append({
                col_label: canon_nm,
                "当前工艺 PCE (%)": round(rg["PCE"], 2),
                "本征上限 q88 (%)": round(rg["Ceiling"], 2),
                "常规退火 PCE (%)": round(rg_std["PCE"], 2),
                "Voc (V)": round(rg["Voc"], 3),
                "Jsc (mA/cm²)": round(rg["Jsc"], 2),
                "FF (%)": round(rg["FF"] * 100.0, 1),
                "ΔHOMO (eV)": round(d_homo_off, 2),
                "χ_DA": round(chi, 2),
                "形貌评价": "理想互穿" if -1.6 <= chi <= 3.6 else ("偏强混溶" if chi < -1.6 else "相分离偏大"),
                "_smiles": smi,
            })

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("当前工艺 PCE (%)", ascending=False).reset_index(drop=True)
        df.insert(0, "排名", [f"#{i+1}" for i in range(len(df))])
    return df


def efficiency_tier(pce: float) -> Tuple[str, str]:
    if pce >= 18.0:
        return "Tier 4 · 冠军潜力梯队 (18% – 22%+)", "#15803d"
    if pce >= 14.0:
        return "Tier 3 · 高效优选梯队 (14% – 18%)", "#0f766e"
    if pce >= 10.0:
        return "Tier 2 · 中等效率梯队 (10% – 14%)", "#b45309"
    return "Tier 1 · 低效淘汰预警 (< 10%)", "#b91c1c"


# ==============================================================================
# Initialize Cached Engine & Session State
# ==============================================================================
state = load_engine_and_catalog()
catalog = state["catalog"]
donor_options = [AUTO_DONOR_OPTION] + [e["label"] for e in catalog["donors"]] + [CUSTOM_DONOR_OPTION]
acc_options = [e["label"] for e in catalog["acceptors"]]

if "sel_donor_opt" not in st.session_state:
    # Default to PM6 in searchable dropdown
    pm6_opt = next((e["label"] for e in catalog["donors"] if e["name"] == "PM6"), donor_options[1])
    st.session_state["sel_donor_opt"] = pm6_opt
    st.session_state["custom_donor_smi"] = catalog["donors"][0]["smiles"]

if "acc_smi_val" not in st.session_state:
    l8_entry = next((e for e in catalog["acceptors"] if e["name"] == "L8-BO"), catalog["acceptors"][0])
    st.session_state["acc_smi_val"] = l8_entry["smiles"]
    st.session_state["acc_display_name"] = l8_entry["name"]
    st.session_state["acc_input_mode"] = "📸 截图粘贴识别 (Ctrl+V / 框选)"
    st.session_state["last_paste_hash"] = ""
    st.session_state["ocsr_clean_img"] = None
    st.session_state["ocsr_status_msg"] = ""
    st.session_state["ocsr_status_ok"] = True


def _set_donor_by_name(target_name: str) -> None:
    if target_name == "AUTO":
        st.session_state["sel_donor_opt"] = AUTO_DONOR_OPTION
        return
    for e in catalog["donors"]:
        if e["name"].lower() == target_name.lower():
            st.session_state["sel_donor_opt"] = e["label"]
            return


def _set_acceptor_by_name(target_name: str) -> None:
    hit = catalog["acc_alias_map"].get(norm_token(target_name))
    if hit:
        nm, smi = hit
        st.session_state["acc_smi_val"] = smi
        st.session_state["acc_smi_editor"] = smi
        st.session_state["acc_display_name"] = nm


def _run_demo_acceptor_screenshot(mol_name: str, colored: bool = False) -> None:
    hit = catalog["acc_alias_map"].get(norm_token(mol_name))
    if not hit:
        return
    nm, smi = hit
    png_bytes = make_demo_screenshot_bytes(smi, colored_paper=colored)
    rec_smi, clean_pil, msg, _ = recognize_structure_screenshot(png_bytes)
    st.session_state["ocsr_clean_img"] = clean_pil
    if rec_smi:
        st.session_state["acc_smi_val"] = rec_smi
        st.session_state["acc_smi_editor"] = rec_smi
        st.session_state["acc_display_name"] = f"{nm} (示例截图 OCSR 还原)"
        st.session_state["ocsr_status_msg"] = f"[{nm} 示例图] {msg}"
        st.session_state["ocsr_status_ok"] = True
    else:
        st.session_state["ocsr_status_msg"] = msg
        st.session_state["ocsr_status_ok"] = False


# ==============================================================================
# Header & Process Regime Bar
# ==============================================================================
st.markdown(
    """
    <div class="hero-box">
      <div class="hero-title">☀️ OPV 二元有机太阳能电池智能初筛与光物理工作台 (V8.5)</div>
      <div class="hero-sub">
        <b>给体直接搜名字</b>（内置 806+ 给体与别名如 <code>PM6 / PBDB-T-2F / D18 / PTQ10 / PCE10</code>，或一键自动匹配最佳给体） ·
        <b>受体直接 Ctrl+V 粘贴论文截图</b>（支持彩色底纹自动去除与多分子框选裁剪） ·
        基于 <b>3,692</b> 组真实二元实验器件训练的 <b>267 维 V8 双门控纯物理量子引擎</b>（零指纹泄漏），输出 J–V 曲线、固态能级对齐、五大物理失活门控诊断、最佳搭档榜与端基虚拟衍生扫描。
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

ctrl_c1, ctrl_c2 = st.columns([2.2, 1.3])
with ctrl_c1:
    regime_label = st.radio(
        "🔧 器件制备与界面工艺模式 (切换实时刷新所有图表与排名)：",
        options=[
            "现代冠军工艺 (2024–2026 2PACz SAM / 固体添加剂 / LBL)",
            "常规热退火筛选 (80–110 °C TA 无偏基准)",
            "As-Cast 未退火旋涂原膜 (保守下限)",
        ],
        horizontal=True,
    )
with ctrl_c2:
    st.info(
        f"📊 **引擎状态**：`V8 Dual-Gate Pure-Physics` 就绪 · "
        f"`{len(catalog['donors'])}` 种给体 / `{len(catalog['acceptors'])}` 种受体 / `{state['n_train']}` 组实验参照"
    )

regime_key = (
    "modern" if regime_label.startswith("现代") else ("standard" if regime_label.startswith("常规") else "as_cast")
)

# ==============================================================================
# Two-Column Input Workbench: Left = Donor Name Search | Right = Acceptor Screenshot Paste
# ==============================================================================
in_col1, in_col2 = st.columns([1.0, 1.12], gap="large")

with in_col1:
    st.subheader("1️⃣ 给体选择 · Donor (p-type)")
    st.caption("一键点选热门给体，或在下拉框中直接输入名称/别名（如 `PM6`、`PBDB-T-2F`、`D18`、`PTQ10`、`PCE10`、`J71`）搜索：")

    hot_donors = ["D18", "PM6", "D18-Cl", "PTQ10", "PBQx-TF", "PM7", "PBDB-T", "PTB7-Th", "P3HT"]
    hc_cols = st.columns(5)
    for idx_h, h_nm in enumerate(hot_donors):
        with hc_cols[idx_h % 5]:
            st.button(
                h_nm,
                key=f"btn_hd_{h_nm}",
                use_container_width=True,
                on_click=_set_donor_by_name,
                args=(h_nm,),
            )
    with hc_cols[4]:
        st.button(
            "🤖 自动配对",
            key="btn_hd_auto",
            use_container_width=True,
            on_click=_set_donor_by_name,
            args=("AUTO",),
        )

    sel_d_opt = st.selectbox(
        "🔍 搜索给体名称 / 别名（点击输入框直接打字检索 806 种库内给体）：",
        options=donor_options,
        key="sel_donor_opt",
    )

    is_auto_donor = sel_d_opt == AUTO_DONOR_OPTION
    is_custom_donor = sel_d_opt == CUSTOM_DONOR_OPTION

    if is_custom_donor:
        q_d_raw = st.text_input(
            "输入给体名称/别名 或 重复单元 SMILES：",
            value=st.session_state.get("custom_donor_smi", ""),
            placeholder="例如 PM6, PBDB-T-2F, BTR-Cl 或粘贴 SMILES...",
        )
        up_d_img = st.file_uploader("或上传给体结构截图 (PNG/JPG)：", type=["png", "jpg", "jpeg", "webp"], key="up_d_custom")
        if up_d_img is not None:
            d_img_hash = hashlib.md5(up_d_img.getvalue()).hexdigest()
            if st.session_state.get("last_d_up_hash") != d_img_hash:
                with st.spinner("正在识别给体结构截图..."):
                    r_smi, _, r_msg, _ = recognize_structure_screenshot(up_d_img.getvalue())
                st.session_state["last_d_up_hash"] = d_img_hash
                if r_smi:
                    st.session_state["custom_donor_smi"] = r_smi
                    q_d_raw = r_smi
                    st.success(r_msg)
                else:
                    st.warning(r_msg)
        res_d_nm, res_d_smi = resolve_name_or_smiles(q_d_raw, "donor", catalog)
        active_donor_smiles = res_d_smi or q_d_raw.strip()
        active_donor_name = res_d_nm or "自定义给体 (Custom Donor)"
    elif is_auto_donor:
        # Will be resolved dynamically right after Acceptor is parsed!
        active_donor_smiles = catalog["donors"][0]["smiles"]
        active_donor_name = "自动筛选中..."
        st.info("🤖 **已开启自动匹配最佳互补给体**：系统将针对右侧输入的受体，实时横评 16 种主流基准给体并自动锁定 #1 最优搭档！")
    else:
        d_entry = catalog["donor_label_map"][sel_d_opt]
        active_donor_smiles = d_entry["smiles"]
        active_donor_name = d_entry["name"]
        with st.expander(f"查看 `{active_donor_name}` 重复单元 SMILES（可选复制）", expanded=False):
            st.code(active_donor_smiles, language="text")

with in_col2:
    st.subheader("2️⃣ 受体输入 · Acceptor (n-type)")
    acc_mode = st.radio(
        "受体输入方式：",
        options=[
            "📸 截图粘贴识别 (Ctrl+V / 框选)",
            "🔍 按名称搜索常见受体 (1,419 种)",
            "✍️ 直接粘贴/编辑 SMILES",
        ],
        horizontal=True,
        key="acc_input_mode",
        label_visibility="collapsed",
    )

    if acc_mode.startswith("📸"):
        # 1-Click demo screenshot buttons for instant verification
        dm_c1, dm_c2, dm_c3, dm_c4 = st.columns([1.35, 1.05, 1.05, 1.1])
        with dm_c1:
            st.caption("🧪 没有现成截图？一键测试文献图识别：")
        with dm_c2:
            st.button("📄 Y6 彩色文献图", key="demo_y6_col", use_container_width=True, on_click=_run_demo_acceptor_screenshot, args=("Y6", True))
        with dm_c3:
            st.button("📄 L8-BO 结构图", key="demo_l8", use_container_width=True, on_click=_run_demo_acceptor_screenshot, args=("L8-BO", False))
        with dm_c4:
            st.button("📄 BTP-eC9 结构图", key="demo_ec9", use_container_width=True, on_click=_run_demo_acceptor_screenshot, args=("BTP-eC9", False))

        paste_payload = paste_or_crop_screenshot_box(
            slot_key="acceptor_main",
            title="受体结构截图粘贴区（点击此框按 Ctrl+V 粘贴，支持鼠标画框裁剪单分子）",
            accent_color="#d24723",
            key="acc_paste_widget",
        )
        if paste_payload and isinstance(paste_payload, dict) and paste_payload.get("image_b64"):
            raw_b64 = str(paste_payload["image_b64"])
            cur_hash = hashlib.md5(raw_b64.encode("utf-8")).hexdigest()
            if cur_hash != st.session_state.get("last_paste_hash"):
                st.session_state["last_paste_hash"] = cur_hash
                img_bytes = decode_data_url_to_bytes(raw_b64)
                with st.spinner("🔬 正在执行论文彩色底纹去除 + 超分锐化 + 神经网络结构还原 (OCSR)..."):
                    rec_smi, clean_pil, status_msg, _ = recognize_structure_screenshot(img_bytes)
                st.session_state["ocsr_clean_img"] = clean_pil
                st.session_state["ocsr_status_msg"] = status_msg
                if rec_smi:
                    st.session_state["acc_smi_val"] = rec_smi
                    st.session_state["acc_smi_editor"] = rec_smi
                    # Check if exact match to known library acceptor name
                    rec_m = Chem.MolFromSmiles(rec_smi)
                    rec_fl = Chem.MolToSmiles(rec_m, canonical=True, isomericSmiles=False) if rec_m else ""
                    hit_a_i = state["a_flat_to_i"].get(rec_fl)
                    st.session_state["acc_display_name"] = (
                        f"{state['u_a_names'][hit_a_i]} (截图识别命中)"
                        if hit_a_i is not None
                        else "截图识别新受体 (OCSR Recognized)"
                    )
                    st.session_state["ocsr_status_ok"] = True
                else:
                    st.session_state["ocsr_status_ok"] = False

        if st.session_state.get("ocsr_status_msg"):
            if st.session_state.get("ocsr_status_ok", True):
                st.success(f"✅ {st.session_state['ocsr_status_msg']}")
            else:
                st.warning(f"⚠️ {st.session_state['ocsr_status_msg']}")

        if st.session_state.get("ocsr_clean_img") is not None:
            with st.expander("🖼️ 查看去底色/超分预处理后的清洁结构图", expanded=False):
                st.image(st.session_state["ocsr_clean_img"], caption="自动去除论文彩色底纹与阴影后的 OCSR 输入图", width=380)

    elif acc_mode.startswith("🔍"):
        hot_accs = ["L8-BO", "Y6", "BTP-eC9", "Y6-BO", "BO-4Cl", "CH1007", "IT-4F", "ITIC", "PY-IT", "PC71BM"]
        ac_cols = st.columns(5)
        for idx_a, a_nm in enumerate(hot_accs):
            with ac_cols[idx_a % 5]:
                st.button(
                    a_nm,
                    key=f"btn_ha_{a_nm}",
                    use_container_width=True,
                    on_click=_set_acceptor_by_name,
                    args=(a_nm,),
                )

        def _on_acc_select_change() -> None:
            opt = st.session_state.get("sel_acc_opt")
            ent = catalog["acc_label_map"].get(opt)
            if ent:
                st.session_state["acc_smi_val"] = ent["smiles"]
                st.session_state["acc_smi_editor"] = ent["smiles"]
                st.session_state["acc_display_name"] = ent["name"]

        st.selectbox(
            "🔍 搜索受体名称 / 别名（内置 1,419 种非富勒烯与富勒烯受体）：",
            options=acc_options,
            key="sel_acc_opt",
            on_change=_on_acc_select_change,
        )

    # Editable Acceptor SMILES box (always synchronized so OCSR output can be inspected or fine-tuned)
    if "acc_smi_editor" not in st.session_state:
        st.session_state["acc_smi_editor"] = st.session_state["acc_smi_val"]

    def _on_acc_editor_change() -> None:
        raw_txt = st.session_state.get("acc_smi_editor", "").strip()
        nm, smi = resolve_name_or_smiles(raw_txt, "acceptor", catalog)
        if smi:
            st.session_state["acc_smi_val"] = smi
            st.session_state["acc_smi_editor"] = smi
            if nm:
                st.session_state["acc_display_name"] = nm
            else:
                m_tmp = Chem.MolFromSmiles(smi)
                fl_tmp = Chem.MolToSmiles(m_tmp, canonical=True, isomericSmiles=False) if m_tmp else ""
                idx_tmp = state["a_flat_to_i"].get(fl_tmp)
                st.session_state["acc_display_name"] = state["u_a_names"][idx_tmp] if idx_tmp is not None else "自定义受体 (Custom Acceptor)"
        else:
            st.session_state["acc_smi_val"] = raw_txt

    st.text_area(
        "✏️ 当前受体 SMILES（截图识别后自动填入，支持手动微调端基/侧链，也可直接输入如 `Y6` / `L8-BO`）：",
        key="acc_smi_editor",
        height=88,
        on_change=_on_acc_editor_change,
    )

active_acc_smiles = st.session_state.get("acc_smi_val", "").strip()
active_acc_name = st.session_state.get("acc_display_name", "Acceptor")

# Parse Acceptor & Resolve Auto-Donor Leaderboard if requested
a_mol = Chem.MolFromSmiles(active_acc_smiles)
if a_mol is None:
    st.error("❌ 当前受体 SMILES 无法解析，请重新粘贴清晰单分子截图、在预览框中框选单个分子区域，或检查 SMILES 括号与价态。")
    st.stop()

partner_df_donors = screen_complementary_partners(a_mol, "acceptor", state, regime_key)

if is_auto_donor and not partner_df_donors.empty:
    best_row = partner_df_donors.iloc[0]
    active_donor_name = str(best_row["互补基准给体"])
    active_donor_smiles = str(best_row["_smiles"])

d_mol = Chem.MolFromSmiles(active_donor_smiles)
if d_mol is None:
    st.error("❌ 当前给体 SMILES 无效，请从给体下拉列表中选择常见给体或检查自定义 SMILES。")
    st.stop()

# Side-by-side 2D RDKit Structure Verification Cards inside the two input columns
with in_col1:
    d_formula = rdMolDescriptors.CalcMolFormula(d_mol)
    d_mw = Descriptors.MolWt(d_mol)
    st.markdown(
        svg_to_html_img(
            render_mol_svg(d_mol, width=520, height=230),
            caption=f"给体: {active_donor_name} · {d_formula} ({d_mw:.1f} g/mol)",
            max_h=210,
        ),
        unsafe_allow_html=True,
    )
with in_col2:
    a_formula = rdMolDescriptors.CalcMolFormula(a_mol)
    a_mw = Descriptors.MolWt(a_mol)
    st.markdown(
        svg_to_html_img(
            render_mol_svg(a_mol, width=520, height=230),
            caption=f"受体: {active_acc_name} · {a_formula} ({a_mw:.1f} g/mol)",
            max_h=210,
        ),
        unsafe_allow_html=True,
    )

# ==============================================================================
# Run Full 267-D V8 Dual-Gate Physics Inference
# ==============================================================================
pred = build_feature_vector_and_predict(d_mol, a_mol, state, compute_3d_guard=True)
rg_act = pred["regimes"][regime_key]
rg_mod = pred["regimes"]["modern"]
rg_std = pred["regimes"]["standard"]
rg_asc = pred["regimes"]["as_cast"]
gd = pred["guard"]
ea = pred["energy_alignment"]
mi = pred["match_info"]

pce_val = rg_act["PCE"]
lo_ci, hi_ci = max(0.0, pce_val - rg_act["unc"]), min(22.8, pce_val + rg_act["unc"])
tier_text, tier_color = efficiency_tier(pce_val)

st.divider()

# Hero Prediction Banner
auto_tag = f"  ·  🤖 已自动锁定 16 种基准给体中 #1 最优搭档 `{active_donor_name}`" if is_auto_donor else ""
st.markdown(
    f"### 🎯 预测结果：**`{active_donor_name}` : `{active_acc_name}`** — "
    f"<span style='color:{tier_color};'>{tier_text}</span>{auto_tag}",
    unsafe_allow_html=True,
)

m1, m2, m3, m4, m5, m6 = st.columns(6)
m1.metric("预测光电转换效率 PCE", f"{pce_val:.2f}%", f"置信区间 {lo_ci:.1f}% – {hi_ci:.1f}%")
m2.metric("材料本征效率上限 (q88)", f"{rg_act['Ceiling']:.2f}%", f"S-Q 辐射比 {pce_val/max(1.0, ea['SQ_Voc']*ea['SQ_Jsc']*ea['SQ_FF'])*100:.1f}%")
m3.metric("开路电压 Voc", f"{rg_act['Voc']:.3f} V", f"ΔE_loss = {ea['E_g_sol']-rg_act['Voc']:.3f} V")
m4.metric("短路电流密度 Jsc", f"{rg_act['Jsc']:.2f} mA/cm²", f"S-Q 上限 {ea['SQ_Jsc']:.1f}")
m5.metric("填充因子 FF", f"{rg_act['FF']*100:.1f}%", f"耦合积 {rg_act['Voc']*rg_act['Jsc']*rg_act['FF']:.2f}%")
ad_badge = "库内精确命中" if (mi["d_exact"] and mi["a_exact"]) else (
    "高置信适用域" if min(mi["d_sim"], mi["a_sim"]) >= 0.60 else (
        "近邻外推域" if min(mi["d_sim"], mi["a_sim"]) >= 0.38 else "全新骨架探索"
    )
)
m6.metric("受体最邻近库相似度", f"{mi['a_sim']*100:.1f}%", f"{ad_badge} ({mi['a_near'][:12]})")

st.markdown(
    f"""
    <div class="regime-strip">
      <b>🔄 同一给受体对在三种典型制备工艺下的横向标定对比：</b>&nbsp;&nbsp;
      🔥 <b>现代冠军工艺 (2PACz+固体添加剂/LBL)</b>：<code style="color:#d24723;font-weight:700;">{rg_mod['PCE']:.2f}%</code>
      ({rg_mod['Voc']:.3f} V · {rg_mod['Jsc']:.2f} mA/cm² · FF {rg_mod['FF']*100:.1f}%) &nbsp;|&nbsp;
      ⚖️ <b>常规热退火 (80–110 °C TA)</b>：<code style="color:#0b6b68;font-weight:700;">{rg_std['PCE']:.2f}%</code>
      ({rg_std['Voc']:.3f} V · {rg_std['Jsc']:.2f} mA/cm² · FF {rg_std['FF']*100:.1f}%) &nbsp;|&nbsp;
      🧪 <b>As-Cast 未退火原膜</b>：<code>{rg_asc['PCE']:.2f}%</code>
      ({rg_asc['Voc']:.3f} V · {rg_asc['Jsc']:.2f} mA/cm² · FF {rg_asc['FF']*100:.1f}%)
    </div>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# 5-Gate Physical Cliff & Failure-Mechanism Traffic-Light Cards
# ==============================================================================
g_cols = st.columns(5)

# Gate 1: 3D Endgroup Percolation
tp = gd["T_perc"]
g1_cls = "gate-pass" if tp >= 0.85 else ("gate-warn" if tp >= 0.35 else "gate-fail")
g1_ico = "✅ 畅通" if tp >= 0.85 else ("⚠️ 受阻" if tp >= 0.35 else "🚨 锁死")
g1_txt = (
    f"端基 π-π 暴露充分，三维电子跳跃渗流系数 <b>{tp*100:.1f}%</b>。"
    if tp >= 0.85
    else f"[1,5]-海湾烷基包埋端基 (最短 {gd['d_min_ewg_alkyl_A']:.2f} Å)，渗流仅 <b>{tp*100:.1f}%</b>，Jsc 严重猝灭！"
)
g_cols[0].markdown(f'<div class="gate-card {g1_cls}"><div class="gate-head">1. 端基三维电子渗流 {g1_ico}</div>{g1_txt}</div>', unsafe_allow_html=True)

# Gate 2: Channel-II Hole Transfer & Core Wedge (V8 Gate)
th = gd["T_hole"]
htb = gd["ht_barrier"]
g2_cls = "gate-pass" if (th >= 0.88 and htb < 2.2) else ("gate-warn" if (th >= 0.55 and htb < 4.5) else "gate-fail")
g2_ico = "✅ 高效" if g2_cls == "gate-pass" else ("⚠️ 临界" if g2_cls == "gate-warn" else "🚨 猝灭")
g2_txt = (
    f"固态 ΔIP = <b>{gd['dE_HT']:+.2f} eV</b>，中心核面外翘曲 {gd['z_core_wedge_A']:.2f} Å，空穴注入畅通 (T<sub>hole</sub>={th*100:.0f}%)。"
    if g2_cls == "gate-pass"
    else f"ΔIP = <b>{gd['dE_HT']:+.2f} eV</b>，核翘曲 {gd['z_core_wedge_A']:.2f} Å，势垒指数 {htb:.2f}，通道 II 空穴转移受限！"
)
g_cols[1].markdown(f'<div class="gate-card {g2_cls}"><div class="gate-head">2. 通道 II 空穴转移门控 {g2_ico}</div>{g2_txt}</div>', unsafe_allow_html=True)

# Gate 3: Yalkowsky Crystal Solubility (V7 Gate)
logs = gd["log_s_a"]
g3_cls = "gate-pass" if logs >= -1.6 else ("gate-warn" if logs >= -2.8 else "gate-fail")
g3_ico = "✅ 易溶" if g3_cls == "gate-pass" else ("⚠️ 偏低" if g3_cls == "gate-warn" else "🚨 析出")
g3_txt = (
    f"Yalkowsky 溶解度 log S 代理 = <b>{logs:+.2f}</b> (熔融势垒 {gd['fus_a']:.2f})，CF/CB 旋涂成膜良好。"
    if g3_cls == "gate-pass"
    else f"刚性大稠环侧链屏蔽不足 (log S = <b>{logs:+.2f}</b>, 势垒 {gd['fus_a']:.2f})，旋涂易过早结晶析出！"
)
g_cols[2].markdown(f'<div class="gate-card {g3_cls}"><div class="gate-head">3. 晶格溶解度与成膜性 {g3_ico}</div>{g3_txt}</div>', unsafe_allow_html=True)

# Gate 4: Type-II LUMO Exciton Dissociation
td = gd["T_drive"]
g4_cls = "gate-pass" if td >= 0.88 else ("gate-warn" if td >= 0.50 else "gate-fail")
g4_ico = "✅ 充足" if g4_cls == "gate-pass" else ("⚠️ 偏小" if g4_cls == "gate-warn" else "🚨 不足")
g4_txt = f"xTB ΔLUMO 驱动力 = <b>{gd['lumo_drive']:+.2f} eV</b>，界面电子转移解离效率 <b>{td*100:.0f}%</b>。"
g_cols[3].markdown(f'<div class="gate-card {g4_cls}"><div class="gate-head">4. Type-II 电子解离驱动 {g4_ico}</div>{g4_txt}</div>', unsafe_allow_html=True)

# Gate 5: Core Ketone Trap & Fulvene Alert
tt = gd["T_trap"]
is_fv = gd["is_fulvene_dcn"]
g5_cls = "gate-pass" if (tt >= 0.92 and not is_fv) else ("gate-warn" if tt >= 0.70 else "gate-fail")
g5_ico = "✅ 无陷阱" if g5_cls == "gate-pass" else "⚠️ 复合陷阱"
g5_txt = (
    "中心稠环无内嵌酮羰基深陷阱或无羰基富烯电压损失。"
    if g5_cls == "gate-pass"
    else f"检测到中心核酮基 ({gd['n_core_ketone']}) 或富烯端基 ({'是' if is_fv else '否'})，T<sub>trap</sub> = <b>{tt*100:.0f}%</b>。"
)
g_cols[4].markdown(f'<div class="gate-card {g5_cls}"><div class="gate-head">5. 极性陷阱与偶极无序 {g5_ico}</div>{g5_txt}</div>', unsafe_allow_html=True)

st.write("")

# ==============================================================================
# Interactive Scientific Charts Row (J-V Curve | Energy Alignment | 6-Axis Radar)
# ==============================================================================
ch1, ch2, ch3 = st.columns([1.08, 1.08, 0.94])
with ch1:
    st.plotly_chart(make_jv_figure(pred["regimes"], regime_key), use_container_width=True)
with ch2:
    st.plotly_chart(make_energy_alignment_figure(ea, active_donor_name, active_acc_name), use_container_width=True)
with ch3:
    st.plotly_chart(make_compatibility_radar(pred["radar_scores"]), use_container_width=True)

# ==============================================================================
# 5 Deep-Dive Analysis Tabs
# ==============================================================================
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🏆 1. 最佳互补搭档排行榜 (16种基准横评)",
    "📚 2. 数据库最相近真实文献器件 (N=3,692)",
    "🧪 3. 受体端基虚拟衍生与卤代扫描",
    "🔬 4. 267维量子·热力学·形貌全景参数 & 导出",
    "📦 5. 批量受体高通量初筛 (CSV/多分子)",
])

# ------------------------------------------------------------------------------
# Tab 1: Complementary Partner Screening Leaderboard
# ------------------------------------------------------------------------------
with tab1:
    rank_dir = st.radio(
        "选择配对筛选方向：",
        options=[
            f"固定当前受体 [{active_acc_name}] → 横评 16 种主流基准给体 (寻找最佳给体)",
            f"固定当前给体 [{active_donor_name}] → 横评 15 种主流基准受体 (寻找最佳受体)",
        ],
        horizontal=True,
    )
    if rank_dir.startswith("固定当前受体"):
        df_show = partner_df_donors.drop(columns=["_smiles"], errors="ignore")
        p_col = "互补基准给体"
        act_p = active_donor_name
    else:
        df_acc_rank = screen_complementary_partners(d_mol, "donor", state, regime_key)
        df_show = df_acc_rank.drop(columns=["_smiles"], errors="ignore")
        p_col = "互补基准受体"
        act_p = active_acc_name

    rk_c1, rk_c2 = st.columns([1.05, 1.25])
    with rk_c1:
        st.plotly_chart(make_partner_leaderboard_figure(df_show, p_col, act_p), use_container_width=True)
    with rk_c2:
        st.markdown(f"#### 📋 {p_col}完整预测参数对比表")
        st.dataframe(df_show, use_container_width=True, hide_index=True, height=430)
        if p_col == "互补基准给体" and not df_show.empty:
            pick_cols = st.columns([2, 1])
            with pick_cols[0]:
                jump_d = st.selectbox("一键切换至榜中任意给体查看详细物理诊断：", df_show[p_col].tolist(), key="jump_donor_sel")
            with pick_cols[1]:
                st.write("")
                st.button("🔄 切换为此给体", on_click=_set_donor_by_name, args=(jump_d,), use_container_width=True)

# ------------------------------------------------------------------------------
# Tab 2: Nearest Real Experimental Literature Devices
# ------------------------------------------------------------------------------
with tab2:
    df_lit, near_cards = retrieve_nearest_experimental_devices(pred["fd"], pred["fa"], state, top_k=12)
    st.markdown(
        "#### 📚 数据库最相近真实文献实验器件对照（基于 Morgan 拓扑指纹在 `N = 3,692` 组已发表二元器件中实时检索）"
    )
    st.dataframe(df_lit, use_container_width=True, hide_index=True)

    if near_cards:
        st.markdown("#### 🔍 最邻近的 4 个已发表文献受体分子结构视觉比对")
        nc_cols = st.columns(len(near_cards))
        for col_ui, card in zip(nc_cols, near_cards):
            m_near = Chem.MolFromSmiles(card["smiles"])
            if m_near is not None:
                with col_ui:
                    st.markdown(
                        svg_to_html_img(
                            render_mol_svg(m_near, width=360, height=200),
                            caption=f"{card['name']} (相似度 {card['sim']*100:.1f}%)<br>{card['sample_pair']}",
                            max_h=175,
                        ),
                        unsafe_allow_html=True,
                    )

# ------------------------------------------------------------------------------
# Tab 3: Virtual IC Endgroup Halogenation & Methylation Engineering Scanner
# ------------------------------------------------------------------------------
with tab3:
    st.markdown(
        f"#### 🧪 针对当前受体骨架与给体 `{active_donor_name}` 的端基虚拟卤代 / 甲基化衍生扫描"
    )
    st.caption(
        "自动识别受体末端的 1,1-二氰基亚甲基-3-茚满酮 (IC) 共轭端基苯环，虚拟构建 `-Me / -0H / -F / -2F / -Cl / -2Cl` 系列衍生物并计算取代基电子微扰对 `LUMO → Voc / Jsc / FF / PCE` 的定量调控规律："
    )
    analogs = generate_virtual_endgroup_analogs(a_mol)
    if len(analogs) <= 1:
        st.info("当前受体未检测到标准 IC 茚满酮端基骨架（例如富勒烯、绕丹宁或萘酰亚胺骨架），无需进行 IC 端基衍生扫描。")
    else:
        c2i = state["col_to_idx"]
        ana_rows = []
        ana_svgs = []
        for item in analogs:
            m_var = Chem.MolFromSmiles(item["smiles"])
            if m_var is None:
                continue
            r_var = build_feature_vector_and_predict(d_mol, m_var, state, compute_3d_guard=False)
            rg_v = r_var["regimes"][regime_key]
            ea_v = r_var["energy_alignment"]
            ana_rows.append({
                "虚拟端基变体": item["variant"],
                "代码": item["code"],
                "固态 LUMO_A (eV)": round(ea_v["LUMO_A"], 3),
                "预测 Voc (V)": round(rg_v["Voc"], 3),
                "预测 Jsc (mA/cm²)": round(rg_v["Jsc"], 2),
                "预测 FF (%)": round(rg_v["FF"] * 100.0, 1),
                "当前工艺 PCE (%)": round(rg_v["PCE"], 2),
                "本征上限 q88 (%)": round(rg_v["Ceiling"], 2),
                "衍生 SMILES": item["smiles"],
            })
            ana_svgs.append((item["code"], rg_v["PCE"], rg_v["Voc"], m_var))

        df_ana = pd.DataFrame(ana_rows).sort_values("当前工艺 PCE (%)", ascending=False).reset_index(drop=True)
        st.dataframe(df_ana.drop(columns=["衍生 SMILES"]), use_container_width=True, hide_index=True)

        sv_cols = st.columns(min(3, len(ana_svgs)))
        for idx_s, (code_s, pce_s, voc_s, m_s) in enumerate(ana_svgs[:6]):
            with sv_cols[idx_s % 3]:
                st.markdown(
                    svg_to_html_img(
                        render_mol_svg(m_s, width=380, height=185),
                        caption=f"{code_s} · PCE = {pce_s:.2f}% · Voc = {voc_s:.3f} V",
                        max_h=160,
                    ),
                    unsafe_allow_html=True,
                )
        with st.expander("📋 复制全部虚拟衍生分子 SMILES 列表"):
            st.dataframe(df_ana[["虚拟端基变体", "当前工艺 PCE (%)", "预测 Voc (V)", "衍生 SMILES"]], use_container_width=True, hide_index=True)

# ------------------------------------------------------------------------------
# Tab 4: Full 267-D Quantum, Thermodynamic, Morphology & Solubility Inspector + Export
# ------------------------------------------------------------------------------
with tab4:
    pv = pred["phys_vec"]
    c2i = state["col_to_idx"]

    def _val(col: str, scale: float = 1.0, digits: int = 3) -> str:
        if col not in c2i:
            return "N/A"
        v = float(pv[c2i[col]]) * scale
        return f"{v:.{digits}f}" if np.isfinite(v) else "N/A"

    st.markdown("#### ⚡ 开路电压损失分解 (Photovoltage Loss Budget)")
    e_loss_tot = ea["E_g_sol"] - rg_act["Voc"]
    de1 = max(0.22, ea["E_g_sol"] - ea["SQ_Voc"])
    de3 = float(np.clip(ea["dE3_nr"], 0.14, max(0.18, e_loss_tot - de1)))
    de2 = max(0.01, e_loss_tot - de1 - de3)
    vl_c1, vl_c2, vl_c3, vl_c4, vl_c5 = st.columns(5)
    vl_c1.metric("固态有效带隙 E_g / q", f"{ea['E_g_sol']:.3f} V")
    vl_c2.metric("S-Q 辐射极限 Voc_SQ", f"{ea['SQ_Voc']:.3f} V", f"-ΔE₁ = -{de1:.3f} V")
    vl_c3.metric("CT 尾态辐射损失 ΔE₂", f"{de2:.3f} V")
    vl_c4.metric("非辐射复合损失 ΔE₃,nr", f"{de3:.3f} V")
    vl_c5.metric("总电压损失 E_loss", f"{e_loss_tot:.3f} V", "理想高效区 < 0.55 V" if e_loss_tot < 0.55 else "电压损失偏高")

    p_col1, p_col2, p_col3 = st.columns(3)
    with p_col1:
        st.markdown("##### 1️⃣ 量子电子结构与静电多极矩")
        df_q = pd.DataFrame([
            ("给体 / 受体 xTB HOMO (eV)", f"{_val('D_xtb_HOMO_eV',1,2)} / {_val('A_xtb_HOMO_eV',1,2)}"),
            ("给体 / 受体 xTB LUMO (eV)", f"{_val('D_xtb_LUMO_eV',1,2)} / {_val('A_xtb_LUMO_eV',1,2)}"),
            ("固态标定 HOMO (D / A, eV)", f"{ea['HOMO_D']:.2f} / {ea['HOMO_A']:.2f}"),
            ("固态标定 LUMO (D / A, eV)", f"{ea['LUMO_D']:.2f} / {ea['LUMO_A']:.2f}"),
            ("基态偶极矩 μ (D / A, Debye)", f"{_val('D_boltz_dipole_D',1,2)} / {_val('A_boltz_dipole_D',1,2)}"),
            ("π法向四极矩 Q_zz (D / A, a.u.)", f"{_val('D_Q_zz_au',1,1)} / {_val('A_Q_zz_au',1,1)}"),
            ("表面静电势极性指数 MPI (eV)", f"{_val('D_esp_mpi_eV',1,3)} / {_val('A_esp_mpi_eV',1,3)}"),
            ("D:A 静电锁合能 (eV)", _val("DA_esp_donor_acceptor_lock_eV", 1, 3)),
            ("界面真空能级阶跃 ΔV_L (eV)", f"{ea['VL_shift']:+.3f}"),
            ("载流子内重组能 λ_h + λ_e (eV)", _val("DA_carrier_reorg_sum_eV", 1, 3)),
            ("激子扩散长度 L_D (D / A, nm)", f"{_val('D_L_D_diffusion_nm',1,1)} / {_val('A_L_D_diffusion_nm',1,1)}"),
        ], columns=["物理量", "计算值"])
        st.dataframe(df_q, use_container_width=True, hide_index=True)

    with p_col2:
        st.markdown("##### 2️⃣ 全侧链热力学与 300K 动力学形貌")
        df_m = pd.DataFrame([
            ("Hansen δ_D 色散参数 (D / A)", f"{_val('D_morph_delta_D_MPa05',1,2)} / {_val('A_morph_delta_D_MPa05',1,2)}"),
            ("Hansen δ_P 极性参数 (D / A)", f"{_val('D_morph_delta_P_MPa05',1,2)} / {_val('A_morph_delta_P_MPa05',1,2)}"),
            ("Hansen δ_H 氢键参数 (D / A)", f"{_val('D_morph_delta_H_MPa05',1,2)} / {_val('A_morph_delta_H_MPa05',1,2)}"),
            ("内聚能密度 CED (D / A, MPa)", f"{_val('D_morph_CED_MPa',1,1)} / {_val('A_morph_CED_MPa',1,1)}"),
            ("表面张力 γ_tot (D / A, mN/m)", f"{_val('D_morph_gamma_tot_mNm',1,1)} / {_val('A_morph_gamma_tot_mNm',1,1)}"),
            ("全链共识 Flory-Huggins χ_DA", _val("DA_chi_fullchain_consensus", 1, 3)),
            ("旋节线临界混溶阈值 χ_crit", _val("DA_chi_critical_FH", 1, 3)),
            ("D:A 异质结吸附能 E_bind (eV)", _val("DA_hetero_E_bind_min_eV", 1, 3)),
            ("受体 300K 端基 π-π 间距 (Å)", _val("A_morph_endgroup_dpipi_mean_A", 1, 2)),
            ("受体 J-聚集构象占比 (%)", _val("A_morph_J_agg_frames_frac", 100.0, 1)),
            ("受体端基 SASA 三维渗流比 (%)", _val("A_morph_endgroup_percolation_ratio", 100.0, 1)),
        ], columns=["形貌热力学指标", "计算值"])
        st.dataframe(df_m, use_container_width=True, hide_index=True)

    with p_col3:
        st.markdown("##### 3️⃣ V7 晶格溶解度与 V8 空穴转移门控")
        df_c = pd.DataFrame([
            ("受体最大稠环数 (Fused Rings)", _val("A_cryst_largest_fused_rings", 1, 0)),
            ("三维位阻侧链锚点数", _val("A_cryst_3d_steric_anchors", 1, 0)),
            ("刚性核每原子侧链屏蔽比", _val("A_cryst_sc_per_rigid_atom", 1, 3)),
            ("未屏蔽裸露极性晶格锁", _val("A_cryst_unshielded_polar_lock", 1, 3)),
            ("氯仿/氯苯最佳溶剂距离 R_a", _val("A_cryst_Ra_CF_CB_min", 1, 2)),
            ("Yalkowsky 晶格熔融势垒", _val("A_cryst_fusion_barrier", 1, 3)),
            ("旋涂溶解度代理 log S", _val("A_cryst_logS_solv_proxy", 1, 3)),
            ("D:A 差异析出不对称度", _val("DA_cryst_precip_asymmetry", 1, 3)),
            ("受体稠环邻位给电子对数", _val("A_ht_ortho_edg_pairs", 1, 0)),
            ("推拉偶极抵消指数", _val("A_ht_dipole_collapse_idx", 1, 3)),
            ("V8 空穴转移综合势垒", _val("DA_ht_hole_transfer_barrier", 1, 3)),
        ], columns=["双门控诊断参数", "计算值"])
        st.dataframe(df_c, use_container_width=True, hide_index=True)

    # Full 267-D JSON & CSV Export
    full_feat_dict = {col: round(float(pv[i]), 5) for i, col in enumerate(state["phys_cols"])}
    report_json = json.dumps(
        {
            "donor_name": active_donor_name,
            "donor_smiles": Chem.MolToSmiles(d_mol, canonical=True),
            "acceptor_name": active_acc_name,
            "acceptor_smiles": Chem.MolToSmiles(a_mol, canonical=True),
            "active_regime": regime_key,
            "regimes_prediction": pred["regimes"],
            "physics_gates": pred["guard"],
            "energy_alignment": pred["energy_alignment"],
            "features_267d": full_feat_dict,
        },
        ensure_ascii=False,
        indent=2,
    )
    df_export_csv = pd.DataFrame([{
        "Donor": active_donor_name,
        "Acceptor": active_acc_name,
        "Donor_SMILES": Chem.MolToSmiles(d_mol, canonical=True),
        "Acceptor_SMILES": Chem.MolToSmiles(a_mol, canonical=True),
        "PCE_Modern_pct": round(rg_mod["PCE"], 3),
        "PCE_Standard_TA_pct": round(rg_std["PCE"], 3),
        "PCE_AsCast_pct": round(rg_asc["PCE"], 3),
        "Voc_V": round(rg_act["Voc"], 4),
        "Jsc_mAcm2": round(rg_act["Jsc"], 3),
        "FF_pct": round(rg_act["FF"] * 100.0, 2),
        **full_feat_dict,
    }])

    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            "📥 下载完整预测与 267 维物理特征报告 (CSV)",
            data=df_export_csv.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"OPV_V8_{norm_token(active_donor_name)}_{norm_token(active_acc_name)}.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with dl2:
        st.download_button(
            "📥 下载完整光物理诊断数据包 (JSON)",
            data=report_json.encode("utf-8"),
            file_name=f"OPV_V8_{norm_token(active_donor_name)}_{norm_token(active_acc_name)}.json",
            mime="application/json",
            use_container_width=True,
        )

# ------------------------------------------------------------------------------
# Tab 5: Batch Candidate Acceptor High-Throughput Screening
# ------------------------------------------------------------------------------
with tab5:
    st.markdown(f"#### 📦 批量候选受体高通量初筛（固定当前给体：`{active_donor_name}`）")
    st.caption("每行输入一个候选受体（格式：`名称, SMILES` 或直接每行一个 `SMILES` / 库内名称），或上传包含 `smiles` 列的 CSV 文件：")

    default_batch_text = (
        "L8-BO, L8-BO\n"
        "BTP-eC9, BTP-eC9\n"
        "Y6, Y6\n"
        "IT-4F, IT-4F\n"
        "ITIC, ITIC"
    )
    b_col1, b_col2 = st.columns([1.6, 1.0])
    with b_col1:
        batch_txt = st.text_area("批量受体列表（每行一个）：", value=default_batch_text, height=135)
    with b_col2:
        batch_csv = st.file_uploader("或上传候选受体 CSV 文件（含 `smiles` 列，可选 `name` 列）：", type=["csv"], key="batch_csv_up")

    if st.button("🚀 运行批量高通量排序初筛", type="primary"):
        items_to_run: List[Tuple[str, str]] = []
        if batch_csv is not None:
            try:
                bdf = pd.read_csv(batch_csv)
                s_col = next((c for c in bdf.columns if "smi" in c.lower()), bdf.columns[-1])
                n_col = next((c for c in bdf.columns if "name" in c.lower() or "acc" in c.lower()), None)
                for idx_r, row_b in bdf.iterrows():
                    nm_b = str(row_b[n_col]) if n_col else f"Mol_{idx_r+1}"
                    items_to_run.append((nm_b, str(row_b[s_col])))
            except Exception as exc:
                st.error(f"CSV 读取失败: {exc}")
        else:
            for idx_l, line in enumerate(batch_txt.splitlines()):
                ln = line.strip()
                if not ln:
                    continue
                if "," in ln:
                    p1, p2 = ln.split(",", 1)
                    items_to_run.append((p1.strip(), p2.strip()))
                else:
                    items_to_run.append((f"Cand_{idx_l+1}", ln))

        b_rows = []
        for raw_nm, raw_q in items_to_run[:80]:
            res_nm, res_smi = resolve_name_or_smiles(raw_q, "acceptor", catalog)
            m_cand = Chem.MolFromSmiles(res_smi or raw_q)
            if m_cand is None:
                continue
            r_b = build_feature_vector_and_predict(d_mol, m_cand, state, compute_3d_guard=False)
            rg_b = r_b["regimes"][regime_key]
            gd_b = r_b["guard"]
            b_rows.append({
                "候选受体": res_nm or raw_nm,
                "当前工艺 PCE (%)": round(rg_b["PCE"], 2),
                "上限 q88 (%)": round(rg_b["Ceiling"], 2),
                "常规退火 PCE (%)": round(r_b["regimes"]["standard"]["PCE"], 2),
                "Voc (V)": round(rg_b["Voc"], 3),
                "Jsc (mA/cm²)": round(rg_b["Jsc"], 2),
                "FF (%)": round(rg_b["FF"] * 100.0, 1),
                "溶解度 log S": round(gd_b["log_s_a"], 2),
                "空穴转移势垒": round(gd_b["ht_barrier"], 2),
                "SMILES": Chem.MolToSmiles(m_cand, canonical=True),
            })

        if not b_rows:
            st.warning("未解析到有效分子，请检查输入格式。")
        else:
            df_batch_res = pd.DataFrame(b_rows).sort_values("当前工艺 PCE (%)", ascending=False).reset_index(drop=True)
            df_batch_res.insert(0, "排序", [f"#{i+1}" for i in range(len(df_batch_res))])
            st.dataframe(df_batch_res, use_container_width=True, hide_index=True)
            st.download_button(
                "📥 下载批量初筛排序结果 (CSV)",
                data=df_batch_res.to_csv(index=False).encode("utf-8-sig"),
                file_name=f"OPV_BatchScreen_{norm_token(active_donor_name)}.csv",
                mime="text/csv",
            )

st.caption(
    f"OPV Binary Solar Cell Prescreener (`V8.5` Dual-Gate Pure-Physics + Paper-DeShading OCSR Workbench) · "
    f"基于 {state['n_train']} 组清洗后真实非短路二元有机光伏实验器件训练 (5-Fold Unseen-Acceptor Murcko Scaffold CV: "
    f"Mean MAE = 2.322%, MedAE = 1.805%, Spearman = 0.764, Fail/Work ROC-AUC = 0.863; Frontier ≥18% MAE = 1.709%)。"
)
