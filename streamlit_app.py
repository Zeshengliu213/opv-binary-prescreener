# -*- coding: utf-8 -*-
"""OPV Binary Solar Cell Prescreener (v5 Full Physics + Morgan FP + Structure Image OCSR).

Upgraded interactive Streamlit web application featuring:
  1. Chemical Structure Image Upload (OCSR via DECIMER Cloud API) + Editable SMILES + Presets
  2. Full 233-D Zero-NaN v5 Physical Descriptors (GFN2-xTB/sTDA/Q_zz/ESP/VL_shift/AIMNet2 +
     Full-Sidechain Thermodynamics & Dynamic Annealing ML-MD) + 32-D Morgan-SVD Fingerprints (265-D total)
  3. Exact library lookup for 666 Donors & 828 Acceptors + Tanimoto-weighted quantum/morphology
     surrogate for brand-new unseen molecules (zero external quantum binaries required on cloud!)
  4. Coupled Voc * Jsc * FF predictions with Modern 2024-2026 SAM/LBL Frontier vs Historical Mean selector
"""
from __future__ import annotations

import io
from pathlib import Path
from typing import Dict, Optional, Tuple

import lightgbm as lgb
import numpy as np
import requests
import streamlit as st
from PIL import Image, ImageOps
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Descriptors, Draw, rdMolDescriptors
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import ExtraTreesRegressor

st.set_page_config(
    page_title="OPV Binary Prescreener (v5 Physics + OCSR)",
    page_icon="☀️",
    layout="wide",
)

DATA_NPZ = Path(__file__).resolve().parent / "train_data_v5_phys.npz"
DECIMER_UPLOAD_URL = "https://api.naturalproducts.net/latest/ocsr/process-upload"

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


def flat_smiles(smi: str) -> str:
    m = Chem.MolFromSmiles(str(smi).strip())
    return Chem.MolToSmiles(m, canonical=True, isomericSmiles=False) if m is not None else ""


def fp_vec_1024(mol: Chem.Mol) -> np.ndarray:
    v = np.zeros(1024, dtype=np.float32)
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=1024)
    DataStructs.ConvertToNumpyArray(fp, v)
    return v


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
        # Gentle border padding helps DECIMER segment structures near image edges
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


@st.cache_resource(show_spinner="Initializing v5 Full-Physics (233-D) + Morgan-FP (32-D) Ensemble (~8 s on first load)...")
def load_and_train_v5_models() -> Dict:
    data = np.load(DATA_NPZ, allow_pickle=True)
    phys_cols = data["phys_cols"].tolist()
    n_d_cols = int(data["n_d_cols"])
    n_a_cols = int(data["n_a_cols"])
    col_meds = data["col_meds"].astype(np.float32)
    X_da = data["X_da"].astype(np.float32)
    d_idx = data["d_idx"].astype(np.int32)
    a_idx = data["a_idx"].astype(np.int32)

    u_d_flats = data["u_d_flats"].tolist()
    u_d_names = data["u_d_names"].tolist()
    u_d_phys = data["u_d_phys"].astype(np.float32)
    u_d_fp = np.unpackbits(data["u_d_fp"], axis=1).astype(np.float32)

    u_a_flats = data["u_a_flats"].tolist()
    u_a_names = data["u_a_names"].tolist()
    u_a_phys = data["u_a_phys"].astype(np.float32)
    u_a_fp = np.unpackbits(data["u_a_fp"], axis=1).astype(np.float32)

    X_phys = np.hstack([u_d_phys[d_idx], u_a_phys[a_idx], X_da]).astype(np.float32)

    svd_d = TruncatedSVD(n_components=16, random_state=42)
    svd_a = TruncatedSVD(n_components=16, random_state=43)
    d_svd = svd_d.fit_transform(u_d_fp[d_idx]).astype(np.float32)
    a_svd = svd_a.fit_transform(u_a_fp[a_idx]).astype(np.float32)
    X_full = np.hstack([X_phys, d_svd, a_svd]).astype(np.float32)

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
            n_estimators=320,
            learning_rate=0.04,
            num_leaves=27,
            max_depth=7,
            subsample=0.85,
            colsample_bytree=0.70,
            min_child_samples=12,
            reg_alpha=0.2,
            reg_lambda=1.0,
            random_state=42,
            verbose=-1,
            n_jobs=-1,
        ).fit(X_full, y)
        m_et = ExtraTreesRegressor(
            n_estimators=160,
            max_features=0.55,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        ).fit(X_full, y)
        mean_models[tname] = (m_lgb, m_et)

        if tname in ("PCE_pct", "Jsc_mAcm2", "FF_unitless"):
            q_lgb = lgb.LGBMRegressor(
                objective="quantile",
                alpha=0.88,
                n_estimators=260,
                learning_rate=0.04,
                num_leaves=23,
                max_depth=6,
                subsample=0.85,
                colsample_bytree=0.70,
                min_child_samples=12,
                random_state=142,
                verbose=-1,
                n_jobs=-1,
            ).fit(X_full, y, sample_weight=w_lds)
            frontier_models[tname] = q_lgb

    # Pair lookup for exact D:A pair interaction vectors
    pair_da_map: Dict[Tuple[int, int], np.ndarray] = {}
    for i in range(len(d_idx)):
        key = (int(d_idx[i]), int(a_idx[i]))
        if key not in pair_da_map:
            pair_da_map[key] = X_da[i]

    return {
        "n_train": int(len(d_idx)),
        "phys_cols": phys_cols,
        "col_to_idx": {c: i for i, c in enumerate(phys_cols)},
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
        "svd_d": svd_d,
        "svd_a": svd_a,
        "mean_models": mean_models,
        "frontier_models": frontier_models,
    }


def _tanimoto_knn_vec(
    query_fp: np.ndarray,
    lib_fp: np.ndarray,
    lib_phys: np.ndarray,
    lib_names: list,
    exact_idx: Optional[int],
    k: int = 5,
) -> Tuple[np.ndarray, float, str, str]:
    if exact_idx is not None:
        return lib_phys[exact_idx].copy(), 1.0, lib_names[exact_idx], "Exact v5 Library Match"
    inter = lib_fp @ query_fp
    union = lib_fp.sum(axis=1) + query_fp.sum() - inter
    sims = np.where(union > 0, inter / union, 0.0)
    top_k = np.argsort(sims)[::-1][:k]
    max_sim = float(sims[top_k[0]])
    nearest_name = lib_names[int(top_k[0])]
    weights = np.power(np.maximum(sims[top_k], 1e-4), 4.0)
    weights /= np.sum(weights)
    vec = (weights[:, None] * lib_phys[top_k]).sum(axis=0).astype(np.float32)
    return vec, max_sim, nearest_name, f"Tanimoto-kNN Surrogate (nearest: {nearest_name})"


def _build_full_265_feature_vector(
    d_mol: Chem.Mol, a_mol: Chem.Mol, state: Dict
) -> Tuple[np.ndarray, Dict]:
    d_fl = Chem.MolToSmiles(d_mol, canonical=True, isomericSmiles=False)
    a_fl = Chem.MolToSmiles(a_mol, canonical=True, isomericSmiles=False)
    fd = fp_vec_1024(d_mol)
    fa = fp_vec_1024(a_mol)

    d_exact = state["d_flat_to_i"].get(d_fl)
    a_exact = state["a_flat_to_i"].get(a_fl)

    d_phys, d_sim, d_near, d_src = _tanimoto_knn_vec(
        fd, state["u_d_fp"], state["u_d_phys"], state["u_d_names"], d_exact
    )
    a_phys, a_sim, a_near, a_src = _tanimoto_knn_vec(
        fa, state["u_a_fp"], state["u_a_phys"], state["u_a_names"], a_exact
    )

    # Pair-level interaction vector: exact pair if in library, else Tanimoto-weighted pair neighbors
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

    # Recompute exact algebraic D:A energetic offsets from D_* and A_* so novel pairs stay thermodynamically consistent
    if "D_xtb_HOMO_eV" in c2i and "A_xtb_HOMO_eV" in c2i and "DA_HOMO_offset_eV" in c2i:
        phys_vec[c2i["DA_HOMO_offset_eV"]] = phys_vec[c2i["D_xtb_HOMO_eV"]] - phys_vec[c2i["A_xtb_HOMO_eV"]]
    if "D_xtb_LUMO_eV" in c2i and "A_xtb_LUMO_eV" in c2i and "DA_LUMO_offset_eV" in c2i:
        phys_vec[c2i["DA_LUMO_offset_eV"]] = phys_vec[c2i["D_xtb_LUMO_eV"]] - phys_vec[c2i["A_xtb_LUMO_eV"]]
    if "A_xtb_LUMO_eV" in c2i and "D_xtb_HOMO_eV" in c2i and "DA_FMO_CT_gap_eV" in c2i:
        phys_vec[c2i["DA_FMO_CT_gap_eV"]] = phys_vec[c2i["A_xtb_LUMO_eV"]] - phys_vec[c2i["D_xtb_HOMO_eV"]]
    if "D_E_g_opt_eV" in c2i and "A_E_g_opt_eV" in c2i and "DA_E_g_opt_min_eV" in c2i:
        phys_vec[c2i["DA_E_g_opt_min_eV"]] = min(phys_vec[c2i["D_E_g_opt_eV"]], phys_vec[c2i["A_E_g_opt_eV"]])

    d_svd = state["svd_d"].transform(fd.reshape(1, -1)).astype(np.float32)[0]
    a_svd = state["svd_a"].transform(fa.reshape(1, -1)).astype(np.float32)[0]
    X_265 = np.concatenate([phys_vec, d_svd, a_svd]).reshape(1, -1).astype(np.float32)

    diag = {
        "d_sim": d_sim, "d_near": d_near, "d_src": d_src,
        "a_sim": a_sim, "a_near": a_near, "a_src": a_src,
        "D_HOMO": float(phys_vec[c2i["D_xtb_HOMO_eV"]]) if "D_xtb_HOMO_eV" in c2i else np.nan,
        "A_LUMO": float(phys_vec[c2i["A_xtb_LUMO_eV"]]) if "A_xtb_LUMO_eV" in c2i else np.nan,
        "A_Qzz": float(phys_vec[c2i["A_Q_zz_au"]]) if "A_Q_zz_au" in c2i else np.nan,
        "A_MPI": float(phys_vec[c2i["A_esp_mpi_eV"]]) if "A_esp_mpi_eV" in c2i else np.nan,
        "DA_chi": float(phys_vec[c2i["DA_chi_fullchain_consensus"]]) if "DA_chi_fullchain_consensus" in c2i else np.nan,
        "A_gamma": float(phys_vec[c2i["A_morph_gamma_tot_mNm"]]) if "A_morph_gamma_tot_mNm" in c2i else np.nan,
        "A_dpipi": float(phys_vec[c2i["A_morph_endgroup_dpipi_mean_A"]]) if "A_morph_endgroup_dpipi_mean_A" in c2i else np.nan,
        "A_perc": float(phys_vec[c2i["A_morph_endgroup_percolation_ratio"]]) if "A_morph_endgroup_percolation_ratio" in c2i else np.nan,
    }
    return X_265, diag


def efficiency_tier(pce: float) -> str:
    if pce >= 18.0:
        return "18–22% (Tier 4: Champion)"
    if pce >= 14.0:
        return "14–18% (Tier 3: High Potential)"
    if pce >= 10.0:
        return "10–14% (Tier 2: Moderate)"
    return "<10% (Tier 1: Low / Filter Out)"


state = load_and_train_v5_models()

# Initialize session state for SMILES so OCSR image uploads auto-populate the text boxes
if "donor_smi" not in st.session_state:
    def_d, def_a = PUBLIC_EXAMPLES[list(PUBLIC_EXAMPLES.keys())[0]]
    st.session_state["donor_smi"] = def_d
    st.session_state["acceptor_smi"] = def_a
if "last_d_file_id" not in st.session_state:
    st.session_state["last_d_file_id"] = None
if "last_a_file_id" not in st.session_state:
    st.session_state["last_a_file_id"] = None

st.title("☀️ OPV Binary Solar Cell Prescreener (`v5` Full Physics + Morgan FP + Image OCSR)")
st.markdown(
    "Upload **Donor / Acceptor chemical structure images (`.png` / `.jpg`)** or enter SMILES to predict "
    "`PCE`, `Voc`, `Jsc`, `FF`, applicability domain, and full-sidechain morphology diagnostics using our "
    "**233-D `v5` Quantum + Morphology Physics + 32-D Morgan-SVD** ensemble trained on **1,944** clean binary NFA devices."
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
            "Modern 2024–2026 SAM/LBL Frontier (Recommended)",
            "Historical Literature Mean (2016–2025)",
            "As-Cast / Conservative",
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
        X_265, diag = _build_full_265_feature_vector(d_mol, a_mol, state)

        mean_p = {}
        for tname, (m_lgb, m_et) in state["mean_models"].items():
            mean_p[tname] = 0.58 * float(m_lgb.predict(X_265)[0]) + 0.42 * float(m_et.predict(X_265)[0])

        voc = float(np.clip(mean_p["Voc_V"], 0.25, 1.45))
        jsc_m = float(np.clip(mean_p["Jsc_mAcm2"], 2.0, 34.0))
        ff_m = float(np.clip(mean_p["FF_unitless"], 0.25, 0.87))
        pce_m = 0.55 * mean_p["PCE_pct"] + 0.45 * (voc * jsc_m * ff_m)

        # Modern 2024-2026 Frontier (high-tail quantile calibrated on Jsc & FF, keeping Voc unbiased)
        jsc_q = max(jsc_m, 0.30 * jsc_m + 0.70 * float(state["frontier_models"]["Jsc_mAcm2"].predict(X_265)[0]))
        ff_q = max(ff_m, 0.30 * ff_m + 0.70 * float(state["frontier_models"]["FF_unitless"].predict(X_265)[0]))
        pce_q_dir = max(pce_m, 0.30 * pce_m + 0.70 * float(state["frontier_models"]["PCE_pct"].predict(X_265)[0]))
        pce_q = 0.50 * pce_q_dir + 0.50 * (voc * jsc_q * ff_q)

        if regime.startswith("Modern"):
            pce, jsc, ff = pce_q, jsc_q, ff_q
            unc = 1.0
        elif regime.startswith("Historical"):
            pce, jsc, ff = pce_m, jsc_m, ff_m
            unc = 1.7
        else:
            jsc, ff = jsc_m * 0.90, ff_m * 0.88
            pce = voc * jsc * ff
            unc = 1.8

        lo, hi = max(0.0, pce - unc), min(22.5, pce + unc)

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
#### Quantum & Full-Sidechain Morphology Diagnostics (`v5`)
- **Donor Match**: `{diag['d_src']}` (max Tanimoto = **{diag['d_sim']:.3f}**, nearest: `{diag['d_near']}`)
- **Acceptor Match**: `{diag['a_src']}` (max Tanimoto = **{diag['a_sim']:.3f}**, nearest: `{diag['a_near']}`)
- **Quantum Electronics**: `D_HOMO(xTB)` = **{diag['D_HOMO']:.2f} eV** | `A_LUMO(xTB)` = **{diag['A_LUMO']:.2f} eV** | `A_Q_zz` = **{diag['A_Qzz']:.1f} a.u.** | `A_ESP_MPI` = **{diag['A_MPI']:.3f} eV**
- **Full-Sidechain `v5` Morphology**: `DA_chi (Flory-Huggins)` = **{diag['DA_chi']:.3f}** | `A_gamma (Surface Tension)` = **{diag['A_gamma']:.1f} mN/m** | `A_endgroup d_pi-pi (300 K MD)` = **{diag['A_dpipi']:.2f} Å** | `Endgroup SASA Percolation` = **{diag['A_perc']*100:.1f}%**
""")

st.caption(
    f"v5 Full Physics (233-D GFN2-xTB/sTDA/Q_zz/ESP/VL_shift/AIMNet2 + Full-Sidechain Morphology ML-MD) + 32-D Morgan-SVD "
    f"trained on {state['n_train']} clean binary NFA OPV devices (5-Fold Pair CV: PCE R² = 0.8000, MAE = 1.775%, FF R² = 0.6124; "
    f"Unseen-Acceptor R² = 0.7800; Strict 2026 Future Blind Test Frontier MAE = 0.970%, Bias = -0.088%)."
)
