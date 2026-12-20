# -*- coding: utf-8 -*-
"""Interactive Open-Source Streamlit Web Tool for Binary OPV Prescreening (v4).

Uses a tiny, version-proof NumPy archive (train_data.npz) and fits the
lightweight LightGBM + ExtraTrees ensemble once at startup via @st.cache_resource,
avoiding Python / scikit-learn pickle incompatibilities across cloud runtimes.

Public build contains ONLY published literature reference molecules (no unpublished structures).
"""
from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np
import streamlit as st
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Descriptors, Draw, rdMolDescriptors
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import ExtraTreesRegressor

st.set_page_config(
    page_title="OPV Binary Prescreener (v4)",
    page_icon="☀️",
    layout="wide",
)

DATA_NPZ = Path(__file__).resolve().parent / "train_data.npz"
PATT_CYANO = Chem.MolFromSmarts("C#N")
PATT_CARB = Chem.MolFromSmarts("C=O")

# Published literature reference examples ONLY (no unpublished molecules)
PUBLIC_EXAMPLES = {
    "PM6:Y6 (Benchmark NFA)": (
        "CCCCC(CC)Cc1sc(-c2c3cc(-c4ccc(-c5sc(-c6cccs6)c6c5C(=O)c5c(CC(CC)CCCC)sc"
        "(CC(CC)CCCC)c5C6=O)s4)sc3c(-c3cc(F)c(CC(CC)CCCC)s3)c3ccsc23)cc1F",
        "CCCCCCCCCCCc1c(/C=C2\\C(=O)c3cc(F)c(F)cc3C2=C(C#N)C#N)sc2c1sc1c3c4nsnc4c4c5sc6c"
        "(CCCCCCCCCCC)c(/C=C7\\C(=O)c8cc(F)c(F)cc8C7=C(C#N)C#N)sc6c5n(CC(CC)CCCC)c4c3n(CC(CC)CCCC)c21",
    ),
    "PM6:L8-BO (High-Efficiency NFA)": (
        "CCCCC(CC)Cc1sc(-c2c3cc(-c4ccc(-c5sc(-c6cccs6)c6c5C(=O)c5c(CC(CC)CCCC)sc"
        "(CC(CC)CCCC)c5C6=O)s4)sc3c(-c3cc(F)c(CC(CC)CCCC)s3)c3ccsc23)cc1F",
        "CCCCCCC(CCCC)Cc1c(/C=C2\\C(=O)c3cc(F)c(F)cc3C2=C(C#N)C#N)sc2c1sc1c3c4nsnc4c4c5sc6c"
        "(CC(CCCC)CCCCCC)c(/C=C7\\C(=O)c8cc(F)c(F)cc8C7=C(C#N)C#N)sc6c5n(CC(CC)CCCC)c4c3n(CC(CC)CCCC)c21",
    ),
}


def pair_rk_matrix(dv: np.ndarray, av: np.ndarray) -> np.ndarray:
    da = np.column_stack([
        np.abs(dv[:, 2] - av[:, 2]),
        np.abs(dv[:, 5] - av[:, 5]),
        dv[:, 11] + av[:, 11],
        np.abs(dv[:, 16] - av[:, 16]),
        dv[:, 3] / np.maximum(1e-6, av[:, 3]),
        dv[:, 0] + av[:, 0],
        dv[:, 19] + av[:, 19],
        dv[:, 13] + av[:, 13],
        dv[:, 14] + av[:, 14],
    ]).astype(np.float32)
    return np.hstack([dv, av, da])


@st.cache_resource(show_spinner="Initializing OPV v4 prescreening ensemble (~5 s on first load)...")
def load_and_train_models():
    data = np.load(DATA_NPZ, allow_pickle=True)
    d_rk = data["d_rk"]
    a_rk = data["a_rk"]
    d_fp_u = np.unpackbits(data["d_fp_packed"], axis=1).astype(np.float32)
    a_fp_u = np.unpackbits(data["a_fp_packed"], axis=1).astype(np.float32)
    d_idx = data["d_idx"]
    a_idx = data["a_idx"]
    acc_names = data["acc_names"].tolist()

    X_rk = pair_rk_matrix(d_rk[d_idx], a_rk[a_idx])
    svd_d = TruncatedSVD(n_components=32, random_state=42)
    svd_a = TruncatedSVD(n_components=32, random_state=42)
    d_svd = svd_d.fit_transform(d_fp_u[d_idx]).astype(np.float32)
    a_svd = svd_a.fit_transform(a_fp_u[a_idx]).astype(np.float32)
    X_full = np.hstack([X_rk, d_svd, a_svd]).astype(np.float32)

    targets = {
        "PCE_pct": data["y_pce"],
        "Voc_V": data["y_voc"],
        "Jsc_mAcm2": data["y_jsc"],
        "FF_unitless": data["y_ff"],
    }
    models = {}
    for tname, y in targets.items():
        m_lgb = lgb.LGBMRegressor(
            n_estimators=420,
            learning_rate=0.04,
            num_leaves=31,
            subsample=0.85,
            colsample_bytree=0.75,
            min_child_samples=15,
            reg_alpha=0.2,
            reg_lambda=1.0,
            random_state=42,
            verbose=-1,
            n_jobs=-1,
        )
        m_et = ExtraTreesRegressor(
            n_estimators=180,
            max_features=0.55,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )
        m_lgb.fit(X_full, y)
        m_et.fit(X_full, y)
        models[tname] = (m_lgb, m_et)

    return {
        "n_train": int(len(d_idx)),
        "svd_d": svd_d,
        "svd_a": svd_a,
        "models": models,
        "acc_names": acc_names,
        "acc_fp_mat": a_fp_u,
    }


def calc_rk_vec(mol: Chem.Mol) -> np.ndarray:
    ha = max(1, mol.GetNumHeavyAtoms())
    nF = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 9)
    nCl = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 17)
    nBr = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 35)
    nChalc = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() in (16, 34, 52))
    nHet = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() not in (1, 6))
    nC = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 6)
    nSC = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 6 and not a.IsInRing())
    nRingH = sum(1 for a in mol.GetAtoms() if a.IsInRing())
    return np.array([
        Descriptors.MolWt(mol), ha, Descriptors.MolLogP(mol), Descriptors.MolMR(mol),
        Descriptors.LabuteASA(mol), Descriptors.TPSA(mol), Descriptors.NumRotatableBonds(mol),
        Descriptors.FractionCSP3(mol), nF, nCl, nBr, (nF + nCl + nBr) / ha, nChalc / ha,
        len(mol.GetSubstructMatches(PATT_CYANO)), len(mol.GetSubstructMatches(PATT_CARB)),
        nHet / ha, nSC / max(1, nC), nRingH / ha, Descriptors.RingCount(mol),
        Descriptors.NumAromaticRings(mol),
    ], dtype=np.float32)


def fp_vec(mol: Chem.Mol, n_bits: int = 2048) -> np.ndarray:
    v = np.zeros(n_bits, dtype=np.float32)
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=n_bits)
    DataStructs.ConvertToNumpyArray(fp, v)
    return v


def efficiency_tier(pce: float) -> str:
    if pce >= 18.0:
        return "18–22% (Tier 4: Champion)"
    if pce >= 14.0:
        return "14–18% (Tier 3: High Potential)"
    if pce >= 10.0:
        return "10–14% (Tier 2: Moderate)"
    return "<10% (Tier 1: Low / Filter Out)"


state = load_and_train_models()
acc_fp_mat = state["acc_fp_mat"]

st.title("☀️ OPV Binary Solar Cell Prescreener (`v4`)")
st.markdown(
    "Instant, structure-only efficiency-bracket triage (`<10% / 10–14% / 14–18% / 18–22%`), "
    "`Voc / Jsc / FF` estimation, applicability-domain check, and physical diagnostics from **Donor + Acceptor SMILES**."
)

preset = st.selectbox("Load a published literature example (optional):", list(PUBLIC_EXAMPLES.keys()))
def_d, def_a = PUBLIC_EXAMPLES[preset]

col1, col2 = st.columns(2)
with col1:
    donor_smiles = st.text_area("Donor SMILES (repeat unit)", value=def_d, height=110)
with col2:
    acceptor_smiles = st.text_area("Acceptor SMILES", value=def_a, height=110)

if st.button("Predict Efficiency Bracket", type="primary"):
    d_mol = Chem.MolFromSmiles((donor_smiles or "").strip())
    a_mol = Chem.MolFromSmiles((acceptor_smiles or "").strip())
    if d_mol is None or a_mol is None:
        bad = "Donor" if d_mol is None else "Acceptor"
        st.error(f"Invalid {bad} SMILES. Please check your input.")
    else:
        dv = calc_rk_vec(d_mol)
        av = calc_rk_vec(a_mol)
        rk = pair_rk_matrix(dv.reshape(1, -1), av.reshape(1, -1))
        fd = fp_vec(d_mol)
        fa = fp_vec(a_mol)

        X = np.hstack([
            rk,
            state["svd_d"].transform(fd.reshape(1, -1)),
            state["svd_a"].transform(fa.reshape(1, -1)),
        ]).astype(np.float32)

        preds = {}
        for tname, (m_lgb, m_et) in state["models"].items():
            preds[tname] = 0.55 * float(m_lgb.predict(X)[0]) + 0.45 * float(m_et.predict(X)[0])

        pce = preds["PCE_pct"]
        voc = preds["Voc_V"]
        jsc = preds["Jsc_mAcm2"]
        ff = preds["FF_unitless"]
        lo, hi = max(0.0, pce - 1.5), min(22.0, pce + 1.5)

        inter = acc_fp_mat @ fa
        union = acc_fp_mat.sum(axis=1) + fa.sum() - inter
        sims = np.where(union > 0, inter / union, 0.0)
        best_idx = int(np.argmax(sims))
        max_sim = float(sims[best_idx])
        nearest = state["acc_names"][best_idx]
        if max_sim >= 0.65:
            ad_text = f"In-Domain (max Tanimoto = {max_sim:.3f}, nearest: `{nearest}`)"
        elif max_sim >= 0.40:
            ad_text = f"Near-Domain (max Tanimoto = {max_sim:.3f}, nearest: `{nearest}`)"
        else:
            ad_text = f"Extrapolation / Novel Scaffold (max Tanimoto = {max_sim:.3f}, nearest: `{nearest}`)"

        st.success(f"### Predicted Efficiency Bracket: **{efficiency_tier(pce)}**")
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Predicted PCE", f"{pce:.2f}%", f"{lo:.1f}%–{hi:.1f}%")
        m2.metric("Coupled PCE", f"{voc*jsc*ff:.2f}%")
        m3.metric("Voc", f"{voc:.3f} V")
        m4.metric("Jsc", f"{jsc:.2f} mA/cm²")
        m5.metric("FF", f"{ff*100:.1f}%")

        c_img1, c_img2 = st.columns(2)
        with c_img1:
            st.image(Draw.MolToImage(d_mol, size=(480, 300)), caption=f"Donor: {rdMolDescriptors.CalcMolFormula(d_mol)} ({dv[0]:.1f} g/mol)")
        with c_img2:
            st.image(Draw.MolToImage(a_mol, size=(480, 300)), caption=f"Acceptor: {rdMolDescriptors.CalcMolFormula(a_mol)} ({av[0]:.1f} g/mol)")

        st.markdown(f"""
#### Applicability Domain & Physical Diagnostics
- **Applicability Domain**: {ad_text}
- **Donor**: Aromatic rings = **{int(dv[19])}** | TPSA = **{dv[5]:.1f}** | LogP = **{dv[2]:.2f}**
- **Acceptor**: Aromatic rings = **{int(av[19])}** | TPSA = **{av[5]:.1f}** | LogP = **{av[2]:.2f}**
- **D:A Miscibility & Non-Covalent Lock Proxies**: `|ΔLogP|` = **{abs(dv[2]-av[2]):.2f}** | Halogen density sum = **{dv[11]+av[11]:.4f}** | Acceptor chalcogen density = **{av[12]:.4f}** | `-C#N` = **{int(av[13])}** | `-C=O` = **{int(av[14])}** | `|ΔSC|` = **{abs(dv[16]-av[16]):.3f}**
""")

st.caption(
    f"Instant web mode: RDKit-2D + Morgan-SVD (~0.2 s/pair, no quantum binaries required), trained on "
    f"{state['n_train']} clean non-shorted binary OPV devices (5-Fold CV: MAE = 1.423%, R² = 0.7645, "
    f"4-bin exact = 85.9%, ±1-bin = 99.2%). "
    f"For subtle isomer/fluorination shifts, use the full 147-feature xTB + sTDA + AIMNet2 pipeline in Google Colab."
)
