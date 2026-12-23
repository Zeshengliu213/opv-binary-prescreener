# -*- coding: utf-8 -*-
"""Standalone Pickle-Free External Experimental Chloroform / Chlorobenzene Solubility Predictor
for Public Streamlit Deployment (`webapp_public`).

Loads portable `.npz` weights (`ext_solubility_v9.npz`, exported from 18,890 Bradley melting points +
5,718 BigSolDB v2.0 / Boobier chlorinated & aromatic solubilities, ZERO OPV PCE data!) so it runs
across any Python / NumPy / scikit-learn version without `.joblib` deserialization conflicts.
"""
from __future__ import annotations

from collections import deque
from functools import lru_cache
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import lightgbm as lgb
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, Crippen, Descriptors, Lipinski, MolSurf, rdMolDescriptors

from morphology_thermodynamics import extract_molecule_thermodynamic_morphology

EXT_SOL_NPZ = Path(__file__).resolve().parent / "ext_solubility_v9.npz"
C_RECIPE_ACCEPTOR_MG_ML = 8.0

SOLVENT_HSP_TABLE: Dict[str, Tuple[float, float, float, float]] = {
    "chloroform": (17.8, 3.1, 5.7, 80.7),
    "chlorobenzene": (19.0, 4.3, 2.0, 102.1),
}

_SMARTS_HBD = Chem.MolFromSmarts("[!#6;!H0]")
_SMARTS_CN = Chem.MolFromSmarts("[C]#[N]")
_SMARTS_CO = Chem.MolFromSmarts("[#6]=[OX1]")
_SMARTS_NO2 = Chem.MolFromSmarts("[$([NX3](=O)=O),$([NX3+](=O)[O-])]")
_SMARTS_AMIDE_NH = Chem.MolFromSmarts("[CX3](=[OX1])[NX3;!H0]")
_SMARTS_COOH = Chem.MolFromSmarts("[CX3](=O)[OX2H1]")
_SMARTS_SO2 = Chem.MolFromSmarts("[SX4](=O)(=O)")

_SOL_ENGINE_CACHE: Optional[Dict[str, Any]] = None


def _cap_polymer_dummies_with_methyl(smiles: str):
    mol = Chem.MolFromSmiles(str(smiles).strip())
    if mol is None:
        return None
    if any(a.GetAtomicNum() == 0 for a in mol.GetAtoms()):
        rw = Chem.RWMol(mol)
        for a in rw.GetAtoms():
            if a.GetAtomicNum() == 0:
                a.SetAtomicNum(6)
                a.SetIsotope(0)
        try:
            Chem.SanitizeMol(rw)
            return rw.GetMol()
        except Exception:
            return mol
    return mol


def _load_portable_sol_engine() -> Optional[Dict[str, Any]]:
    global _SOL_ENGINE_CACHE
    if _SOL_ENGINE_CACHE is not None:
        return _SOL_ENGINE_CACHE
    if not EXT_SOL_NPZ.is_file():
        return None
    z = np.load(EXT_SOL_NPZ, allow_pickle=False)
    _SOL_ENGINE_CACHE = {
        "tm_cols": [str(x) for x in z["tm_cols"].tolist()],
        "tm_center": z["tm_center"].astype(np.float64),
        "tm_scale": np.where(z["tm_scale"] == 0, 1.0, z["tm_scale"]).astype(np.float64),
        "tm_ridge_coef": z["tm_ridge_coef"].astype(np.float64),
        "tm_ridge_intercept": float(z["tm_ridge_intercept"]),
        "tm_lgb": lgb.Booster(model_str=str(z["tm_lgb_str"].item())),
        "sol_cols": [str(x) for x in z["sol_cols"].tolist()],
        "sol_b0": float(z["sol_b0"]),
        "sol_w": z["sol_w"].astype(np.float64),
        "sol_lgb": lgb.Booster(model_str=str(z["sol_lgb_str"].item())),
    }
    return _SOL_ENGINE_CACHE


def _compute_local_steric_exposure_profile(mol: Chem.Mol) -> Dict[str, float]:
    n_atoms = mol.GetNumAtoms()
    ri = mol.GetRingInfo()
    atom_rings = [set(r) for r in ri.AtomRings()]
    ring_atoms: Set[int] = set().union(*atom_rings) if atom_rings else set()

    n_r = len(atom_rings)
    visited_r: Set[int] = set()
    fused_systems: List[Tuple[int, Set[int]]] = []
    for i in range(n_r):
        if i in visited_r:
            continue
        comp_r = {i}
        comp_atoms = set(atom_rings[i])
        q = deque([i])
        visited_r.add(i)
        while q:
            cur = q.popleft()
            for j in range(n_r):
                if j not in visited_r and len(atom_rings[cur] & atom_rings[j]) >= 2:
                    visited_r.add(j)
                    comp_r.add(j)
                    comp_atoms |= atom_rings[j]
                    q.append(j)
        fused_systems.append((len(comp_r), comp_atoms))
    fused_systems.sort(key=lambda x: (x[0], len(x[1])), reverse=True)
    largest_fused_rings = fused_systems[0][0] if fused_systems else 0

    sc_anchors: Set[int] = set()
    n_3d_anchors = 0
    methyl_anchors: Set[int] = set()

    for r_idx in ring_atoms:
        ra = mol.GetAtomWithIdx(r_idx)
        if ra.GetAtomicNum() in (6, 14) and str(ra.GetHybridization()) == "SP3":
            exo = [
                nb.GetIdx() for nb in ra.GetNeighbors()
                if nb.GetIdx() not in ring_atoms or not mol.GetBondBetweenAtoms(r_idx, nb.GetIdx()).IsInRing()
            ]
            if len(exo) >= 2:
                sc_anchors.add(r_idx)
                n_3d_anchors += 1

    for a in mol.GetAtoms():
        if a.GetAtomicNum() == 7 and a.GetDegree() == 3:
            rnbs = [nb.GetIdx() for nb in a.GetNeighbors() if nb.GetIdx() in ring_atoms]
            if len(rnbs) >= 2:
                for rni in rnbs:
                    if any(n_fr == 1 and rni in fa for n_fr, fa in fused_systems):
                        sc_anchors.add(a.GetIdx())
                        n_3d_anchors += 1
                        break

    for r_idx in ring_atoms:
        for nb in mol.GetAtomWithIdx(r_idx).GetNeighbors():
            ni = nb.GetIdx()
            if ni in ring_atoms:
                continue
            q = deque([ni])
            seen = {ni}
            touches_ring = False
            sp3_cnt = 0
            while q:
                cur = q.popleft()
                ca = mol.GetAtomWithIdx(cur)
                if str(ca.GetHybridization()) == "SP3" and ca.GetAtomicNum() in (6, 8, 14, 16):
                    sp3_cnt += 1
                for nxt in ca.GetNeighbors():
                    xi = nxt.GetIdx()
                    if xi == r_idx:
                        continue
                    if xi in ring_atoms:
                        touches_ring = True
                        continue
                    if xi not in seen:
                        seen.add(xi)
                        q.append(xi)
            if not touches_ring:
                if sp3_cnt >= 2:
                    sc_anchors.add(r_idx)
                elif sp3_cnt == 1 and mol.GetAtomWithIdx(ni).GetAtomicNum() in (6, 8):
                    methyl_anchors.add(r_idx)

    if not sc_anchors and len(methyl_anchors) >= 4 and largest_fused_rings >= 5:
        sc_anchors.update(methyl_anchors)

    for n_fr, f_atoms in fused_systems:
        if n_fr == 1 and (f_atoms & sc_anchors):
            bridges = [
                (idx, nb.GetIdx())
                for idx in f_atoms
                for nb in mol.GetAtomWithIdx(idx).GetNeighbors()
                if nb.GetIdx() in ring_atoms and nb.GetIdx() not in f_atoms
            ]
            if len(bridges) == 1:
                sc_anchors.add(bridges[0][1])

    dist = {i: 99 for i in range(n_atoms)}
    if sc_anchors:
        q = deque()
        for a_idx in sc_anchors:
            dist[a_idx] = 0
            q.append(a_idx)
        while q:
            cur = q.popleft()
            for nb in mol.GetAtomWithIdx(cur).GetNeighbors():
                ni = nb.GetIdx()
                if dist[ni] > dist[cur] + 1:
                    dist[ni] = dist[cur] + 1
                    q.append(ni)

    min_core_rings = 5 if largest_fused_rings >= 5 else 3
    in_rigid_fused = set()
    n_large_cores = 0
    for n_fr, fa in fused_systems:
        if n_fr >= min_core_rings:
            n_large_cores += 1
            in_rigid_fused |= fa
            other_r = ring_atoms - fa
            exo1 = set()
            for idx in fa:
                for nb in mol.GetAtomWithIdx(idx).GetNeighbors():
                    ni = nb.GetIdx()
                    if ni not in fa and ni not in other_r and mol.GetBondBetweenAtoms(idx, ni).GetBondTypeAsDouble() >= 2.0:
                        if not any(x.GetIdx() in other_r for x in nb.GetNeighbors() if x.GetIdx() != idx):
                            exo1.add(ni)
            in_rigid_fused |= exo1
            qe = deque(exo1)
            while qe:
                c = qe.popleft()
                for nb in mol.GetAtomWithIdx(c).GetNeighbors():
                    ni = nb.GetIdx()
                    if ni not in in_rigid_fused and ni not in other_r and str(nb.GetHybridization()) in ("SP", "SP2"):
                        if not any(x.GetIdx() in other_r for x in nb.GetNeighbors()):
                            in_rigid_fused.add(ni)
                            qe.append(ni)

    def atom_exposure(idx: int) -> float:
        d = dist[idx]
        if d >= 50:
            return 1.0
        d_eff = float(d) if idx in in_rigid_fused else float(d) - 1.8
        return 1.0 / (1.0 + math.exp(-1.25 * (d_eff - 4.8)))

    unsh_rigid_atoms = sum(
        atom_exposure(a.GetIdx())
        for a in mol.GetAtoms()
        if a.GetAtomicNum() > 1 and (a.IsInRing() or str(a.GetHybridization()) in ("SP", "SP2"))
    )
    core_div = float(max(1, n_large_cores))
    unsh_fused_ladder_atoms = sum(atom_exposure(i) for i in in_rigid_fused) / core_div
    unsh_cn = sum(atom_exposure(m[1]) for m in mol.GetSubstructMatches(_SMARTS_CN)) / core_div
    unsh_co = sum(atom_exposure(m[1]) for m in mol.GetSubstructMatches(_SMARTS_CO)) / core_div
    unsh_hbd = sum(atom_exposure(m[0]) for m in mol.GetSubstructMatches(_SMARTS_HBD)) / core_div

    AllChem.ComputeGasteigerCharges(mol)
    g_charges = []
    for a in mol.GetAtoms():
        try:
            v = float(a.GetProp("_GasteigerCharge"))
            g_charges.append(0.0 if (math.isnan(v) or math.isinf(v)) else v)
        except Exception:
            g_charges.append(0.0)
    q_var = float(np.mean(np.array(g_charges, dtype=float) ** 2))

    return {
        "largest_fused_rings": float(largest_fused_rings),
        "n_3d_anchors": float(n_3d_anchors),
        "unsh_rigid_atoms": float(unsh_rigid_atoms),
        "unsh_fused_ladder_atoms": float(unsh_fused_ladder_atoms),
        "unsh_cn": float(unsh_cn),
        "unsh_co": float(unsh_co),
        "unsh_hbd": float(unsh_hbd),
        "gasteiger_q2_mean": q_var,
    }


@lru_cache(maxsize=2048)
def _extract_solute_features_cached(smiles: str) -> Optional[Dict[str, float]]:
    mol = _cap_polymer_dummies_with_methyl(str(smiles))
    if mol is None or mol.GetNumHeavyAtoms() < 3:
        return None
    n_heavy = mol.GetNumHeavyAtoms()
    mw = float(Descriptors.MolWt(mol))
    tpsa = float(Descriptors.TPSA(mol))
    asa = max(15.0, float(MolSurf.LabuteASA(mol)))
    logp = float(Crippen.MolLogP(mol))
    mr = float(Crippen.MolMR(mol))
    frac_csp3 = float(Lipinski.FractionCSP3(mol))
    rot_bonds = float(Lipinski.NumRotatableBonds(mol))
    n_rings = float(rdMolDescriptors.CalcNumRings(mol))
    n_arom_rings = float(rdMolDescriptors.CalcNumAromaticRings(mol))
    n_hba = float(Lipinski.NumHAcceptors(mol))
    n_no2 = float(len(mol.GetSubstructMatches(_SMARTS_NO2)))
    n_amide_nh = float(len(mol.GetSubstructMatches(_SMARTS_AMIDE_NH)))
    n_cooh = float(len(mol.GetSubstructMatches(_SMARTS_COOH)))
    n_so2 = float(len(mol.GetSubstructMatches(_SMARTS_SO2)))
    n_hal = float(sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() in (9, 17, 35, 53)))
    n_chalc = float(sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() in (16, 34)))

    th = extract_molecule_thermodynamic_morphology(smiles, is_polymer=False)
    loc = _compute_local_steric_exposure_profile(mol)

    return {
        "mw": mw,
        "log_n_heavy": math.log(max(3.0, float(n_heavy))),
        "frac_csp3": frac_csp3,
        "tpsa_per_asa": tpsa / asa,
        "logp_per_heavy": logp / n_heavy,
        "mr_per_heavy": mr / n_heavy,
        "rot_per_heavy": rot_bonds / n_heavy,
        "arom_ring_density": n_arom_rings / n_heavy,
        "ring_density": n_rings / n_heavy,
        "log1p_fused_rings": math.log1p(loc["largest_fused_rings"]),
        "n_3d_anchors_density": loc["n_3d_anchors"] / n_heavy,
        "sc_vol_frac": th["morph_sidechain_vol_frac"],
        "branched_chain_frac": th["morph_branched_chain_frac"],
        "unsh_rigid_frac": loc["unsh_rigid_atoms"] / n_heavy,
        "unsh_rigid_atoms": loc["unsh_rigid_atoms"],
        "unsh_fused_ladder_atoms": loc["unsh_fused_ladder_atoms"],
        "unsh_cn": loc["unsh_cn"],
        "unsh_co": loc["unsh_co"],
        "unsh_hbd": loc["unsh_hbd"],
        "gasteiger_q2_mean": loc["gasteiger_q2_mean"],
        "hba_density": n_hba / n_heavy,
        "amide_cooh_count": n_amide_nh + n_cooh,
        "no2_so2_count": n_no2 + n_so2,
        "hal_density": n_hal / n_heavy,
        "chalc_density": n_chalc / n_heavy,
        "delta_D": th["morph_delta_D_MPa05"],
        "delta_P": th["morph_delta_P_MPa05"],
        "delta_H": th["morph_delta_H_MPa05"],
        "V_molar_100": th["morph_V_molar_cm3_mol"] / 100.0,
        "_max_sc_len": th.get("morph_max_sidechain_len", 99.0),
        "_fh_seg": th.get("morph_FH_N_segments", 10.0),
    }


def _eval_solv_at_T_portable(
    ft: Dict[str, float],
    tm_K: float,
    ds_fus: float,
    solvent: str,
    temp_K: float,
    eng: Dict[str, Any],
) -> Tuple[float, float]:
    dG_cryst_dimless = (ds_fus / 19.1448) * max(0.0, (tm_K - temp_K) / temp_K)
    v_eff_100 = min(3.6, ft["V_molar_100"] * (1.0 - 0.55 * ft["sc_vol_frac"]))
    sc_relief = ft["sc_vol_frac"] + 0.35 * ft["branched_chain_frac"] + 2.0 * ft["rot_per_heavy"]
    inv_t = (1000.0 / temp_K) - (1000.0 / 298.15)

    dD_s, dP_s, dH_s, vm_s = SOLVENT_HSP_TABLE[solvent]
    ra_sq = 4.0 * (ft["delta_D"] - dD_s) ** 2 + (ft["delta_P"] - dP_s) ** 2 + (ft["delta_H"] - dH_s) ** 2
    hact = (v_eff_100 * ra_sq) / (2.479 * (temp_K / 298.15))
    hbd_ap = ft["unsh_hbd"] * max(0.0, 8.0 - dH_s) / 6.0

    row_map = {
        "dG_cryst_2303RT": dG_cryst_dimless,
        "hansen_activity": hact,
        "ra_solv": float(np.sqrt(ra_sq)),
        "unsh_hbd_aprotic": hbd_ap,
        "inv_T_shift": inv_t,
        "solv_log_M0": float(np.log10(1000.0 / vm_s)),
        "sc_entropic_relief": sc_relief,
    }
    xv = np.array([[row_map[c] for c in eng["sol_cols"]]], dtype=np.float64)
    lgb_p = float(eng["sol_lgb"].predict(xv)[0])
    logs = float(np.clip(eng["sol_b0"] + float((xv @ eng["sol_w"])[0]) + 0.50 * lgb_p, -8.0, 2.0))
    s_mg = float(ft["mw"] * (10.0 ** logs))
    return logs, s_mg


def predict_portable_chcl3_cb_solubility(
    smiles: str,
    dipole_D: float = float("nan"),
    is_polymer: bool = False,
) -> Dict[str, float]:
    eng = _load_portable_sol_engine()
    ft = _extract_solute_features_cached(str(smiles))
    if eng is None or ft is None:
        return {
            "pred_Tm_C": 250.0,
            "pred_S_CF_25C_mg_mL": 25.0,
            "pred_S_hot_max_mg_mL": 55.0,
            "pred_log10_S_hot_mg_mL": 1.74,
            "supersat_25C": 0.0,
            "dissolved_frac_8mgmL": 1.0,
        }

    x_tm = np.array([[ft[c] for c in eng["tm_cols"]]], dtype=np.float64)
    xs_tm = np.clip((x_tm - eng["tm_center"]) / eng["tm_scale"], -10.0, 10.0)
    ridge_p = float((xs_tm @ eng["tm_ridge_coef"])[0] + eng["tm_ridge_intercept"])
    lgb_tm = float(eng["tm_lgb"].predict(xs_tm)[0])
    tm_c = float(np.clip(ridge_p + 0.75 * lgb_tm, -160.0, 520.0))
    tm_K = tm_c + 273.15

    excess_unsh_fused = max(0.0, ft["unsh_fused_ladder_atoms"] - 6.0)
    ds_fus = 56.5 + 3.2 * excess_unsh_fused + 14.0 * ft["unsh_cn"] + 5.0 * ft["unsh_co"]
    if dipole_D is not None and np.isfinite(dipole_D):
        unsh_gate = float(np.clip(excess_unsh_fused / 6.0, 0.0, 1.5))
        ds_fus += 2.4 * (abs(float(dipole_D)) ** 2) * unsh_gate

    _, s_cf25 = _eval_solv_at_T_portable(ft, tm_K, ds_fus, "chloroform", 298.15, eng)
    _, s_cf50 = _eval_solv_at_T_portable(ft, tm_K, ds_fus, "chloroform", 323.15, eng)
    _, s_cb25 = _eval_solv_at_T_portable(ft, tm_K, ds_fus, "chlorobenzene", 298.15, eng)
    _, s_cb80 = _eval_solv_at_T_portable(ft, tm_K, ds_fus, "chlorobenzene", 353.15, eng)

    s_25_max = max(s_cf25, s_cb25, 1e-4)
    s_hot_max = max(s_cf50, s_cb80, 1e-4)

    is_trunc = (
        is_polymer
        or "*" in str(smiles)
        or (np.isfinite(ft["_max_sc_len"]) and ft["_max_sc_len"] <= 2.0)
        or ft["_fh_seg"] > 25.0
    )
    if is_trunc:
        diss_frac = 1.0
        supersat = 0.0
    else:
        diss_frac = float(np.clip(s_hot_max / C_RECIPE_ACCEPTOR_MG_ML, 0.015, 1.0))
        supersat = float(math.log(max(1.0, C_RECIPE_ACCEPTOR_MG_ML / s_25_max)))

    return {
        "pred_Tm_C": round(tm_c, 2),
        "pred_S_CF_25C_mg_mL": round(s_cf25, 3),
        "pred_S_hot_max_mg_mL": round(s_hot_max, 3),
        "pred_log10_S_hot_mg_mL": round(float(math.log10(s_hot_max)), 4),
        "supersat_25C": round(supersat, 4),
        "dissolved_frac_8mgmL": round(diss_frac, 4),
    }
