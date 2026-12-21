# -*- coding: utf-8 -*-
"""Standalone Full-Sidechain Thermodynamic Miscibility, Hansen Solubility Parameters,
Surface Tension, and True Full-Chain Flory-Huggins Interaction Parameter Engine
for Streamlit Cloud Deployment (zero external dependencies beyond RDKit + NumPy).
"""
from __future__ import annotations

from collections import deque
import math
import re
from typing import Any, Dict, List, Mapping, Optional, Set, Tuple

import numpy as np
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, Lipinski, MolSurf

R_GAS_J_MOL_K = 8.314462618
T_ROOM_K = 298.15
RT_CM3_MPA_MOL = R_GAS_J_MOL_K * T_ROOM_K
V_REF_LATTICE_CM3_MOL = 100.0
KB_T_298_EV = 8.617333262e-5 * T_ROOM_K

_BONDI_RADII_A: Dict[int, float] = {
    1: 1.20, 5: 1.92, 6: 1.70, 7: 1.55, 8: 1.52, 9: 1.47,
    14: 2.10, 15: 1.80, 16: 1.80, 17: 1.75, 32: 2.11, 33: 1.85,
    34: 1.90, 35: 1.85, 52: 2.06, 53: 1.98,
}

_SMARTS_CYANO = Chem.MolFromSmarts("[C]#[N]")
_SMARTS_CARBONYL_KETONE = Chem.MolFromSmarts("[#6][CX3](=[OX1])[#6]")
_SMARTS_ESTER = Chem.MolFromSmarts("[#6][CX3](=[OX1])[OX2][#6]")
_SMARTS_ETHER = Chem.MolFromSmarts("[#6][OX2][#6]")
_SMARTS_HYDROXYL = Chem.MolFromSmarts("[OX2H]")
_SMARTS_AMIDE = Chem.MolFromSmarts("[CX3](=[OX1])[NX3]")
_SMARTS_SULFONYL = Chem.MolFromSmarts("[SX4](=[OX1])(=[OX1])")
_SMARTS_THIADIAZOLE = Chem.MolFromSmarts("c1nsnc1")


def _cap_polymer_dummies_with_methyl(smiles: str) -> Chem.Mol:
    cleaned = re.sub(r"\[\d*\*(?::\d+)?\]", "[At]", smiles.strip())
    cleaned = cleaned.replace("*", "[At]")
    mol = Chem.MolFromSmiles(cleaned)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    rw = Chem.RWMol(mol)
    for atom in rw.GetAtoms():
        if atom.GetAtomicNum() in (0, 85, 87):
            atom.SetAtomicNum(6)
            atom.SetFormalCharge(0)
            atom.SetIsotope(0)
            atom.SetNoImplicit(False)
            atom.SetNumExplicitHs(0)
            atom.SetNumRadicalElectrons(0)
    out = rw.GetMol()
    Chem.SanitizeMol(out)
    return out


def _safe_float(val: Any, default: float = float("nan")) -> float:
    if val is None:
        return default
    try:
        f = float(val)
        return default if (math.isnan(f) or math.isinf(f)) else f
    except (TypeError, ValueError):
        return default


def analyze_full_sidechain_topology(mol_no_h: Chem.Mol) -> Dict[str, float]:
    ring_atoms: Set[int] = {a.GetIdx() for a in mol_no_h.GetAtoms() if a.IsInRing()}
    visited_sc: Set[int] = set()
    chain_lengths: List[int] = []
    branch_positions: List[int] = []
    n_branched = 0
    sidechain_heavy_atoms: Set[int] = set()

    for r_idx in sorted(ring_atoms):
        r_atom = mol_no_h.GetAtomWithIdx(r_idx)
        for nb in r_atom.GetNeighbors():
            nb_idx = nb.GetIdx()
            if nb_idx in ring_atoms or nb_idx in visited_sc:
                continue
            comp: List[int] = []
            touches_other_ring = False
            q = deque([(nb_idx, 1)])
            local_seen = {nb_idx}
            depth_map: Dict[int, int] = {nb_idx: 1}
            while q:
                cur, d = q.popleft()
                comp.append(cur)
                ca = mol_no_h.GetAtomWithIdx(cur)
                for nxt in ca.GetNeighbors():
                    n_i = nxt.GetIdx()
                    if n_i == r_idx:
                        continue
                    if n_i in ring_atoms:
                        touches_other_ring = True
                        continue
                    if n_i not in local_seen:
                        local_seen.add(n_i)
                        depth_map[n_i] = d + 1
                        q.append((n_i, d + 1))

            if touches_other_ring:
                continue
            visited_sc.update(comp)
            sp3_carbons = [
                idx for idx in comp
                if mol_no_h.GetAtomWithIdx(idx).GetAtomicNum() == 6
                and str(mol_no_h.GetAtomWithIdx(idx).GetHybridization()) == "SP3"
            ]
            if len(sp3_carbons) < 2:
                continue
            sidechain_heavy_atoms.update(comp)
            chain_lengths.append(max(depth_map[idx] for idx in sp3_carbons))
            branch_depths = []
            for idx in sp3_carbons:
                ca = mol_no_h.GetAtomWithIdx(idx)
                c_deg = sum(1 for x in ca.GetNeighbors() if x.GetAtomicNum() == 6 and not x.IsInRing())
                tot_heavy_deg = sum(1 for x in ca.GetNeighbors() if x.GetAtomicNum() > 1)
                if c_deg >= 3 or (tot_heavy_deg >= 3 and depth_map[idx] >= 1):
                    branch_depths.append(depth_map[idx])
            if branch_depths:
                n_branched += 1
                branch_positions.append(min(branch_depths))

    n_sc = len(chain_lengths)
    n_heavy = max(1, mol_no_h.GetNumHeavyAtoms())
    return {
        "morph_n_sidechains": float(n_sc),
        "morph_max_sidechain_len": float(max(chain_lengths)) if chain_lengths else 0.0,
        "morph_mean_sidechain_len": float(np.mean(chain_lengths)) if chain_lengths else 0.0,
        "morph_branched_chain_frac": float(n_branched / n_sc) if n_sc > 0 else 0.0,
        "morph_branch_pos_mean": float(np.mean(branch_positions)) if branch_positions else 0.0,
        "morph_sidechain_heavy_frac": float(len(sidechain_heavy_atoms) / n_heavy),
    }


def _estimate_bondi_vdw_and_molar_volume(mol_no_h: Chem.Mol) -> Dict[str, float]:
    mol_h = Chem.AddHs(mol_no_h)
    avogadro_cm3 = 0.602214076
    v_spheres_A3 = 0.0
    v_sidechain_A3 = 0.0
    for atom in mol_h.GetAtoms():
        z = atom.GetAtomicNum()
        r = _BONDI_RADII_A.get(z, 1.80)
        vol = (4.0 / 3.0) * math.pi * (r ** 3)
        v_spheres_A3 += vol
        if z == 1:
            nb = atom.GetNeighbors()[0] if atom.GetNeighbors() else None
            if nb is not None and not nb.IsInRing() and nb.GetAtomicNum() == 6:
                v_sidechain_A3 += vol
        elif not atom.IsInRing() and z in (6, 8, 14, 16) and str(atom.GetHybridization()) == "SP3":
            v_sidechain_A3 += vol

    n_bonds = mol_h.GetNumBonds()
    n_rings = mol_no_h.GetRingInfo().NumRings()
    n_arom_rings = Lipinski.NumAromaticRings(mol_no_h)
    n_nonarom_rings = max(0, n_rings - n_arom_rings)
    v_vdw_A3 = max(30.0, v_spheres_A3 - 5.92 * n_bonds - 14.7 * n_arom_rings - 3.8 * n_nonarom_rings)
    sc_vol_ratio = float(np.clip(v_sidechain_A3 / max(1e-6, v_spheres_A3), 0.0, 0.90))

    n_c = max(1, sum(1 for a in mol_no_h.GetAtoms() if a.GetAtomicNum() == 6))
    n_h = sum(1 for a in mol_h.GetAtoms() if a.GetAtomicNum() == 1)
    is_fullerene_like = n_rings >= 18 and (n_h / n_c) < 0.35
    eta_pack = (0.735 * (1.0 - sc_vol_ratio) + 0.630 * sc_vol_ratio) if is_fullerene_like else (0.705 * (1.0 - sc_vol_ratio) + 0.620 * sc_vol_ratio)

    v_vdw_cm3 = v_vdw_A3 * avogadro_cm3
    v_molar_cm3 = v_vdw_cm3 / eta_pack
    mw = float(Descriptors.MolWt(mol_no_h))
    return {
        "morph_repeat_mw_g_mol": mw,
        "morph_V_vdw_cm3_mol": v_vdw_cm3,
        "morph_V_molar_cm3_mol": v_molar_cm3,
        "morph_film_density_g_cm3": mw / max(10.0, v_molar_cm3),
        "morph_sidechain_vol_frac": sc_vol_ratio,
        "morph_is_fullerene_cage": float(is_fullerene_like),
    }


def _hoftyzer_van_krevelen_hsp(mol_no_h: Chem.Mol, v_molar_cm3: float) -> Tuple[float, float, float]:
    sum_fd, sum_fp2, sum_eh = 0.0, 0.0, 0.0
    for atom in mol_no_h.GetAtoms():
        z = atom.GetAtomicNum()
        h_cnt = atom.GetTotalNumHs()
        in_ring = atom.IsInRing()
        arom = atom.GetIsAromatic()
        hyb = str(atom.GetHybridization())
        if z == 6:
            if arom:
                if h_cnt >= 1:
                    sum_fd += 210.0
                    sum_fp2 += (120.0 ** 2) * 0.25
                else:
                    sum_fd += 155.0
            elif hyb == "SP2":
                if any(nb.GetAtomicNum() in (7, 8, 16) and mol_no_h.GetBondBetweenAtoms(atom.GetIdx(), nb.GetIdx()).GetBondTypeAsDouble() >= 1.5 for nb in atom.GetNeighbors()):
                    sum_fd += 130.0
                elif h_cnt >= 2:
                    sum_fd += 400.0
                    sum_eh += 150.0
                elif h_cnt == 1:
                    sum_fd += 220.0
                    sum_eh += 150.0
                else:
                    sum_fd += 110.0
            elif hyb == "SP":
                if not any(nb.GetAtomicNum() == 7 for nb in atom.GetNeighbors()):
                    sum_fd += 140.0
                    sum_eh += 400.0
            else:
                sum_fd += 420.0 if h_cnt >= 3 else (270.0 if h_cnt == 2 else (80.0 if h_cnt == 1 else -70.0))
                if in_ring:
                    sum_fd += 40.0
        elif z == 7:
            if hyb != "SP":
                if arom:
                    sum_fd += 160.0
                    sum_fp2 += 680.0 ** 2
                    sum_eh += 2500.0
                else:
                    sum_fd += 120.0
                    sum_fp2 += 500.0 ** 2
                    sum_eh += 1500.0 + 2500.0 * h_cnt
        elif z == 8:
            sum_fd += 100.0
        elif z == 9:
            sum_fd += 220.0
            sum_fp2 += 490.0 ** 2
            sum_eh += 400.0
        elif z == 16:
            sum_fd += 470.0 if arom else 440.0
            sum_fp2 += (360.0 ** 2) if arom else (340.0 ** 2)
            sum_eh += 650.0 if arom else 500.0
        elif z == 17:
            sum_fd += 450.0
            sum_fp2 += 550.0 ** 2
            sum_eh += 400.0
        elif z == 34:
            sum_fd += 580.0
            sum_fp2 += 380.0 ** 2
            sum_eh += 700.0
        elif z == 35:
            sum_fd += 550.0
            sum_fp2 += 550.0 ** 2
            sum_eh += 500.0
        elif z == 14:
            sum_fd += 260.0
            sum_fp2 += 200.0 ** 2
        else:
            sum_fd += 250.0

    n_cn = len(mol_no_h.GetSubstructMatches(_SMARTS_CYANO))
    if n_cn > 0:
        sum_fd += n_cn * 430.0
        sum_fp2 += n_cn * (1100.0 ** 2)
        sum_eh += n_cn * 2500.0
    n_ester = len(mol_no_h.GetSubstructMatches(_SMARTS_ESTER))
    n_ket = max(0, len(mol_no_h.GetSubstructMatches(_SMARTS_CARBONYL_KETONE)))
    n_eth = max(0, len(mol_no_h.GetSubstructMatches(_SMARTS_ETHER)) - n_ester)
    n_oh = len(mol_no_h.GetSubstructMatches(_SMARTS_HYDROXYL))
    n_amd = len(mol_no_h.GetSubstructMatches(_SMARTS_AMIDE))
    n_so2 = len(mol_no_h.GetSubstructMatches(_SMARTS_SULFONYL))
    n_tdz = len(mol_no_h.GetSubstructMatches(_SMARTS_THIADIAZOLE))

    sum_fd += n_ester * 290.0 + n_ket * 190.0
    sum_fp2 += (
        n_ester * (490.0 ** 2) + n_ket * (770.0 ** 2) + n_eth * (400.0 ** 2)
        + n_oh * (500.0 ** 2) + n_amd * (950.0 ** 2) + n_so2 * (1150.0 ** 2) + n_tdz * (650.0 ** 2)
    )
    sum_eh += n_ester * 5500.0 + n_ket * 2000.0 + n_eth * 2500.0 + n_oh * 18000.0 + n_amd * 9000.0 + n_so2 * 4500.0 + n_tdz * 1800.0

    n_arom_rings = Lipinski.NumAromaticRings(mol_no_h)
    n_rings = mol_no_h.GetRingInfo().NumRings()
    if n_rings >= 18:
        sum_fd += 18.0 * n_rings * 6.5
        sum_fp2 += (620.0 ** 2) * 3.0
        sum_eh += 3200.0
    elif n_arom_rings >= 2:
        sum_fd += 65.0 * n_arom_rings

    vm = max(30.0, v_molar_cm3)
    n_polar_sub = max(1.0, vm / 240.0)
    d_D = float(np.clip(sum_fd / vm, 13.5, 25.5))
    d_P = float(np.clip(math.sqrt(max(0.0, n_polar_sub * sum_fp2)) / vm, 0.8, 16.0))
    d_H = float(np.clip(math.sqrt(max(0.0, sum_eh / vm)), 0.8, 16.0))
    return d_D, d_P, d_H


def extract_molecule_thermodynamic_morphology(
    smiles: str,
    is_polymer: bool = False,
    qm_mlip_props: Optional[Mapping[str, Any]] = None,
    md_homo_props: Optional[Mapping[str, Any]] = None,
) -> Dict[str, float]:
    mol_unit = _cap_polymer_dummies_with_methyl(smiles)
    qm = qm_mlip_props or {}
    md = md_homo_props or {}

    sc_top = analyze_full_sidechain_topology(mol_unit)
    vol_info = _estimate_bondi_vdw_and_molar_volume(mol_unit)
    vm = vol_info["morph_V_molar_cm3_mol"]
    d_D_gc, d_P_gc, d_H_gc = _hoftyzer_van_krevelen_hsp(mol_unit, vm)

    mol_mr = float(Crippen.MolMR(mol_unit))
    ll_ratio = float(np.clip(mol_mr / max(20.0, vm), 0.18, 0.52))
    n_D_full = math.sqrt((1.0 + 2.0 * ll_ratio) / max(0.15, 1.0 - ll_ratio))
    d_D_ll = float(np.clip(9.55 * n_D_full - 5.55, 14.0, 24.5))

    ebind_pipi = _safe_float(md.get("morph_homo_E_bind_300K_mean_eV"), _safe_float(qm.get("E_bind_pipi_eV"), float("nan")))
    mlip_disp_shift = 0.0
    if not math.isnan(ebind_pipi):
        sc_dil = 1.0 - 0.65 * vol_info["morph_sidechain_vol_frac"]
        mlip_disp_shift = float(np.clip((-ebind_pipi - 0.80) * 0.45 * sc_dil, -0.8, 1.2))
    delta_D = float(np.clip(0.58 * d_D_gc + 0.42 * d_D_ll + mlip_disp_shift, 14.5, 24.5))

    mu_D = _safe_float(qm.get("boltz_dipole_D"), float("nan"))
    q_zz_au = _safe_float(qm.get("Q_zz_au"), float("nan"))
    if not math.isnan(mu_D) or not math.isnan(q_zz_au):
        mu_val = 0.0 if math.isnan(mu_D) else abs(mu_D)
        q_val = 0.0 if math.isnan(q_zz_au) else abs(q_zz_au)
        vm_qm_equiv = vm * (2.0 if is_polymer else 1.0)
        ced_dip_mpa = 18900.0 * (mu_val ** 2) / (vm_qm_equiv ** 1.35)
        ced_quad_mpa = 2.85 * (q_val ** 1.35) / (vm_qm_equiv ** 0.85)
        d_P_qm = float(np.clip(math.sqrt(max(0.25, ced_dip_mpa + ced_quad_mpa)), 0.8, 15.0))
        delta_P = float(np.clip(0.55 * d_P_gc + 0.45 * d_P_qm, 0.8, 15.5))
    else:
        delta_P = d_P_gc

    esp_var = _safe_float(qm.get("esp_var_tot_eV2"), float("nan"))
    esp_nu = _safe_float(qm.get("esp_balance_nu"), 0.20)
    if not math.isnan(esp_var) and esp_var > 0.0:
        sc_dil = 1.0 - 0.55 * vol_info["morph_sidechain_vol_frac"]
        d_H_qm = float(np.clip(22.5 * math.sqrt(max(0.02, esp_nu) * esp_var) * sc_dil + 1.8, 1.0, 14.5))
        delta_H = float(np.clip(0.60 * d_H_gc + 0.40 * d_H_qm, 0.8, 15.0))
    else:
        delta_H = d_H_gc

    ced_mpa = float(delta_D ** 2 + delta_P ** 2 + delta_H ** 2)
    delta_tot = math.sqrt(ced_mpa)

    v_surf_seg = 140.0 + 180.0 * math.tanh(vm / 420.0)
    v_factor = 0.01709 * (v_surf_seg ** (1.0 / 3.0))
    gamma_d = float(v_factor * (delta_D ** 2)) * float(np.clip(1.0 - 0.12 * vol_info["morph_sidechain_vol_frac"] - 0.03 * sc_top["morph_branched_chain_frac"], 0.80, 1.0))
    gamma_p = float(v_factor * 0.632 * (delta_P ** 2 + delta_H ** 2))
    gamma_tot = gamma_d + gamma_p
    gamma_polarity = gamma_p / max(1e-6, gamma_tot)

    if is_polymer:
        eff_dp = max(25.0, 32000.0 / max(250.0, vol_info["morph_repeat_mw_g_mol"]))
        n_fh_segments = (vm * eff_dp) / V_REF_LATTICE_CM3_MOL
    else:
        n_fh_segments = max(1.2, vm / V_REF_LATTICE_CM3_MOL)

    rot_bonds = float(Lipinski.NumRotatableBonds(mol_unit))
    asa = float(MolSurf.LabuteASA(mol_unit))

    out: Dict[str, float] = {}
    out.update(sc_top)
    out.update(vol_info)
    out.update({
        "morph_n_D_refractive": round(n_D_full, 4),
        "morph_delta_D_MPa05": round(delta_D, 4),
        "morph_delta_P_MPa05": round(delta_P, 4),
        "morph_delta_H_MPa05": round(delta_H, 4),
        "morph_delta_tot_MPa05": round(delta_tot, 4),
        "morph_CED_MPa": round(ced_mpa, 3),
        "morph_gamma_d_mNm": round(gamma_d, 3),
        "morph_gamma_p_mNm": round(gamma_p, 3),
        "morph_gamma_tot_mNm": round(gamma_tot, 3),
        "morph_gamma_polarity_frac": round(gamma_polarity, 4),
        "morph_FH_N_segments": round(n_fh_segments, 3),
        "morph_rotbond_per_100cm3": round(100.0 * rot_bonds / max(20.0, vm), 4),
        "morph_surface_area_to_vol": round(asa / max(20.0, vm), 4),
    })
    return out


def compute_pair_thermodynamic_morphology(
    donor_thermo: Mapping[str, Any],
    acceptor_thermo: Mapping[str, Any],
) -> Dict[str, float]:
    dD_d, dP_d, dH_d = float(donor_thermo["morph_delta_D_MPa05"]), float(donor_thermo["morph_delta_P_MPa05"]), float(donor_thermo["morph_delta_H_MPa05"])
    dtot_d, ced_d = float(donor_thermo["morph_delta_tot_MPa05"]), float(donor_thermo["morph_CED_MPa"])
    gd_d, gp_d, gtot_d = float(donor_thermo["morph_gamma_d_mNm"]), float(donor_thermo["morph_gamma_p_mNm"]), float(donor_thermo["morph_gamma_tot_mNm"])
    n_seg_d = max(1.2, float(donor_thermo["morph_FH_N_segments"]))
    sc_f_d = float(donor_thermo["morph_sidechain_vol_frac"])

    dD_a, dP_a, dH_a = float(acceptor_thermo["morph_delta_D_MPa05"]), float(acceptor_thermo["morph_delta_P_MPa05"]), float(acceptor_thermo["morph_delta_H_MPa05"])
    dtot_a, ced_a = float(acceptor_thermo["morph_delta_tot_MPa05"]), float(acceptor_thermo["morph_CED_MPa"])
    gd_a, gp_a, gtot_a = float(acceptor_thermo["morph_gamma_d_mNm"]), float(acceptor_thermo["morph_gamma_p_mNm"]), float(acceptor_thermo["morph_gamma_tot_mNm"])
    n_seg_a = max(1.2, float(acceptor_thermo["morph_FH_N_segments"]))
    sc_f_a = float(acceptor_thermo["morph_sidechain_vol_frac"])

    dd_D, dd_P, dd_H = dD_d - dD_a, dP_d - dP_a, dH_d - dH_a
    hsp_ra = math.sqrt(4.0 * (dd_D ** 2) + (dd_P ** 2) + (dd_H ** 2))
    chi_hsp = (0.60 * V_REF_LATTICE_CM3_MOL / RT_CM3_MPA_MOL) * ((dd_D ** 2) + 0.25 * (dd_P ** 2) + 0.25 * (dd_H ** 2))
    harm_d = (4.0 * gd_d * gd_a) / max(1e-6, gd_d + gd_a)
    harm_p = (4.0 * gp_d * gp_a) / max(1e-6, gp_d + gp_a)
    gamma_da_ow = max(0.0, gtot_d + gtot_a - harm_d - harm_p)
    chi_ade_gamma = 1.05 * ((math.sqrt(max(1.0, gtot_d)) - math.sqrt(max(1.0, gtot_a))) ** 2) + 0.035 * gamma_da_ow
    chi_consensus = float(np.clip(0.55 * chi_hsp + 0.45 * chi_ade_gamma, 0.02, 4.0))
    chi_crit = 0.5 * ((1.0 / math.sqrt(n_seg_d) + 1.0 / math.sqrt(n_seg_a)) ** 2)
    spinodal_ratio = chi_consensus / max(0.015, chi_crit)
    spinodal_sweetspot_dev = abs(math.log(max(0.05, spinodal_ratio)) - math.log(1.35))

    return {
        "DA_HSP_Ra_MPa05": round(hsp_ra, 4),
        "DA_delta_D_diff_MPa05": round(abs(dd_D), 4),
        "DA_delta_P_diff_MPa05": round(abs(dd_P), 4),
        "DA_delta_H_diff_MPa05": round(abs(dd_H), 4),
        "DA_Hildebrand_diff_MPa05": round(abs(dtot_d - dtot_a), 4),
        "DA_CED_mismatch_MPa": round(abs(ced_d - ced_a), 3),
        "DA_gamma_interfacial_OW_mNm": round(gamma_da_ow, 4),
        "DA_gamma_diff_mNm": round(abs(gtot_d - gtot_a), 4),
        "DA_chi_HSP_fullchain": round(chi_hsp, 4),
        "DA_chi_Ade_gamma": round(chi_ade_gamma, 4),
        "DA_chi_fullchain_consensus": round(chi_consensus, 4),
        "DA_chi_critical_FH": round(chi_crit, 4),
        "DA_spinodal_miscibility_ratio": round(spinodal_ratio, 4),
        "DA_spinodal_sweetspot_dev": round(spinodal_sweetspot_dev, 4),
        "DA_sidechain_vol_asymmetry": round(abs(sc_f_d - sc_f_a), 4),
        "DA_branch_pos_diff": round(abs(float(donor_thermo["morph_branch_pos_mean"]) - float(acceptor_thermo["morph_branch_pos_mean"])), 4),
    }
