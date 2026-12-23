# -*- coding: utf-8 -*-
"""Standalone V9 Structural, Conformational-Lock & Interfacial Driving-Force Cliff Physics
for Public Streamlit Deployment (`webapp_public`).

100% pure topological + physical-organic descriptors (ZERO Morgan fingerprints, ZERO molecule IDs).
"""
from __future__ import annotations

from collections import deque
from typing import Dict, List, Set, Tuple

import numpy as np
from rdkit import Chem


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


_PATT_DCN_VINYL = Chem.MolFromSmarts("[CX3]=[CX3](C#N)C#N")
_PATT_CN = Chem.MolFromSmarts("C#N")
_PATT_IMIDE = Chem.MolFromSmarts("[CX3](=[OX1])[NX3][CX3](=[OX1])")
_PATT_RHODANINE = Chem.MolFromSmarts("[SX2][CX3](=[SX1,OX1])[NX3][CX3](=[OX1])")
_PATT_IC_INDANONE = Chem.MolFromSmarts("c1ccc2c(c1)C(=O)C(=C)C2=C(C#N)C#N")
_PATT_IC_ALT = Chem.MolFromSmarts("c1ccc2c(c1)C(=C(C#N)C#N)C(=C)C2=O")
_PATT_SAT_DCN = Chem.MolFromSmarts("[CX4](C#N)C#N")
_PATT_SP3_KNOEVENAGEL = Chem.MolFromSmarts("[c,C;r]-[CX4H2,CX4H1]-[CX3H1]=[CX3]([$(C#N),$(C(=O))])")
_PATT_SP3_INDANONE_BRIDGE = Chem.MolFromSmarts("[c,C;r]-[CX4H2,CX4H1]-[CX3H1]=[CX3;r5]")
_PATT_BROKEN_RING_SH = Chem.MolFromSmarts("[SH1;r5]")
_PATT_EXT_POLYENE = Chem.MolFromSmarts("[c,C;r]-[CX3;R0]=[CX3;R0]-[CX3;R0]=[CX3]")


def _fused_ring_components(mol: Chem.Mol) -> Tuple[int, Set[int], List[Set[int]]]:
    atom_rings = [set(r) for r in mol.GetRingInfo().AtomRings()]
    n_r = len(atom_rings)
    visited: Set[int] = set()
    best_count = 0
    best_atoms: Set[int] = set()
    comps: List[Set[int]] = []
    for i in range(n_r):
        if i in visited:
            continue
        comp_r = {i}
        comp_atoms = set(atom_rings[i])
        q = deque([i])
        visited.add(i)
        while q:
            cur = q.popleft()
            for j in range(n_r):
                if j not in visited and len(atom_rings[cur] & atom_rings[j]) >= 2:
                    visited.add(j)
                    comp_r.add(j)
                    comp_atoms |= atom_rings[j]
                    q.append(j)
        comps.append(comp_atoms)
        if (len(comp_r), len(comp_atoms)) > (best_count, len(best_atoms)):
            best_count = len(comp_r)
            best_atoms = comp_atoms
    return best_count, best_atoms, comps


def _count_ic_dangling_steric_heavy(mol: Chem.Mol) -> Tuple[float, float]:
    matches: List[Tuple[int, ...]] = []
    for patt in (_PATT_IC_INDANONE, _PATT_IC_ALT):
        if patt is not None:
            matches.extend(mol.GetSubstructMatches(patt))
    if not matches:
        return 0.0, 0.0

    all_cn_atoms: Set[int] = set()
    if _PATT_CN is not None:
        for m_cn in mol.GetSubstructMatches(_PATT_CN):
            all_cn_atoms.update(m_cn)

    seen_aryl_sets: List[Set[int]] = []
    ic_atom_sets: List[Tuple[Tuple[int, ...], Set[int]]] = []
    for mt in matches:
        aryl6 = set(mt[:6])
        if any(aryl6 == prev for prev in seen_aryl_sets):
            continue
        seen_aryl_sets.append(aryl6)
        ic_atom_sets.append((mt, set(mt)))

    other_ic_union_list = []
    for idx_ic in range(len(ic_atom_sets)):
        others = set()
        for j_ic, (_, s_j) in enumerate(ic_atom_sets):
            if j_ic != idx_ic:
                others |= s_j
        other_ic_union_list.append(others)

    per_ic_bulky: List[int] = []
    for (mt, ic_all), other_ics in zip(ic_atom_sets, other_ic_union_list):
        outer4 = [
            idx for idx in mt[:6]
            if sum(1 for nb in mol.GetAtomWithIdx(idx).GetNeighbors() if nb.GetIdx() in ic_all) == 2
        ]
        bulky_cnt = 0
        for a_idx in outer4:
            for nb in mol.GetAtomWithIdx(a_idx).GetNeighbors():
                ni = nb.GetIdx()
                if ni in ic_all:
                    continue
                z = nb.GetAtomicNum()
                if z in (9, 17, 35, 53) and nb.GetDegree() == 1:
                    continue
                q = deque([ni])
                sub_seen = {ni}
                touches_same_ic = False
                reaches_second_acceptor = False
                while q:
                    cur = q.popleft()
                    if cur in other_ics or (cur in all_cn_atoms and len(sub_seen) > 3):
                        reaches_second_acceptor = True
                        break
                    for nxt in mol.GetAtomWithIdx(cur).GetNeighbors():
                        xi = nxt.GetIdx()
                        if xi == a_idx:
                            continue
                        if xi in ic_all:
                            touches_same_ic = True
                            continue
                        if xi not in sub_seen:
                            sub_seen.add(xi)
                            if len(sub_seen) > 32:
                                reaches_second_acceptor = True
                                break
                            q.append(xi)
                    if reaches_second_acceptor:
                        break
                if touches_same_ic or reaches_second_acceptor:
                    continue
                sub_heavy = len(sub_seen)
                is_cn = (
                    sub_heavy == 2
                    and any(
                        mol.GetAtomWithIdx(x).GetAtomicNum() == 7
                        and str(mol.GetAtomWithIdx(x).GetHybridization()) == "SP"
                        for x in sub_seen
                    )
                )
                if sub_heavy >= 3 and not is_cn:
                    bulky_cnt += sub_heavy
        per_ic_bulky.append(bulky_cnt)

    if not per_ic_bulky:
        return 0.0, 0.0
    max_b = float(max(per_ic_bulky))
    asym_b = float(max(per_ic_bulky) - min(per_ic_bulky)) if len(per_ic_bulky) >= 2 else max_b
    return max_b, asym_b


def _evaluate_interring_torsion_and_locks(
    mol: Chem.Mol,
    largest_fused_rings: int,
    fused_comps: List[Set[int]],
) -> Tuple[int, float, float]:
    atom_to_comp: Dict[int, int] = {}
    for cid, comp in enumerate(fused_comps):
        for a_idx in comp:
            atom_to_comp[a_idx] = cid

    ring_atoms = set(atom_to_comp.keys())
    atom_rings = [set(r) for r in mol.GetRingInfo().AtomRings()]

    def _ring_size_of(a_idx: int) -> int:
        sizes = [len(r) for r in atom_rings if a_idx in r]
        return min(sizes) if sizes else 6

    n_inter = 0
    clash_sum = 0.0
    lock_cnt = 0

    for b in mol.GetBonds():
        if b.IsInRing() or abs(b.GetBondTypeAsDouble() - 1.0) > 0.1:
            continue
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if u not in atom_to_comp or v not in atom_to_comp:
            continue
        if atom_to_comp[u] == atom_to_comp[v]:
            continue
        n_inter += 1

        u_ortho = [nb.GetIdx() for nb in mol.GetAtomWithIdx(u).GetNeighbors() if nb.GetIdx() != v and nb.GetIdx() in ring_atoms]
        v_ortho = [nb.GetIdx() for nb in mol.GetAtomWithIdx(v).GetNeighbors() if nb.GetIdx() != u and nb.GetIdx() in ring_atoms]

        has_chalcogen_u = any(mol.GetAtomWithIdx(x).GetAtomicNum() in (16, 34, 8) for x in u_ortho)
        has_chalcogen_v = any(mol.GetAtomWithIdx(x).GetAtomicNum() in (16, 34, 8) for x in v_ortho)

        u_bulky = 0
        v_bulky = 0
        u_lock_acc = any(mol.GetAtomWithIdx(x).GetAtomicNum() == 7 and mol.GetAtomWithIdx(x).GetDegree() == 2 for x in u_ortho)
        v_lock_acc = any(mol.GetAtomWithIdx(x).GetAtomicNum() == 7 and mol.GetAtomWithIdx(x).GetDegree() == 2 for x in v_ortho)

        for ox in u_ortho:
            oa = mol.GetAtomWithIdx(ox)
            if oa.GetAtomicNum() == 6:
                for exo in oa.GetNeighbors():
                    ei = exo.GetIdx()
                    if ei == u or ei in ring_atoms:
                        if ei != u and ei in ring_atoms and atom_to_comp.get(ei) != atom_to_comp[u]:
                            u_bulky += 2
                        continue
                    ez = exo.GetAtomicNum()
                    if ez in (8, 9) and (exo.GetDegree() == 1 or (ez == 8 and has_chalcogen_v)):
                        u_lock_acc = True
                    elif ez in (6, 14, 16, 17, 35):
                        u_bulky += 1

        for oy in v_ortho:
            oa = mol.GetAtomWithIdx(oy)
            if oa.GetAtomicNum() == 6:
                for exo in oa.GetNeighbors():
                    ei = exo.GetIdx()
                    if ei == v or ei in ring_atoms:
                        if ei != v and ei in ring_atoms and atom_to_comp.get(ei) != atom_to_comp[v]:
                            v_bulky += 2
                        continue
                    ez = exo.GetAtomicNum()
                    if ez in (8, 9) and (exo.GetDegree() == 1 or (ez == 8 and has_chalcogen_u)):
                        v_lock_acc = True
                    elif ez in (6, 14, 16, 17, 35):
                        v_bulky += 1

        has_lock = (has_chalcogen_u and v_lock_acc) or (has_chalcogen_v and u_lock_acc)
        if has_lock:
            lock_cnt += 1

        rsu, rsv = _ring_size_of(u), _ring_size_of(v)
        base_twist = 0.65 if (rsu >= 6 and rsv >= 6) else 0.15
        bond_clash = base_twist + 0.75 * (u_bulky + v_bulky) - (0.55 if has_lock else 0.0)
        clash_sum += max(0.0, bond_clash)

    lock_ratio = float(lock_cnt) / float(max(1, n_inter)) if n_inter > 0 else 1.0
    unfused_scale = 1.0 if largest_fused_rings < 5 else 0.25
    return n_inter, float(clash_sum * unfused_scale), lock_ratio


def compute_monomer_structural_cliff_descriptors(smiles: str, is_polymer: bool = False) -> Dict[str, float]:
    mol = _cap_polymer_dummies_with_methyl(str(smiles))
    if mol is None or mol.GetNumHeavyAtoms() == 0:
        return {
            "cliff_has_strong_ewg": 1.0,
            "cliff_is_weak_rhodanine_or_imide": 0.0,
            "cliff_ic_dangling_steric_heavy": 0.0,
            "cliff_ic_outer_asymmetry": 0.0,
            "cliff_broken_ewg_conjugation": 0.0,
            "cliff_extended_polyene_linker": 0.0,
            "cliff_interring_single_bonds": 0.0,
            "cliff_unfused_torsion_clash": 0.0,
            "cliff_conf_lock_ratio": 1.0,
            "cliff_spiro_3d_centers": 0.0,
            "cliff_fused_conj_frac": 0.75,
        }

    atom_rings = [set(r) for r in mol.GetRingInfo().AtomRings()]
    ring_atoms: Set[int] = set().union(*atom_rings) if atom_rings else set()
    n_c_tot = max(1, sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 6))
    n_h_tot = sum(a.GetTotalNumHs() for a in mol.GetAtoms())
    is_fullerene = len(atom_rings) >= 18 and (n_h_tot / n_c_tot) < 0.48

    n_dcn = len(mol.GetSubstructMatches(_PATT_DCN_VINYL)) if _PATT_DCN_VINYL is not None else 0
    n_cn = len(mol.GetSubstructMatches(_PATT_CN)) if _PATT_CN is not None else 0
    n_imide = len(mol.GetSubstructMatches(_PATT_IMIDE)) if _PATT_IMIDE is not None else 0
    n_rhod = len(mol.GetSubstructMatches(_PATT_RHODANINE)) if _PATT_RHODANINE is not None else 0

    has_strong_ewg = 1.0 if (is_fullerene or n_dcn >= 1 or n_cn >= 2 or n_imide >= 1 or n_rhod >= 1) else 0.0
    is_weak_rhod_or_imide = 1.0 if (not is_fullerene and n_dcn == 0 and n_cn < 2 and (n_rhod >= 1 or n_imide >= 1)) else 0.0

    ic_bulky, ic_asym = (
        _count_ic_dangling_steric_heavy(mol)
        if (not is_fullerene and not is_polymer and mol.GetNumHeavyAtoms() < 155)
        else (0.0, 0.0)
    )

    n_sat_dcn = len(mol.GetSubstructMatches(_PATT_SAT_DCN)) if _PATT_SAT_DCN is not None else 0
    n_sp3_kn = len(mol.GetSubstructMatches(_PATT_SP3_KNOEVENAGEL)) if _PATT_SP3_KNOEVENAGEL is not None else 0
    n_sp3_ind = (
        len(mol.GetSubstructMatches(_PATT_SP3_INDANONE_BRIDGE))
        if (_PATT_SP3_INDANONE_BRIDGE is not None and n_cn >= 2)
        else 0
    )
    n_brk_sh = len(mol.GetSubstructMatches(_PATT_BROKEN_RING_SH)) if _PATT_BROKEN_RING_SH is not None else 0
    broken_conj = float(min(3, n_sat_dcn + n_sp3_kn + n_sp3_ind + n_brk_sh))

    ext_polyene = (
        float(len(mol.GetSubstructMatches(_PATT_EXT_POLYENE)))
        if (not is_fullerene and _PATT_EXT_POLYENE is not None)
        else 0.0
    )

    largest_fused, largest_fused_atoms, fused_comps = _fused_ring_components(mol)
    n_inter, torsion_clash, lock_ratio = (
        _evaluate_interring_torsion_and_locks(mol, largest_fused, fused_comps)
        if not is_fullerene
        else (0, 0.0, 1.0)
    )

    spiro_cnt = 0
    if not is_fullerene and len(atom_rings) >= 3:
        for idx in ring_atoms:
            at = mol.GetAtomWithIdx(idx)
            if at.GetAtomicNum() in (6, 14) and str(at.GetHybridization()) == "SP3":
                in_rings = [r for r in atom_rings if idx in r]
                is_spiro = False
                for i1 in range(len(in_rings)):
                    for i2 in range(i1 + 1, len(in_rings)):
                        if len(in_rings[i1] & in_rings[i2]) == 1:
                            is_spiro = True
                            break
                if is_spiro:
                    spiro_cnt += 1

    conj_atoms = [
        a.GetIdx() for a in mol.GetAtoms()
        if a.IsInRing() or str(a.GetHybridization()) in ("SP", "SP2")
    ]
    fused_conj_frac = float(len(largest_fused_atoms)) / float(max(1, len(conj_atoms)))

    return {
        "cliff_has_strong_ewg": has_strong_ewg,
        "cliff_is_weak_rhodanine_or_imide": is_weak_rhod_or_imide,
        "cliff_ic_dangling_steric_heavy": ic_bulky,
        "cliff_ic_outer_asymmetry": ic_asym,
        "cliff_broken_ewg_conjugation": broken_conj,
        "cliff_extended_polyene_linker": ext_polyene,
        "cliff_interring_single_bonds": float(n_inter),
        "cliff_unfused_torsion_clash": torsion_clash,
        "cliff_conf_lock_ratio": lock_ratio,
        "cliff_spiro_3d_centers": float(spiro_cnt),
        "cliff_fused_conj_frac": fused_conj_frac,
    }
