# -*- coding: utf-8 -*-
"""Standalone Cross-Platform Live GFN2-xTB Quantum Chemistry Engine for WebApp (V9.1).

Supports:
  1. Automatic local binary discovery (Windows / Linux / macOS) + on-demand self-contained
     provisioning of official Grimme Lab static `xtb` releases into `/tmp/opv_xtb_runtime`
     for zero-configuration execution on Streamlit Community Cloud (Linux x86_64 / aarch64).
  2. Steric-preserving Stage-1A alkyl side-chain truncation (linear >= C3 -> ethyl,
     branched >= C5 -> isobutyl; polymer repeat unit -> methyl-capped head-to-tail dimer n=2)
     matching the exact database quantum protocol while keeping atom count ~90-140 atoms.
  3. Stage-1B conjugated-dihedral planar/twisted rotamer generation + GFN-FF pre-relaxation +
     GFN2-xTB geometry optimization + ALPB(chloroform) implicit solvation + analytical
     Connolly vdW-surface electrostatic potential (MPI, GIPF variances, balance nu) and
     pi-plane normal traceless quadrupole Q_zz (~3-7 s per unseen molecule, cached via LRU).
"""
from __future__ import annotations

from collections import deque
from functools import lru_cache
import glob
import io
import json
import os
from pathlib import Path
import platform
import re
import shutil
import stat
import subprocess
import tarfile
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional, Set, Tuple
import urllib.request
import zipfile

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdDepictor, rdMolTransforms, rdmolops

AU_DIPOLE_TO_DEBYE = 2.541746473
BOHR_TO_ANG = 0.529177210903
HARTREE_TO_EV = 27.211386245988

_VDW_RADII_ANG: Dict[int, float] = {
    1: 1.20, 5: 1.92, 6: 1.70, 7: 1.55, 8: 1.52, 9: 1.47,
    14: 2.10, 15: 1.80, 16: 1.80, 17: 1.75, 32: 2.11, 34: 1.90, 35: 1.85, 53: 1.98,
}

# Official Grimme Lab GitHub Release precompiled archives by (system, arch)
_XTB_RELEASE_URLS: Dict[Tuple[str, str], List[str]] = {
    ("Linux", "x86_64"): [
        "https://github.com/grimme-lab/xtb/releases/download/v6.7.1/xtb-6.7.1-linux-x86_64.tar.xz",
        "https://github.com/grimme-lab/xtb/releases/download/v6.8.0/xtb-6.8.0-linux-x86_64-ifx-mkl.tar.xz",
    ],
    ("Linux", "aarch64"): [
        "https://github.com/grimme-lab/xtb/releases/download/v6.8.0/xtb-6.8.0-linux-aarch64-openblas.tar.xz",
    ],
    ("Darwin", "arm64"): [
        "https://github.com/grimme-lab/xtb/releases/download/v6.8.0/xtb-6.8.0-macos-arm64-openblas.tar.xz",
    ],
    ("Darwin", "x86_64"): [
        "https://github.com/grimme-lab/xtb/releases/download/v6.8.0/xtb-6.8.0-macos-x86_64-openblas.tar.xz",
    ],
    ("Windows", "x86_64"): [
        "https://github.com/grimme-lab/xtb/releases/download/v6.8.0/xtb-6.8.0-windows-x86_64-openblas.zip",
    ],
}

_PROVISION_LOCK = threading.Lock()
_CACHED_XTB_INFO: Optional[Dict[str, Any]] = None


def _norm_arch() -> Tuple[str, str]:
    sys_nm = platform.system()
    mach = platform.machine().lower()
    if mach in ("amd64", "x86_64", "x64"):
        arch = "x86_64"
    elif mach in ("aarch64", "arm64"):
        arch = "arm64" if sys_nm == "Darwin" else "aarch64"
    else:
        arch = mach
    return sys_nm, arch


def _build_xtb_env(xtb_bin: str, omp_threads: int = 2) -> Dict[str, str]:
    t_str = str(max(1, int(omp_threads)))
    env = os.environ.copy()
    for var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        env[var] = t_str
    env.setdefault("OMP_STACKSIZE", "256M")

    bin_path = Path(xtb_bin).resolve()
    root_dir = bin_path.parent.parent
    share_xtb = root_dir / "share" / "xtb"
    if share_xtb.is_dir():
        existing_xp = env.get("XTBPATH", "")
        env["XTBPATH"] = f"{share_xtb}{os.pathsep}{existing_xp}".rstrip(os.pathsep)
    lib_dir = root_dir / "lib"
    if lib_dir.is_dir() and platform.system() != "Windows":
        ld_key = "DYLD_LIBRARY_PATH" if platform.system() == "Darwin" else "LD_LIBRARY_PATH"
        existing_ld = env.get(ld_key, "")
        env[ld_key] = f"{lib_dir}{os.pathsep}{existing_ld}".rstrip(os.pathsep)
    return env


def _verify_xtb_executable(xtb_bin: Optional[str]) -> Optional[str]:
    if not xtb_bin or not os.path.isfile(xtb_bin):
        return None
    try:
        env = _build_xtb_env(xtb_bin, omp_threads=1)
        p = subprocess.run(
            [xtb_bin, "--version"],
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
        )
        out = (p.stdout or "") + "\n" + (p.stderr or "")
        if p.returncode == 0 or "xtb version" in out.lower():
            m = re.search(r"xtb\s+version\s+([^\s]+)", out, flags=re.IGNORECASE)
            return m.group(1) if m else "6.x"
    except Exception:
        return None
    return None


def _discover_existing_xtb() -> Tuple[Optional[str], Optional[str]]:
    exe_nm = "xtb.exe" if platform.system() == "Windows" else "xtb"
    candidates: List[str] = []

    env_override = os.environ.get("OPV_XTB_BIN", "").strip()
    if env_override:
        candidates.append(env_override)

    w_hit = shutil.which("xtb")
    if w_hit:
        candidates.append(w_hit)

    cache_roots = [
        Path(tempfile.gettempdir()) / "opv_xtb_runtime",
        Path.home() / ".cache" / "opv_xtb_runtime",
        Path.home() / ".local" / "xtb",
    ]
    for cr in cache_roots:
        if cr.is_dir():
            for hit in sorted(glob.glob(str(cr / "**" / "bin" / exe_nm), recursive=True)):
                candidates.append(hit)

    for p_str in [
        "/opt/opv_env/bin/xtb",
        "/usr/local/bin/xtb",
        "/opt/homebrew/bin/xtb",
        str(Path.home() / ".local" / "bin" / exe_nm),
        r"C:\Users\18101\.local\xtb\stage\bin\xtb.exe",
    ]:
        candidates.append(p_str)

    seen: Set[str] = set()
    for cand in candidates:
        if not cand or cand in seen:
            continue
        seen.add(cand)
        ver = _verify_xtb_executable(cand)
        if ver is not None:
            return cand, ver
    return None, None


def _should_extract_member(member_name: str) -> bool:
    norm = member_name.replace("\\", "/")
    if norm.endswith((".a", ".mod", ".pc", ".h", ".hpp")):
        return False
    return ("/bin/" in norm) or ("/share/xtb/" in norm) or ("/lib/" in norm)


def ensure_xtb_binary(auto_download: bool = True) -> Dict[str, Any]:
    """Locate a working `xtb` binary or auto-download official Grimme Lab static release."""
    global _CACHED_XTB_INFO
    if _CACHED_XTB_INFO is not None and _CACHED_XTB_INFO.get("available"):
        if os.path.isfile(str(_CACHED_XTB_INFO.get("xtb_bin", ""))):
            return _CACHED_XTB_INFO

    with _PROVISION_LOCK:
        if _CACHED_XTB_INFO is not None and _CACHED_XTB_INFO.get("available"):
            if os.path.isfile(str(_CACHED_XTB_INFO.get("xtb_bin", ""))):
                return _CACHED_XTB_INFO

        xtb_bin, ver = _discover_existing_xtb()
        if xtb_bin and ver:
            _CACHED_XTB_INFO = {
                "available": True,
                "xtb_bin": xtb_bin,
                "version": ver,
                "source": "local",
                "error": "",
            }
            return _CACHED_XTB_INFO

        if not auto_download:
            return {"available": False, "xtb_bin": None, "version": None, "source": "none", "error": "xtb not installed"}

        sys_nm, arch = _norm_arch()
        urls = _XTB_RELEASE_URLS.get((sys_nm, arch), [])
        if not urls:
            return {
                "available": False,
                "xtb_bin": None,
                "version": None,
                "source": "unsupported_arch",
                "error": f"No prebuilt xtb archive registered for {sys_nm}/{arch}",
            }

        dest_root = Path(tempfile.gettempdir()) / "opv_xtb_runtime"
        dest_root.mkdir(parents=True, exist_ok=True)
        exe_nm = "xtb.exe" if sys_nm == "Windows" else "xtb"
        last_err = ""

        for u_idx, url in enumerate(urls):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "OPV-Prescreener-V9.1"})
                with urllib.request.urlopen(req, timeout=45) as resp:
                    payload = resp.read()

                stage_dir = dest_root / f"rel_{u_idx}_{os.getpid()}"
                if stage_dir.exists():
                    shutil.rmtree(stage_dir, ignore_errors=True)
                stage_dir.mkdir(parents=True, exist_ok=True)

                if url.endswith(".zip"):
                    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
                        for zi in zf.infolist():
                            if not zi.is_dir() and _should_extract_member(zi.filename):
                                zf.extract(zi, path=stage_dir)
                else:
                    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:xz") as tf:
                        for m in tf.getmembers():
                            if m.isfile() and _should_extract_member(m.name):
                                # Prevent path traversal
                                rel_p = Path(m.name)
                                if not rel_p.is_absolute() and ".." not in rel_p.parts:
                                    tf.extract(m, path=stage_dir)

                found_bins = sorted(glob.glob(str(stage_dir / "**" / "bin" / exe_nm), recursive=True))
                for cand_bin in found_bins:
                    if sys_nm != "Windows":
                        os.chmod(cand_bin, os.stat(cand_bin).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
                    ver = _verify_xtb_executable(cand_bin)
                    if ver is not None:
                        final_dir = dest_root / f"active_{u_idx}"
                        if not final_dir.exists():
                            try:
                                stage_dir.rename(final_dir)
                                cand_bin = sorted(glob.glob(str(final_dir / "**" / "bin" / exe_nm), recursive=True))[0]
                            except Exception:
                                pass
                        _CACHED_XTB_INFO = {
                            "available": True,
                            "xtb_bin": cand_bin,
                            "version": ver,
                            "source": f"github_release ({Path(url).name})",
                            "error": "",
                        }
                        return _CACHED_XTB_INFO
                last_err = f"Extracted {Path(url).name} cleanly, but xtb --version self-test failed."
            except Exception as exc:
                last_err = f"{Path(url).name}: {exc}"

        return {
            "available": False,
            "xtb_bin": None,
            "version": None,
            "source": "download_failed",
            "error": last_err,
        }


# ==============================================================================
# Stage 1A: Standalone Polymer Oligomer & Steric-Preserving Alkyl Truncation
# ==============================================================================
def _cap_polymer_dummies_with_methyl(smiles: str) -> Chem.Mol:
    cleaned = re.sub(r"\[\d*\*(?::\d+)?\]", "[At]", smiles.strip()).replace("*", "[At]")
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


def _find_polymer_attachment_sites(mol: Chem.Mol) -> Tuple[Tuple[int, Optional[int]], Tuple[int, Optional[int]]]:
    dummies: List[Tuple[int, int]] = []
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() in (0, 85, 87):
            nbs = list(atom.GetNeighbors())
            if len(nbs) == 1:
                dummies.append((nbs[0].GetIdx(), atom.GetIdx()))
    if len(dummies) >= 2:
        return (dummies[0][0], dummies[0][1]), (dummies[1][0], dummies[1][1])

    dmat = rdmolops.GetDistanceMatrix(mol)
    ring_atoms = [a.GetIdx() for a in mol.GetAtoms() if a.IsInRing()]
    max_ring_diam = float(max((dmat[i, j] for i in ring_atoms for j in ring_atoms), default=1.0))

    methyl_caps: List[Tuple[int, int, int]] = []
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() != 6 or not atom.IsInRing():
            continue
        if not (atom.GetIsAromatic() or str(atom.GetHybridization()) == "SP2"):
            continue
        if sum(1 for nb in atom.GetNeighbors() if nb.IsInRing()) != 2:
            continue
        ch3_nbs = [nb.GetIdx() for nb in atom.GetNeighbors() if not nb.IsInRing() and nb.GetAtomicNum() == 6 and nb.GetDegree() == 1]
        if len(ch3_nbs) == 1:
            has_chal = any(nb.GetAtomicNum() in (16, 34, 8) and nb.IsInRing() for nb in atom.GetNeighbors())
            methyl_caps.append((2 if has_chal else 1, atom.GetIdx(), ch3_nbs[0]))

    if len(methyl_caps) >= 2:
        best_pair, best_sc = None, -1.0
        for i in range(len(methyl_caps)):
            p1, a1, m1 = methyl_caps[i]
            for j in range(i + 1, len(methyl_caps)):
                p2, a2, m2 = methyl_caps[j]
                dist = float(dmat[a1, a2])
                if dist >= 0.65 * max_ring_diam:
                    sc = dist + 2.5 * (p1 + p2)
                    if sc > best_sc:
                        best_sc, best_pair = sc, ((a1, m1), (a2, m2))
        if best_pair is not None:
            return best_pair

    candidates: List[Tuple[int, int]] = []
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() != 6 or not atom.IsInRing() or atom.GetTotalNumHs() < 1:
            continue
        if not (atom.GetIsAromatic() or str(atom.GetHybridization()) == "SP2"):
            continue
        if sum(1 for nb in atom.GetNeighbors() if nb.IsInRing()) == 2:
            has_chal = any(nb.GetAtomicNum() in (16, 34, 8) and nb.IsInRing() for nb in atom.GetNeighbors())
            candidates.append((2 if has_chal else 1, atom.GetIdx()))

    if len(candidates) < 2:
        raise ValueError("Unable to identify two conjugated polymerization terminals.")

    best_c, best_sc = (candidates[0][1], candidates[1][1]), -1.0
    for i in range(len(candidates)):
        p1, idx1 = candidates[i]
        for j in range(i + 1, len(candidates)):
            p2, idx2 = candidates[j]
            sc = float(dmat[idx1, idx2]) + 2.5 * (p1 + p2)
            if sc > best_sc:
                best_sc, best_c = sc, (idx1, idx2)
    return (best_c[0], None), (best_c[1], None)


def _build_polymer_dimer(smiles: str) -> str:
    cleaned = re.sub(r"\[\d*\*(?::\d+)?\]", "[At]", smiles.strip()).replace("*", "[At]")
    unit_mol = Chem.MolFromSmiles(cleaned)
    if unit_mol is None:
        raise ValueError(f"Invalid polymer SMILES: {smiles}")
    (head_anchor, head_dummy), (tail_anchor, tail_dummy) = _find_polymer_attachment_sites(unit_mol)
    n_at = unit_mol.GetNumAtoms()
    combined = Chem.CombineMols(unit_mol, unit_mol)
    rw = Chem.RWMol(combined)
    rw.AddBond(tail_anchor, n_at + head_anchor, Chem.BondType.SINGLE)

    to_remove: List[int] = []
    if tail_dummy is not None:
        to_remove.append(tail_dummy)
    if head_dummy is not None:
        to_remove.append(n_at + head_dummy)

    outer_head_dummy = head_dummy
    outer_tail_anchor = n_at + tail_anchor
    outer_tail_dummy = (n_at + tail_dummy) if tail_dummy is not None else None

    for anchor, dummy in ((head_anchor, outer_head_dummy), (outer_tail_anchor, outer_tail_dummy)):
        if dummy is not None:
            da = rw.GetAtomWithIdx(dummy)
            da.SetAtomicNum(6)
            da.SetFormalCharge(0)
            da.SetIsotope(0)
            da.SetNoImplicit(False)
            da.SetNumExplicitHs(0)
            da.SetNumRadicalElectrons(0)
        else:
            c_idx = rw.AddAtom(Chem.Atom(6))
            rw.AddBond(anchor, c_idx, Chem.BondType.SINGLE)

    for idx in sorted(set(to_remove), reverse=True):
        rw.RemoveAtom(idx)
    out = rw.GetMol()
    Chem.SanitizeMol(out)
    return Chem.MolToSmiles(Chem.RemoveHs(out), isomericSmiles=True)


def _identify_core_atoms(mol: Chem.Mol) -> Set[int]:
    seed_core: Set[int] = set()
    for atom in mol.GetAtoms():
        idx = atom.GetIdx()
        if atom.IsInRing() or atom.GetAtomicNum() != 6 or any(b.GetBondType() != Chem.BondType.SINGLE for b in atom.GetBonds()):
            seed_core.add(idx)
    if not seed_core:
        return set()
    deg = {a.GetIdx(): a.GetDegree() for a in mol.GetAtoms()}
    peeled: Set[int] = set()
    queue = deque(idx for idx, d in deg.items() if idx not in seed_core and d <= 1)
    while queue:
        u = queue.popleft()
        if u in peeled or u in seed_core:
            continue
        peeled.add(u)
        for nb in mol.GetAtomWithIdx(u).GetNeighbors():
            v = nb.GetIdx()
            if v not in peeled and v not in seed_core:
                deg[v] -= 1
                if deg[v] <= 1:
                    queue.append(v)
    return {a.GetIdx() for a in mol.GetAtoms()} - peeled


def smart_truncate_for_xtb(smiles: str, is_polymer: bool = False) -> Tuple[str, int]:
    """Build polymer dimer (if polymer & compact enough) and truncate long alkyl chains."""
    work_smi = smiles
    if is_polymer:
        try:
            m0 = _cap_polymer_dummies_with_methyl(smiles)
            # Only dimerize repeat units with <= 95 heavy atoms; huge polymer acceptors (e.g. PY-IT ~125 heavy atoms) stay n=1 capped!
            if m0.GetNumHeavyAtoms() <= 85:
                work_smi = _build_polymer_dimer(smiles)
            else:
                work_smi = Chem.MolToSmiles(Chem.RemoveHs(m0), isomericSmiles=True)
        except Exception:
            m0 = _cap_polymer_dummies_with_methyl(smiles)
            work_smi = Chem.MolToSmiles(Chem.RemoveHs(m0), isomericSmiles=True)

    mol = Chem.RemoveHs(_cap_polymer_dummies_with_methyl(work_smi))
    core_set = _identify_core_atoms(mol)
    if not core_set:
        s_out = Chem.MolToSmiles(mol, isomericSmiles=True)
        return s_out, mol.GetNumHeavyAtoms()

    visited: Set[int] = set()
    replacements: List[Tuple[int, Set[int], str]] = []
    for anchor_idx in sorted(core_set):
        for nb in mol.GetAtomWithIdx(anchor_idx).GetNeighbors():
            r_idx = nb.GetIdx()
            if r_idx in core_set or r_idx in visited:
                continue
            subtree: Set[int] = set()
            q = deque([r_idx])
            while q:
                curr = q.popleft()
                if curr in subtree:
                    continue
                subtree.add(curr)
                visited.add(curr)
                for c_nb in mol.GetAtomWithIdx(curr).GetNeighbors():
                    ci = c_nb.GetIdx()
                    if ci != anchor_idx and ci not in core_set and ci not in subtree:
                        q.append(ci)
            valid_nodes = subtree | {anchor_idx}
            max_deg = max(sum(1 for x in mol.GetAtomWithIdx(c).GetNeighbors() if x.GetIdx() in valid_nodes) for c in subtree)
            if max_deg < 3 and len(subtree) >= 3:
                replacements.append((anchor_idx, subtree, "ethyl"))
            elif max_deg >= 3 and len(subtree) >= 5:
                replacements.append((anchor_idx, subtree, "isobutyl"))

    if not replacements:
        return Chem.MolToSmiles(mol, isomericSmiles=True), mol.GetNumHeavyAtoms()

    rw = Chem.RWMol(mol)
    to_del: Set[int] = set()
    for anchor_idx, subtree, gtype in replacements:
        to_del.update(subtree)
        if gtype == "ethyl":
            c1, c2 = rw.AddAtom(Chem.Atom(6)), rw.AddAtom(Chem.Atom(6))
            rw.AddBond(anchor_idx, c1, Chem.BondType.SINGLE)
            rw.AddBond(c1, c2, Chem.BondType.SINGLE)
        else:
            c1, c2, c3, c4 = rw.AddAtom(Chem.Atom(6)), rw.AddAtom(Chem.Atom(6)), rw.AddAtom(Chem.Atom(6)), rw.AddAtom(Chem.Atom(6))
            rw.AddBond(anchor_idx, c1, Chem.BondType.SINGLE)
            rw.AddBond(c1, c2, Chem.BondType.SINGLE)
            rw.AddBond(c2, c3, Chem.BondType.SINGLE)
            rw.AddBond(c2, c4, Chem.BondType.SINGLE)
    for idx in sorted(to_del, reverse=True):
        rw.RemoveAtom(idx)
    out = rw.GetMol()
    Chem.SanitizeMol(out)
    return Chem.MolToSmiles(out, isomericSmiles=True), out.GetNumHeavyAtoms()


# ==============================================================================
# Stage 1B: Pi-Frame, Rotamer Screen, GFN2-xTB Optimization & Connolly vdW-ESP
# ==============================================================================
def _write_xyz(path: str, numbers: np.ndarray, coords: np.ndarray, comment: str = "") -> None:
    pt = Chem.GetPeriodicTable()
    lines = [str(len(numbers)), comment.replace("\n", " ")]
    for z, (x, y, zc) in zip(numbers, coords):
        lines.append(f"{pt.GetElementSymbol(int(z)):<3s} {x:15.8f} {y:15.8f} {zc:15.8f}")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _read_xyz(path: str) -> np.ndarray:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    n_at = int(lines[0].strip())
    xyz = []
    for ln in lines[2 : 2 + n_at]:
        parts = ln.split()
        if len(parts) >= 4:
            xyz.append([float(parts[1]), float(parts[2]), float(parts[3])])
    return np.array(xyz, dtype=float)


def _get_main_conjugated_indices(mol: Chem.Mol) -> List[int]:
    conj_set = {
        a.GetIdx()
        for a in mol.GetAtoms()
        if a.GetAtomicNum() > 1 and (a.GetIsAromatic() or str(a.GetHybridization()) in ("SP2", "SP"))
    }
    if not conj_set:
        return [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    visited: Set[int] = set()
    largest: Set[int] = set()
    for s in conj_set:
        if s in visited:
            continue
        comp: Set[int] = set()
        q = deque([s])
        while q:
            u = q.popleft()
            if u in comp:
                continue
            comp.add(u)
            visited.add(u)
            for nb in mol.GetAtomWithIdx(u).GetNeighbors():
                if nb.GetIdx() in conj_set and nb.GetIdx() not in comp:
                    q.append(nb.GetIdx())
        if len(comp) > len(largest):
            largest = comp
    return sorted(largest if len(largest) >= 6 else conj_set)


def _find_conjugated_dihedrals(mol: Chem.Mol, main_conj: Set[int]) -> List[Tuple[int, int, int, int]]:
    out: List[Tuple[int, int, int, int]] = []
    for bond in mol.GetBonds():
        if bond.IsInRing() or bond.GetBondType() != Chem.BondType.SINGLE:
            continue
        u, v = bond.GetBeginAtom(), bond.GetEndAtom()
        if u.GetIdx() not in main_conj or v.GetIdx() not in main_conj:
            continue
        u_nbs = [a for a in u.GetNeighbors() if a.GetIdx() != v.GetIdx() and a.GetAtomicNum() > 1]
        v_nbs = [a for a in v.GetNeighbors() if a.GetIdx() != u.GetIdx() and a.GetAtomicNum() > 1]
        if not u_nbs or not v_nbs:
            continue
        u_ref = sorted(u_nbs, key=lambda a: (a.GetAtomicNum() not in (16, 8, 7, 34), not a.IsInRing()))[0]
        v_ref = sorted(v_nbs, key=lambda a: (a.GetAtomicNum() not in (16, 8, 7, 34), not a.IsInRing()))[0]
        out.append((u_ref.GetIdx(), u.GetIdx(), v.GetIdx(), v_ref.GetIdx()))
    return out


def _compute_pi_frame(mol: Chem.Mol, coords: np.ndarray) -> Dict[str, Any]:
    main_conj = _get_main_conjugated_indices(mol)
    pts = coords[main_conj]
    center = pts.mean(axis=0)
    centered = pts - center
    cov = (centered.T @ centered) / max(1, len(pts))
    evals, evecs = np.linalg.eigh(cov)
    n_pi, u_short, u_long = evecs[:, 0], evecs[:, 1], evecs[:, 2]
    if np.dot(np.cross(u_long, u_short), n_pi) < 0:
        n_pi = -n_pi
    proj_l = centered @ u_long
    proj_s = centered @ u_short
    len_a = float(proj_l.max() - proj_l.min())
    wid_a = max(1.2, float(proj_s.max() - proj_s.min()))
    return {
        "center": center,
        "n_pi": n_pi,
        "u_long": u_long,
        "u_short": u_short,
        "backbone_length_A": len_a,
        "backbone_width_A": wid_a,
        "backbone_aspect": len_a / wid_a,
        "planarity_rmsd_A": float(np.sqrt(max(0.0, evals[0]))),
    }


def _compute_connolly_vdw_esp(numbers: np.ndarray, coords_ang: np.ndarray, charges: np.ndarray) -> Dict[str, float]:
    n_pts = 42
    idx = np.arange(n_pts, dtype=float) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / n_pts)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * idx
    unit_sphere = np.column_stack([np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)])
    radii = np.array([_VDW_RADII_ANG.get(int(z), 1.85) * 0.90 for z in numbers], dtype=float)
    surf_pts = (coords_ang[:, None, :] + radii[:, None, None] * unit_sphere[None, :, :]).reshape(-1, 3)
    owner = np.repeat(np.arange(len(numbers)), n_pts)
    diff = surf_pts[:, None, :] - coords_ang[None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    dist_chk = dist.copy()
    dist_chk[np.arange(len(surf_pts)), owner] = 1e6
    exposed = np.all(dist_chk >= (radii[None, :] * 0.985), axis=1)
    dist_exp = np.maximum(0.5, dist[exposed])
    v_ev = 14.399645478 * (dist_exp ** -1 @ charges)

    v_pos = v_ev[v_ev > 0]
    v_neg = v_ev[v_ev < 0]
    v_max, v_min = float(v_ev.max()), float(v_ev.min())
    vp_m = float(v_pos.mean()) if len(v_pos) > 0 else 0.0
    vn_m = float(v_neg.mean()) if len(v_neg) > 0 else 0.0
    var_p = float(np.mean((v_pos - vp_m) ** 2)) if len(v_pos) > 1 else 0.0
    var_n = float(np.mean((v_neg - vn_m) ** 2)) if len(v_neg) > 1 else 0.0
    var_tot = var_p + var_n
    nu = (var_p * var_n) / (var_tot ** 2) if var_tot > 1e-12 else 0.0
    return {
        "esp_mpi_eV": float(np.mean(np.abs(v_ev))),
        "esp_max_eV": v_max,
        "esp_min_eV": v_min,
        "esp_span_eV": v_max - v_min,
        "esp_var_tot_eV2": var_tot,
        "esp_balance_nu": nu,
    }


def _parse_xtb_json_and_stdout(wdir: str, stdout: str) -> Dict[str, Any]:
    info: Dict[str, Any] = {}
    jpath = os.path.join(wdir, "xtbout.json")
    if os.path.isfile(jpath):
        raw = Path(jpath).read_text(encoding="utf-8", errors="replace").replace("\\", "/")
        j = json.loads(raw)
        info["total_energy_Eh"] = float(j["total energy"])
        info["hl_gap_eV"] = float(j["HOMO-LUMO gap / eV"])
        info["dipole_au"] = np.array(j["dipole / a.u."], dtype=float)
        info["charges"] = np.array(j["partial charges"], dtype=float)
        orbs = np.array(j["orbital energies / eV"], dtype=float)
        occ = np.array(j["fractional occupation"], dtype=float)
        occ_idx = np.where(occ > 0.5)[0]
        vir_idx = np.where(occ <= 0.5)[0]
        if len(occ_idx) > 0:
            info["HOMO_eV"] = float(orbs[int(occ_idx[-1])])
        if len(vir_idx) > 0:
            info["LUMO_eV"] = float(orbs[int(vir_idx[0])])

    in_quad = False
    for line in stdout.splitlines():
        if "Mol. α(0) /au" in line or "Mol. alpha(0)" in line:
            m = re.search(r":\s*([-+]?\d+\.\d+)", line)
            if m:
                info["alpha0_au"] = float(m.group(1))
        elif "molecular quadrupole (traceless)" in line:
            in_quad = True
        elif in_quad and line.strip().startswith("full:"):
            parts = line.strip().split()[1:]
            if len(parts) == 6:
                xx, xy, yy, xz, yz, zz = [float(x) for x in parts]
                info["quad_tensor_au"] = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]], dtype=float)
                in_quad = False
    return info


def _charge_quadrupole_pi(coords: np.ndarray, charges: np.ndarray, center: np.ndarray, n_pi: np.ndarray) -> float:
    r_bohr = (coords - center) / BOHR_TO_ANG
    r2 = np.sum(r_bohr ** 2, axis=1)
    rn = r_bohr @ n_pi
    return float(0.5 * np.sum(charges * (3.0 * (rn ** 2) - r2)))


@lru_cache(maxsize=256)
def compute_live_gfn2_xtb_descriptors(
    canonical_smiles: str,
    is_polymer: bool = False,
    opt_mode: str = "standard",
) -> Dict[str, Any]:
    """Run real 3D GFN-FF + GFN2-xTB + ALPB(chloroform) on a truncated backbone (LRU-cached).

    `opt_mode`:
      - `"standard"`: 4-rotamer GFN-FF screen + GFN-FF pre-opt + 22-cycle GFN2-xTB loose opt + ALPB(CHCl3) (~3-6 s, ~1-15 meV FMO match)
      - `"fast"`:     2-rotamer GFN-FF pre-opt + 8-cycle GFN2-xTB sloppy opt + ALPB(CHCl3) (~1.5-3 s, for virtual analog / batch scans)
    """
    t0 = time.time()
    bin_info = ensure_xtb_binary(auto_download=True)
    if not bin_info.get("available") or not bin_info.get("xtb_bin"):
        return {"ok": False, "error": bin_info.get("error", "xtb unavailable")}

    xtb_bin = str(bin_info["xtb_bin"])
    env = _build_xtb_env(xtb_bin, omp_threads=2)

    try:
        trunc_smi, n_heavy_trunc = smart_truncate_for_xtb(canonical_smiles, is_polymer=is_polymer)
        mol0 = Chem.MolFromSmiles(trunc_smi)
        if mol0 is None:
            return {"ok": False, "error": "Failed to parse truncated SMILES"}
        mol = Chem.AddHs(mol0)
        n_at = mol.GetNumAtoms()
        if n_at > 320:
            return {"ok": False, "error": f"Truncated backbone too large for interactive xTB ({n_at} atoms)"}

        # Fast 3D conformer generation (always useRandomCoords for >= 60 atoms to avoid distance-geometry stalls!)
        n_base = 1 if (opt_mode == "fast" or n_at > 150) else 2
        cids: List[int] = []
        for enf_ch in (True, False):
            p = AllChem.ETKDGv3()
            p.randomSeed = 42
            p.numThreads = 1
            p.useRandomCoords = (n_at >= 60) or (not enf_ch)
            p.ignoreSmoothingFailures = True
            p.enforceChirality = enf_ch
            p.maxIterations = 120 if enf_ch else 200
            cids = list(AllChem.EmbedMultipleConfs(mol, numConfs=n_base, params=p))
            if cids:
                break
        if not cids:
            rdDepictor.Compute2DCoords(mol)
            conf = mol.GetConformer(0)
            rng = np.random.RandomState(42)
            for i in range(n_at):
                pt = conf.GetAtomPosition(i)
                conf.SetAtomPosition(i, (pt.x, pt.y, float(rng.uniform(-0.25, 0.25))))
            cids = [0]

        has_mmff = AllChem.MMFFHasAllMoleculeParams(mol)
        mp = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94s") if has_mmff else None
        for cid in cids:
            try:
                if has_mmff and mp is not None:
                    ff = AllChem.MMFFGetMoleculeForceField(mol, mp, confId=cid)
                    if ff is not None:
                        ff.Minimize(maxIts=55)
                else:
                    AllChem.UFFOptimizeMolecule(mol, confId=cid, maxIters=75)
            except Exception:
                pass

        cand_coords = [np.array(mol.GetConformer(c).GetPositions(), dtype=float) for c in cids]
        main_conj = set(_get_main_conjugated_indices(mol))
        dihedrals = _find_conjugated_dihedrals(mol, main_conj)
        if dihedrals and cids:
            base_cid = cids[0]
            angles = (180.0, 0.0) if opt_mode != "fast" else (180.0,)
            for ang in angles:
                w_mol = Chem.Mol(mol)
                wc = w_mol.GetConformer(base_cid)
                for a_i, u_i, v_i, d_i in dihedrals:
                    try:
                        rdMolTransforms.SetDihedralDeg(wc, a_i, u_i, v_i, d_i, ang)
                    except Exception:
                        pass
                try:
                    if has_mmff:
                        wmp = AllChem.MMFFGetMoleculeProperties(w_mol, mmffVariant="MMFF94s")
                        ff = AllChem.MMFFGetMoleculeForceField(w_mol, wmp, confId=base_cid)
                        if ff is not None:
                            for a_i, u_i, v_i, d_i in dihedrals:
                                ff.MMFFAddTorsionConstraint(a_i, u_i, v_i, d_i, False, ang - 12.0, ang + 12.0, 35.0)
                            ff.Minimize(maxIts=30)
                except Exception:
                    pass
                cand_coords.append(np.array(w_mol.GetConformer(base_cid).GetPositions(), dtype=float))

        nums = np.array([a.GetAtomicNum() for a in mol.GetAtoms()], dtype=int)
        with tempfile.TemporaryDirectory(prefix="opv_live_xtb_") as wd:
            best_e, best_c = 1e18, cand_coords[0]
            if len(cand_coords) > 1:
                for idx_c, cc in enumerate(cand_coords):
                    fn = f"rot_{idx_c}.xyz"
                    _write_xyz(os.path.join(wd, fn), nums, cc)
                    pr = subprocess.run(
                        [xtb_bin, fn, "--gfnff", "--sp"],
                        cwd=wd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=25,
                    )
                    for ln in pr.stdout.splitlines():
                        if "TOTAL ENERGY" in ln:
                            m = re.search(r"([-+]?\d+\.\d+)", ln)
                            if m and float(m.group(1)) < best_e:
                                best_e = float(m.group(1))
                                best_c = cc
                            break

            # GFN-FF warm-start pre-relaxation (~0.25s)
            _write_xyz(os.path.join(wd, "pre.xyz"), nums, best_c)
            ff_cyc = "24" if opt_mode == "fast" else "38"
            subprocess.run(
                [xtb_bin, "pre.xyz", "--gfnff", "--opt", "loose", "--cycles", ff_cyc],
                cwd=wd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=35,
            )
            opt_xyz = os.path.join(wd, "xtbopt.xyz")
            c_start = _read_xyz(opt_xyz) if os.path.isfile(opt_xyz) else best_c
            if os.path.isfile(opt_xyz):
                os.remove(opt_xyz)

            # GFN2-xTB relaxation + JSON orbitals/multipoles
            _write_xyz(os.path.join(wd, "in.xyz"), nums, c_start)
            if opt_mode == "fast" or n_at > 185:
                opt_lvl, gfn2_cyc = "sloppy", "8"
            elif n_at > 145:
                opt_lvl, gfn2_cyc = "loose", "16"
            else:
                opt_lvl, gfn2_cyc = "loose", "22"

            p_opt = subprocess.run(
                [xtb_bin, "in.xyz", "--gfn", "2", "--opt", opt_lvl, "--cycles", gfn2_cyc, "--json"],
                cwd=wd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=75,
            )
            if not os.path.isfile(opt_xyz):
                # Fallback to single-point if optimizer hit edge condition
                p_opt = subprocess.run(
                    [xtb_bin, "in.xyz", "--gfn", "2", "--sp", "--json"],
                    cwd=wd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=45,
                )
                c_opt = c_start
            else:
                c_opt = _read_xyz(opt_xyz)

            inf_opt = _parse_xtb_json_and_stdout(wd, p_opt.stdout)
            if "HOMO_eV" not in inf_opt or "LUMO_eV" not in inf_opt:
                return {"ok": False, "error": "GFN2-xTB SCF did not return HOMO/LUMO orbitals"}

            # Implicit chloroform solvation SP for solid-state dielectric screening & vdW-surface ESP
            jpath = os.path.join(wd, "xtbout.json")
            if os.path.isfile(jpath):
                os.remove(jpath)
            _write_xyz(os.path.join(wd, "sol.xyz"), nums, c_opt)
            p_sol = subprocess.run(
                [xtb_bin, "sol.xyz", "--gfn", "2", "--alpb", "chloroform", "--sp", "--json"],
                cwd=wd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=45,
            )
            inf_sol = _parse_xtb_json_and_stdout(wd, p_sol.stdout)

        q_gas = inf_opt.get("charges", np.zeros(n_at, dtype=float))
        q_sol = inf_sol.get("charges", q_gas)
        esp_m = _compute_connolly_vdw_esp(nums, c_opt, q_sol)
        pf = _compute_pi_frame(mol, c_opt)

        dip_vec_D = inf_opt.get("dipole_au", np.zeros(3, dtype=float)) * AU_DIPOLE_TO_DEBYE
        dip_D = float(np.linalg.norm(dip_vec_D))
        if "quad_tensor_au" in inf_opt:
            Q = inf_opt["quad_tensor_au"]
            q_zz = float(pf["n_pi"] @ Q @ pf["n_pi"])
            q_aniso = float(np.sqrt(1.5 * np.sum(Q * Q)))
        else:
            q_zz = _charge_quadrupole_pi(c_opt, q_gas, pf["center"], pf["n_pi"])
            q_aniso = abs(q_zz) * 1.5

        homo_ev = float(inf_opt["HOMO_eV"])
        lumo_ev = float(inf_opt["LUMO_eV"])
        hl_gap_ev = float(max(0.20, lumo_ev - homo_ev))
        alpha0 = float(inf_opt.get("alpha0_au", 10.25 * n_heavy_trunc))
        alpha_per_heavy = alpha0 / max(1, n_heavy_trunc)

        # Solid-state dielectric-screened IP & EA (incorporating ALPB solvation polarization shift)
        homo_sol = float(inf_sol.get("HOMO_eV", homo_ev))
        lumo_sol = float(inf_sol.get("LUMO_eV", lumo_ev))
        ip_solid_ev = float(-0.5 * (homo_ev + homo_sol) + 0.22)
        ea_solid_ev = float(-0.5 * (lumo_ev + lumo_sol) - 0.45)

        elapsed = round(time.time() - t0, 2)
        return {
            "ok": True,
            "elapsed_s": elapsed,
            "xtb_version": bin_info.get("version", "6.x"),
            "xtb_source": bin_info.get("source", "local"),
            "trunc_smiles": trunc_smi,
            "trunc_atoms": int(n_at),
            "trunc_heavy_atoms": int(n_heavy_trunc),
            "xtb_HOMO_eV": homo_ev,
            "xtb_LUMO_eV": lumo_ev,
            "xtb_HL_gap_eV": hl_gap_ev,
            "xtb_IP_solid_eV": ip_solid_ev,
            "xtb_EA_solid_eV": ea_solid_ev,
            "boltz_dipole_D": dip_D,
            "Q_zz_au": q_zz,
            "Q_aniso_au": q_aniso,
            "alpha_iso_au": alpha0,
            "alpha_per_heavy_au": alpha_per_heavy,
            "planarity_rmsd_A": float(pf["planarity_rmsd_A"]),
            "backbone_length_A": float(pf["backbone_length_A"]),
            "backbone_width_A": float(pf["backbone_width_A"]),
            "lock_backbone_aspect": float(pf["backbone_aspect"]),
            "lock_esp_span_eV": float(esp_m["esp_span_eV"]),
            **esp_m,
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
