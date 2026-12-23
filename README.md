# ☀️ OPV Binary Solar Cell Prescreener & Photophysics Workbench (`V9.1 · Live GFN2-xTB`)

Interactive **Streamlit** web application for binary organic solar cell (OPV) prescreening and photophysical diagnosis:
- **Search Donors by Common Name or Alias (`806+` Donors)**: Instant 1-click chips and type-ahead search for `PM6` (`PBDB-T-2F`), `D18`, `D18-Cl`, `PTQ10`, `PBQx-TF`, `PM7` (`PBDB-T-2Cl`), `PBDB-T` (`PCE12`), `PTB7-Th` (`PCE10`), `J71`, `FTAZ`, `L68`, `P3HT`, `BTR-Cl`, `DRCN5T`, etc., plus **Auto-Match Best Complementary Donor** mode.
- **Direct Clipboard Screenshot Paste (`Ctrl+V`) & Interactive Crop for Acceptors**: Paste literature chemical structure screenshots directly from clipboard (`Win+Shift+S` / Snipaste / WeChat / macOS screenshot), drag to crop a single acceptor from multi-molecule figures, automatically strip colored paper backgrounds & pastel ring shading, and recognize SMILES via OCSR (or search `1,419+` library acceptors by name).
- **Live On-the-Fly 3D `GFN2-xTB + ALPB(CHCl₃)` Semiempirical Quantum Chemistry for Unseen Molecules**:
  - Automatically discovers local `xtb` or provisions Grimme Lab's official self-contained static Linux/macOS/Windows `xtb` release into `/tmp/opv_xtb_runtime` on Streamlit Community Cloud.
  - Performs steric-preserving alkyl truncation, `GFN-FF` conjugated-dihedral rotamer pre-relaxation, `GFN2-xTB` geometry optimization, and implicit chloroform `ALPB` solvation + Connolly vdW-surface ESP (`HOMO`, `LUMO`, `HL_gap`, dipole $\mu$, $\pi$-normal quadrupole $Q_{zz}$, polarizability $\alpha$, `MPI`, GIPF $\sigma_{\text{tot}}^2$, $\nu$) in ~3–7 s per new molecule with LRU caching.
- **Comprehensive Photophysics & Morphology Workbench (`292-D V9.1` Partner-Deconfounded Multi-Gate Pure-Physics, `N = 3,692` Binary Devices)**:
  - Side-by-side **3-Regime Process Calibration** (`Modern 2024–2026 2PACz SAM/LBL` vs `Standard 80–110 °C TA` vs `As-Cast`) + **Calibrated Ordinal High-Tier Guard (`P(≥10%)`, `P(≥14%)`, `P(≥18%)`)**
  - **5-Gate & Structural-Cliff Physical Diagnostics** (3D terminal `=C(CN)2` percolation & broken-Knoevenagel/extended-polyene/outer-IC steric guards, Channel-II Marcus hole transfer & core wedge, portable BigSolDB + Yalkowsky crystal solubility & solvent $R_a$, Type-II LUMO driving force, core ketone electron trap)
  - Interactive Plotly **1-Sun AM1.5G $J\text{–}V$ Curves**, **Solid-State FMO & Interfacial Dipole ($\Delta V_L$) Alignment**, and **6-Axis Compatibility Radar**
  - **Top-16 Complementary Partner Leaderboard**, **Top-12 Nearest Real Experimental Literature Devices** with 2D structure gallery, **Virtual IC Endgroup Halogenation/Methylation Scanner**, **Full 292-D Physics Inspector & CSV/JSON Export**, and **Batch High-Throughput SMILES Screening**.

## Quick Start (Local)
```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```
