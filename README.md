# ☀️ OPV Binary Solar Cell Prescreener (`V8` Dual-Gate Pure Physics + Image OCSR)

Interactive **Streamlit** web application for binary organic solar cell (OPV) prescreening directly from **uploaded chemical structure images (`.png` / `.jpg`)** or **Donor + Acceptor SMILES**.

## What's New in `V8`
- **Dual-Gate Pure-Physics Feature Set (`267-D`, ZERO Morgan FP in Predictor)**: Trained on **3,692** clean binary NFA OPV devices (931 unique donors, 1,518 unique acceptors), integrating:
  - `GFN2-xTB` / `sTDA` / quadrupole $Q_{zz}$ / surface ESP / `VL_shift` / `AIMNet2` quantum-electrostatic descriptors
  - `v5` full-sidechain thermodynamics (CED, Hansen $\delta_D/\delta_P/\delta_H$, surface tension $\gamma$, Spinodal $\chi_{DA}$) & ML-MD morphology
  - **V7 Yalkowsky Crystal-Solubility Gate** (`crystal_solubility_physics.py`) — detects insoluble rigid polycyclic precipitation cliffs (e.g. `PM6:1-7` 0.45% PCE)
  - **V8 Hole-Transfer / Core-Pocket Gate** (`hole_transfer_physics.py`) — detects ortho-EDG hole-transfer collapse cliffs (e.g. `PM6:F3` 2.21% PCE)
- **Chemical Structure Image Upload (OCSR)**: Upload Donor and/or Acceptor structure images directly via DECIMER Cloud OCSR API with side-by-side 2D RDKit verification.
- **3-Regime Process Calibration**: Switch between **Modern 2024–2026 SAM/LBL Frontier**, **Historical Literature Mean**, and **As-Cast / Conservative**.

## Verified Zero-Leakage Benchmarks (`N = 3,692`, 5-Fold Unseen-Acceptor Murcko Scaffold CV)
- **V8 Mean Head**: `PCE MAE = 2.322%`, `MedAE = 1.805%`, `R² = 0.6005`, `Spearman = 0.7635`, `Voc MAE = 62.4 mV`, `FF R² = 0.4051`, `Fail/Work ROC-AUC = 0.8631`
- **V8 Frontier Head**: `High (>=18%) MAE = 1.709%`, `Bias = -1.607%`, `Recall (pred >= 16.5%) = 73.9%`

## Quick Start (Local)
```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```
