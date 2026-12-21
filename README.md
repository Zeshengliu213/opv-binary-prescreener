# ☀️ OPV Binary Solar Cell Prescreener (`v5` Full Physics + Morgan FP + Image OCSR)

Interactive **Streamlit** web application for binary organic solar cell (OPV) prescreening directly from **uploaded chemical structure images (`.png` / `.jpg`)** or **Donor + Acceptor SMILES**.

## What's New in `v5`
- **Chemical Structure Image Upload (OCSR)**: Upload Donor and/or Acceptor structure images directly; automatically converts images to canonical SMILES via the DECIMER Cloud OCSR API with side-by-side 2D RDKit verification and editable SMILES.
- **Full `233-D` Physics + `32-D` Morgan-SVD Ensemble (`265-D` total)**: Trained on **1,944** clean binary NFA/all-polymer OPV devices (including 205 devices $\ge 18\%$ and 20 champion devices $\ge 20\%$ from 2024–2026 literature), fusing:
  - `GFN2-xTB` / `sTDA` / quadrupole $Q_{zz}$ / surface ESP / `VL_shift` / `AIMNet2` descriptors (`146-D`)
  - `v5` full-sidechain thermodynamics (CED, Hansen $\delta_D/\delta_P/\delta_H$, surface tension $\gamma$, Spinodal $\chi_{DA}$) & A100 `AIMNet2` dynamic annealing ML-MD (`87-D`)
  - `32-D` Morgan-SVD structural fingerprints
- **3-Regime Process Calibration**: Switch between **Modern 2024–2026 SAM/LBL Frontier**, **Historical Literature Mean**, and **As-Cast / Conservative**.

## Verified Zero-Leakage Benchmarks (`N = 1,944`)
- **5-Fold Pair-Group CV**: `PCE R² = 0.8000`, `MAE = 1.775%`, `Spearman = 0.8681`, `FF R² = 0.6124`
- **5-Fold Unseen-Acceptor CV**: `PCE R² = 0.7800`, `MAE = 1.872%`, `FF R² = 0.5411`
- **5-Fold Unseen-Donor CV**: `PCE R² = 0.7116`, `MAE = 2.302%`, `FF R² = 0.4624`
- **Strict 2026 Future Blind Test (`N = 82`, 0 DOI overlap)**: Frontier `PCE MAE = 0.970%`, `Bias = -0.088%`, `FF MAE = 0.0234`

## Quick Start (Local)
```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```
