# OPV Binary Solar Cell Prescreener (`v4`)

An open-source, interactive **Streamlit** web application for instant, structure-only prescreening of binary organic solar cells (OPVs) into four practical efficiency tiers (`<10%`, `10–14%`, `14–18%`, `18–22%`), alongside `Voc`, `Jsc`, `FF`, Tanimoto applicability-domain checks, and physical/chemical-lock diagnostics.

## Live Deployment (Free — Streamlit Community Cloud)

1. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
2. Click **New app** → choose repository **`Zeshengliu213/opv-binary-prescreener`**, branch **`main`**, main file **`streamlit_app.py`**.
3. Click **Deploy!** to get a permanent public URL.

## Run Locally

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Model Modes

- **Instant Web Mode (`model_bundle.joblib`)**: Zero-leakage `LightGBM + ExtraTrees` ensemble trained on `2,756` clean non-shorted binary OPV devices (`FF >= 0.45`, `Jsc >= 6.0 mA/cm²`, PCE up to `20.42%`) using RDKit-2D physicochemical/non-covalent lock descriptors + Morgan-SVD (~0.2 s/pair, no external quantum binaries required). 5-Fold CV: `MAE = 1.423%`, `R² = 0.7645`, 4-bin exact accuracy `85.9%`, ±1-bin `99.2%`.
- **Full Quantum Physics Mode (Google Colab / HPC)**: `147` zero-missingness `GFN2-xTB + sTDA + Q_zz/ESP + AIMNet2 MLIP` features trained across `v4` (`3,868` total / `2,756` clean binary states, `Unseen-Acceptor R² = 0.722` on full binary and `0.718` on NFA+AllPoly, outperforming pure Morgan-SVD by `+0.029` to `+0.051 R²`).

*Note: All bundled examples are published literature benchmarks (`PM6:Y6`, `PM6:L8-BO`).*
