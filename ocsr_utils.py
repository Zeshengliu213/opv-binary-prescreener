# -*- coding: utf-8 -*-
"""Paper-Grade Chemical Screenshot Preprocessor (De-shading + Upscaling) & Multi-Pass OCSR + 2D SVG Renderer."""
from __future__ import annotations

import base64
import io
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps
import requests
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

try:
    rdDepictor.SetPreferCoordGen(True)
except Exception:
    pass

DECIMER_UPLOAD_URL = "https://api.naturalproducts.net/latest/ocsr/process-upload"


def decode_data_url_to_bytes(data_url_or_b64: str) -> bytes:
    s = str(data_url_or_b64 or "").strip()
    if "," in s and s.startswith("data:"):
        s = s.split(",", 1)[1]
    return base64.b64decode(s)


def preprocess_paper_screenshot(image_bytes: bytes) -> Tuple[bytes, bytes, Image.Image, Dict]:
    """Strip colored journal figure boxes & pastel ring highlights, invert dark-mode screenshots,
    crop tight ink bounds, and super-upscale low-res thumbnails for high-accuracy OCSR.

    Returns `(clean_png_bytes, raw_padded_png_bytes, clean_preview_pil, meta_dict)`.
    """
    img = Image.open(io.BytesIO(image_bytes))
    orig_w, orig_h = img.size
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        white_bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        white_bg.alpha_composite(rgba)
        rgb = white_bg.convert("RGB")
    else:
        rgb = img.convert("RGB")

    # Raw padded PNG fallback
    raw_pad = ImageOps.expand(rgb, border=20, fill=(255, 255, 255))
    raw_buf = io.BytesIO()
    raw_pad.save(raw_buf, format="PNG")
    raw_png_bytes = raw_buf.getvalue()

    max_s0 = max(rgb.width, rgb.height)
    if max_s0 > 1350:
        sc0 = 1200.0 / max_s0
        rgb = rgb.resize((max(32, int(rgb.width * sc0)), max(32, int(rgb.height * sc0))), Image.Resampling.LANCZOS)

    arr = np.asarray(rgb, dtype=np.float32)
    border_pixels = np.concatenate([arr[0, :, :], arr[-1, :, :], arr[:, 0, :], arr[:, -1, :]], axis=0)

    was_inverted = False
    if float(np.median(border_pixels.mean(axis=1))) < 105.0:
        rgb = ImageOps.invert(rgb)
        arr = np.asarray(rgb, dtype=np.float32)
        border_pixels = np.concatenate([arr[0, :, :], arr[-1, :, :], arr[:, 0, :], arr[:, -1, :]], axis=0)
        was_inverted = True

    border_min_p30 = float(np.percentile(border_pixels.min(axis=1), 30))
    chroma = arr.max(axis=2) - arr.min(axis=2)
    mean_ch = arr.mean(axis=2)
    pastel_frac = float(np.mean((mean_ch > 120.0) & (chroma > 13.0)))
    needs_deshade = (border_min_p30 < 246.0) or (pastel_frac > 0.012)

    h0, w0 = arr.shape[:2]
    if needs_deshade:
        arr_u8 = np.clip(arr, 0, 255).astype(np.uint8)
        k = int(np.clip(round(min(h0, w0) * 0.18), 15, 37)) | 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        bg_raw = cv2.morphologyEx(arr_u8, cv2.MORPH_CLOSE, kernel).astype(np.float32)
        bg_rgb = cv2.GaussianBlur(np.maximum(bg_raw, 165.0), (0, 0), sigmaX=max(2.5, k * 0.30))
        norm_rgb = np.clip(arr / np.maximum(bg_rgb, 1.0) * 255.0, 0.0, 255.0)
        ink_gray = norm_rgb.min(axis=2)
        stretched = np.where(
            ink_gray > 194.0,
            255.0,
            np.clip((ink_gray - 30.0) * (255.0 / 164.0), 0.0, 255.0),
        ).astype(np.uint8)

        # Strip tiny cut-off border specks
        ink_bin = (stretched < 205).astype(np.uint8)
        num_l, labels, stats, _ = cv2.connectedComponentsWithStats(ink_bin)
        for lid in range(1, num_l):
            x, y, cw, ch, area = stats[lid]
            touches_tb = (y == 0) or (y + ch >= h0)
            touches_lr = (x == 0) or (x + cw >= w0)
            if (touches_tb and ch < h0 * 0.22 and area < max(20, int(0.006 * h0 * w0))) or (
                touches_lr and cw < w0 * 0.10 and ch < h0 * 0.22 and area < max(20, int(0.005 * h0 * w0))
            ):
                stretched[labels == lid] = 255

        work_rgb = cv2.cvtColor(stretched, cv2.COLOR_GRAY2RGB)
        gray_for_crop = stretched
    else:
        work_rgb = np.clip(arr, 0, 255).astype(np.uint8)
        gray_for_crop = work_rgb.min(axis=2)

    ink_mask = gray_for_crop < 236
    if np.any(ink_mask):
        ys, xs = np.where(ink_mask)
        y0, y1 = max(0, int(ys.min()) - 6), min(work_rgb.shape[0], int(ys.max()) + 7)
        x0, x1 = max(0, int(xs.min()) - 6), min(work_rgb.shape[1], int(xs.max()) + 7)
        work_rgb = work_rgb[y0:y1, x0:x1]

    ch_now, cw_now = work_rgb.shape[:2]
    max_now = max(ch_now, cw_now)
    upscale = 1.0
    if max_now < 780:
        upscale = min(3.8, 880.0 / max(16.0, float(max_now)))
        work_rgb = cv2.resize(
            work_rgb,
            (max(48, int(round(cw_now * upscale))), max(48, int(round(ch_now * upscale)))),
            interpolation=cv2.INTER_CUBIC,
        )
        blur = cv2.GaussianBlur(work_rgb, (0, 0), sigmaX=0.95)
        work_rgb = cv2.addWeighted(work_rgb, 1.20, blur, -0.20, 0)

    padded_rgb = cv2.copyMakeBorder(work_rgb, 26, 26, 26, 26, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    clean_pil = Image.fromarray(padded_rgb)
    clean_buf = io.BytesIO()
    clean_pil.save(clean_buf, format="PNG")

    meta = {
        "orig_size": f"{orig_w}×{orig_h}",
        "deshaded": bool(needs_deshade),
        "dark_inverted": bool(was_inverted),
        "upscale": round(float(upscale), 2),
    }
    return clean_buf.getvalue(), raw_png_bytes, clean_pil, meta


def _extract_best_smiles_candidates(raw_smiles_payload) -> List[Tuple[int, str]]:
    if not raw_smiles_payload:
        return []
    items = [raw_smiles_payload] if isinstance(raw_smiles_payload, str) else list(raw_smiles_payload)
    cands: List[Tuple[int, str]] = []
    for s in items:
        s_clean = str(s or "").strip()
        if not s_clean:
            continue
        # Handle disconnected dot-separated fragments (e.g. detached label OCR fragment + main NFA core)
        parts = [p.strip() for p in s_clean.split(".") if p.strip()]
        for part in [s_clean] + (parts if len(parts) > 1 else []):
            if "." in part and len(parts) > 1:
                continue
            m = Chem.MolFromSmiles(part)
            if m is not None and m.GetNumHeavyAtoms() >= 4:
                cands.append((m.GetNumHeavyAtoms(), Chem.MolToSmiles(m, canonical=True)))
    cands.sort(key=lambda x: x[0], reverse=True)
    dedup: List[Tuple[int, str]] = []
    seen = set()
    for ha, sm in cands:
        if sm not in seen:
            seen.add(sm)
            dedup.append((ha, sm))
    return dedup


def _query_decimer(png_bytes: bytes) -> Tuple[List[Tuple[int, str]], Optional[str]]:
    try:
        resp = requests.post(
            DECIMER_UPLOAD_URL,
            files={"file": ("structure.png", io.BytesIO(png_bytes), "image/png")},
            timeout=55,
        )
        if resp.status_code != 200:
            return [], f"OCSR 云端服务返回 HTTP {resp.status_code}"
        payload = resp.json()
        cands = _extract_best_smiles_candidates(payload.get("smiles"))
        return cands, None
    except Exception as exc:
        return [], f"OCSR 网络请求异常: {exc}"


def recognize_structure_screenshot(image_bytes: bytes) -> Tuple[Optional[str], Image.Image, str, Dict]:
    """Run paper-grade preprocessing + two-stage OCSR (de-shaded clean pass + raw fallback)."""
    clean_png, raw_png, clean_pil, meta = preprocess_paper_screenshot(image_bytes)

    cands_clean, err1 = _query_decimer(clean_png)
    best_clean_ha = cands_clean[0][0] if cands_clean else 0

    # If de-shading was applied and yielded a suspiciously small fragment (<20 heavy atoms), cross-check raw padded image
    if best_clean_ha < 20 and meta.get("deshaded"):
        cands_raw, err2 = _query_decimer(raw_png)
        best_raw_ha = cands_raw[0][0] if cands_raw else 0
        if best_raw_ha > best_clean_ha:
            cands_clean = cands_raw
            err1 = err2

    if not cands_clean:
        msg = err1 or "未能从截图中还原有效分子拓扑（建议在预览框中拖拽框选单个分子结构后重试，或检查缩写基团）。"
        return None, clean_pil, msg, meta

    best_ha, best_smi = cands_clean[0]
    tags = []
    if meta.get("deshaded"):
        tags.append("自动去除论文彩色底纹/色块")
    if meta.get("dark_inverted"):
        tags.append("深色背景反色")
    if meta.get("upscale", 1.0) > 1.15:
        tags.append(f"{meta['upscale']}× 超分锐化")
    tag_str = f"（已执行 {' + '.join(tags)}）" if tags else ""
    return best_smi, clean_pil, f"结构截图识别成功：共还原 {best_ha} 个重原子{tag_str}", meta


from functools import lru_cache


@lru_cache(maxsize=512)
def render_smiles_svg(smiles: str, width: int = 500, height: int = 270) -> str:
    """Cached publication-crisp ChemDraw-like 2D SVG renderer keyed by canonical SMILES."""
    mol = Chem.MolFromSmiles(str(smiles or ""))
    if mol is None:
        return ""
    m_draw = Chem.Mol(mol)
    try:
        Chem.Kekulize(m_draw, clearAromaticFlags=True)
    except Exception:
        m_draw = Chem.Mol(mol)
    try:
        rdDepictor.Compute2DCoords(m_draw)
    except Exception:
        pass
    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    opts = drawer.drawOptions()
    opts.bondLineWidth = 1.9
    opts.padding = 0.06
    opts.additionalAtomLabelPadding = 0.08
    drawer.DrawMolecule(m_draw)
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def render_mol_svg(mol: Chem.Mol, width: int = 500, height: int = 270) -> str:
    """Render publication-crisp ChemDraw-like 2D SVG with CoordGen coordinates (LRU-cached)."""
    if mol is None:
        return ""
    return render_smiles_svg(Chem.MolToSmiles(mol, canonical=True), width=width, height=height)
