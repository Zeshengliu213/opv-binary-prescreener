# -*- coding: utf-8 -*-
"""Zero-dependency Streamlit Component for Ctrl+V Clipboard Screenshot Paste, Drag-Drop & Interactive Crop."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import streamlit.components.v1 as components

_COMP_DIR = Path(__file__).resolve().parent
_paste_crop_component = components.declare_component("opv_paste_crop_box", path=str(_COMP_DIR))


def paste_or_crop_screenshot_box(
    slot_key: str = "acceptor",
    title: str = "按 Ctrl+V 直接粘贴受体结构截图（支持拖拽上传 & 鼠标框选裁剪单分子）",
    accent_color: str = "#d24723",
    key: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Render an interactive clipboard-paste + file-drop + drag-crop image box.

    Returns a dict `{"image_b64": "data:image/png;base64,...", "ts": int, "mode": "full"|"crop"}`
    whenever the user pastes/uploads an image or applies a crop, or None initially.
    """
    return _paste_crop_component(
        slot_key=slot_key,
        title=title,
        accent_color=accent_color,
        key=key,
        default=None,
    )
