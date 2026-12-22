# -*- coding: utf-8 -*-
"""Interactive Publication-Grade Plotly Scientific Visualizations for OPV Binary Prescreener."""
from __future__ import annotations

import math
from typing import Dict, List

import numpy as np
import pandas as pd
import plotly.graph_objects as go


def simulate_jv_curve(voc: float, jsc: float, ff: float, n_pts: int = 85) -> Dict[str, np.ndarray]:
    """Generate realistic 1-diode photovoltaic J-V and power density P-V curves matching (Voc, Jsc, FF)."""
    voc = max(0.20, float(voc))
    jsc = max(0.40, float(jsc))
    ff = float(np.clip(ff, 0.27, 0.865))

    lo, hi = 1.25, 30.0
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        u = np.linspace(0.0, 1.0, 220)
        ff_est = float(np.max(u * (1.0 - np.power(u, mid))))
        if ff_est < ff:
            lo = mid
        else:
            hi = mid
    m = 0.5 * (lo + hi)

    v = np.linspace(0.0, voc * 1.04, n_pts)
    u = v / voc
    j = np.where(u <= 1.0, jsc * (1.0 - np.power(np.minimum(u, 1.0), m)), -jsc * m * (u - 1.0))
    p = np.maximum(0.0, v * j)
    mpp_i = int(np.argmax(p))
    return {
        "v": v,
        "j": j,
        "p": p,
        "v_mpp": float(v[mpp_i]),
        "j_mpp": float(j[mpp_i]),
        "p_mpp": float(p[mpp_i]),
    }


def make_jv_figure(regimes: Dict[str, Dict], active_key: str) -> go.Figure:
    """Plot 1-Sun AM1.5G J-V curves across Modern SAM/LBL, Standard TA, and As-Cast regimes."""
    fig = go.Figure()

    styles = [
        ("modern", "现代冠军工艺 (2PACz / LBL / 固体添加剂)", "#d24723", "solid", 3.2),
        ("standard", "常规热退火工艺 (80–110 °C TA)", "#0b6b68", "dash", 2.4),
        ("as_cast", "As-Cast (未退火旋涂原膜)", "#64748b", "dot", 2.0),
    ]

    max_v = 1.05
    max_j = 24.0
    active_curve = None
    for key, label, color, dash, width in styles:
        rg = regimes.get(key)
        if not rg:
            continue
        c = simulate_jv_curve(rg["Voc"], rg["Jsc"], rg["FF"])
        max_v = max(max_v, rg["Voc"] * 1.10)
        max_j = max(max_j, rg["Jsc"] * 1.14)
        is_act = key == active_key
        if is_act:
            active_curve = (c, color, rg)
        fig.add_trace(
            go.Scatter(
                x=c["v"],
                y=c["j"],
                mode="lines",
                name=f"{label} ({rg['PCE']:.2f}%)",
                line=dict(color=color, width=width + (0.7 if is_act else 0.0), dash=dash),
                hovertemplate="V = %{x:.3f} V<br>J = %{y:.2f} mA/cm²<br>P = %{customdata:.2f} mW/cm²<extra></extra>",
                customdata=c["p"],
            )
        )

    if active_curve is not None:
        c, color, rg = active_curve
        # Shaded MPP fill factor rectangle
        fig.add_shape(
            type="rect",
            x0=0,
            y0=0,
            x1=c["v_mpp"],
            y1=c["j_mpp"],
            fillcolor="rgba(210, 71, 35, 0.09)" if active_key == "modern" else "rgba(11, 107, 104, 0.09)",
            line=dict(color=color, width=1, dash="dot"),
        )
        fig.add_trace(
            go.Scatter(
                x=[c["v_mpp"]],
                y=[c["j_mpp"]],
                mode="markers+text",
                name=f"最大功率点 MPP ({rg['PCE']:.2f}%)",
                marker=dict(size=10, color=color, symbol="diamond", line=dict(width=1.5, color="#ffffff")),
                text=[f"MPP: {c['v_mpp']:.2f}V, {c['j_mpp']:.1f}mA/cm²"],
                textposition="bottom left",
                textfont=dict(size=11, color=color),
                showlegend=False,
            )
        )

    fig.update_layout(
        title=dict(text="模拟 1-Sun AM1.5G J–V 特性曲线（三工艺对比）", font=dict(size=14)),
        xaxis=dict(title="偏置电压 Voltage V (V)", range=[0, round(max_v, 2)], zeroline=True, gridcolor="#eef2f6"),
        yaxis=dict(title="电流密度 J (mA · cm⁻²)", range=[0, round(max_j, 1)], zeroline=True, gridcolor="#eef2f6"),
        template="plotly_white",
        height=345,
        margin=dict(l=52, r=20, t=44, b=46),
        legend=dict(orientation="h", yanchor="bottom", y=-0.34, xanchor="left", x=0, font=dict(size=11)),
    )
    return fig


def make_energy_alignment_figure(ea: Dict[str, float], d_name: str, a_name: str) -> go.Figure:
    """Plot Solid-State Frontier Orbital Energy Alignment (HOMO/LUMO + Interfacial Dipole VL_shift)."""
    hd, ld = float(ea["HOMO_D"]), float(ea["LUMO_D"])
    ha, la = float(ea["HOMO_A"]), float(ea["LUMO_A"])
    vl = float(ea["VL_shift"])
    dlumo = ld - la
    dhomo = hd - ha

    fig = go.Figure()

    # Donor Bandgap Block
    fig.add_shape(
        type="rect", x0=0.55, x1=1.45, y0=hd, y1=ld,
        fillcolor="rgba(11, 107, 104, 0.14)", line=dict(color="#0b6b68", width=2),
    )
    fig.add_shape(type="line", x0=0.50, x1=1.50, y0=ld, y1=ld, line=dict(color="#0b6b68", width=4))
    fig.add_shape(type="line", x0=0.50, x1=1.50, y0=hd, y1=hd, line=dict(color="#0b6b68", width=4))

    # Acceptor Bandgap Block
    fig.add_shape(
        type="rect", x0=2.35, x1=3.25, y0=ha, y1=la,
        fillcolor="rgba(210, 71, 35, 0.14)", line=dict(color="#d24723", width=2),
    )
    fig.add_shape(type="line", x0=2.30, x1=3.30, y0=la, y1=la, line=dict(color="#d24723", width=4))
    fig.add_shape(type="line", x0=2.30, x1=3.30, y0=ha, y1=ha, line=dict(color="#d24723", width=4))

    # Dashed CT diagonal & offset lines
    fig.add_shape(type="line", x0=1.48, x1=2.32, y0=hd, y1=la, line=dict(color="#b7791f", width=2, dash="dot"))
    fig.add_shape(type="line", x0=1.48, x1=2.32, y0=ld, y1=la, line=dict(color="#64748b", width=1.3, dash="dash"))
    fig.add_shape(type="line", x0=1.48, x1=2.32, y0=hd, y1=ha, line=dict(color="#64748b", width=1.3, dash="dash"))

    d_short = (d_name[:15] + "…") if len(d_name) > 16 else d_name
    a_short = (a_name[:15] + "…") if len(a_name) > 16 else a_name

    annots = [
        dict(x=1.0, y=ld + 0.14, text=f"<b>LUMO<sub>D</sub>: {ld:.2f} eV</b>", showarrow=False, font=dict(color="#0b6b68", size=11.5)),
        dict(x=1.0, y=hd - 0.16, text=f"<b>HOMO<sub>D</sub>: {hd:.2f} eV</b>", showarrow=False, font=dict(color="#0b6b68", size=11.5)),
        dict(x=1.0, y=(hd + ld) / 2, text=f"<b>{d_short}</b><br>E<sub>g</sub>={ld-hd:.2f} eV", showarrow=False, font=dict(color="#0b6b68", size=11)),
        dict(x=2.8, y=la + 0.14, text=f"<b>LUMO<sub>A</sub>: {la:.2f} eV</b>", showarrow=False, font=dict(color="#d24723", size=11.5)),
        dict(x=2.8, y=ha - 0.16, text=f"<b>HOMO<sub>A</sub>: {ha:.2f} eV</b>", showarrow=False, font=dict(color="#d24723", size=11.5)),
        dict(x=2.8, y=(ha + la) / 2, text=f"<b>{a_short}</b><br>E<sub>g</sub>={la-ha:.2f} eV", showarrow=False, font=dict(color="#d24723", size=11)),
        dict(
            x=1.90, y=(hd + la) / 2,
            text=f"<b>E<sub>CT</sub> ≈ {max(0.4, la - hd):.2f} eV</b><br>ΔV<sub>L</sub> = {vl:+.2f} eV",
            showarrow=False, bgcolor="#fffbeb", bordercolor="#f59e0b", borderwidth=1, borderpad=4,
            font=dict(color="#92400e", size=10.5),
        ),
        dict(
            x=1.90, y=max(ld, la) + 0.30,
            text=f"ΔLUMO = {dlumo:+.2f} eV",
            showarrow=False, font=dict(color="#0f766e" if dlumo >= 0.15 else "#dc2626", size=10.5),
        ),
        dict(
            x=1.90, y=min(hd, ha) - 0.30,
            text=f"ΔHOMO = {dhomo:+.2f} eV",
            showarrow=False, font=dict(color="#0f766e" if dhomo >= 0.15 else "#dc2626", size=10.5),
        ),
    ]

    # Invisible scatter for hover interactivity
    fig.add_trace(
        go.Scatter(
            x=[1.0, 1.0, 2.8, 2.8],
            y=[ld, hd, la, ha],
            mode="markers",
            marker=dict(size=6, opacity=0.01),
            text=[f"{d_name} LUMO", f"{d_name} HOMO", f"{a_name} LUMO", f"{a_name} HOMO"],
            hovertemplate="%{text}: %{y:.3f} eV<extra></extra>",
            showlegend=False,
        )
    )

    y_min = min(hd, ha) - 0.60
    y_max = max(ld, la) + 0.55
    fig.update_layout(
        title=dict(text="固态标定前线轨道对齐与界面偶极 (ΔV_L)", font=dict(size=14)),
        xaxis=dict(
            range=[0.2, 3.6],
            tickvals=[1.0, 1.9, 2.8],
            ticktext=["给体 (Donor)", "D:A 异质结界面", "受体 (Acceptor)"],
            showgrid=False,
        ),
        yaxis=dict(title="相对真空固态能级 Energy (eV)", range=[y_min, y_max], gridcolor="#eef2f6"),
        annotations=annots,
        template="plotly_white",
        height=345,
        margin=dict(l=52, r=20, t=44, b=46),
    )
    return fig


def make_compatibility_radar(scores: Dict[str, float]) -> go.Figure:
    """Plot 6-axis physical compatibility radar chart (0–100 scale)."""
    cats = [
        "光子捕获 (Jsc 潜力)",
        "低电压损失 (Voc 潜力)",
        "激子解离/空穴转移",
        "Flory-Huggins 混溶性",
        "端基三维 π-π 渗流",
        "旋涂成膜溶解度",
    ]
    vals = [
        float(np.clip(scores.get("optical", 75.0), 5, 100)),
        float(np.clip(scores.get("voltage", 75.0), 5, 100)),
        float(np.clip(scores.get("charge_transfer", 75.0), 5, 100)),
        float(np.clip(scores.get("miscibility", 75.0), 5, 100)),
        float(np.clip(scores.get("percolation", 75.0), 5, 100)),
        float(np.clip(scores.get("solubility", 75.0), 5, 100)),
    ]
    cats_closed = cats + [cats[0]]
    vals_closed = vals + [vals[0]]

    fig = go.Figure()
    fig.add_trace(
        go.Scatterpolar(
            r=vals_closed,
            theta=cats_closed,
            fill="toself",
            fillcolor="rgba(11, 107, 104, 0.20)",
            line=dict(color="#0b6b68", width=2.5),
            marker=dict(size=6, color="#d24723"),
            name="物理匹配度评分",
            hovertemplate="%{theta}: <b>%{r:.1f} / 100</b><extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(text="六维光物理与形貌相容性雷达评分", font=dict(size=14)),
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 100], tickvals=[25, 50, 75, 100], gridcolor="#e2e8f0", tickfont=dict(size=9.5)),
            angularaxis=dict(tickfont=dict(size=11)),
        ),
        template="plotly_white",
        height=345,
        margin=dict(l=42, r=42, t=46, b=36),
        showlegend=False,
    )
    return fig


def make_partner_leaderboard_figure(df_rank: pd.DataFrame, partner_col: str, active_name: str) -> go.Figure:
    """Horizontal grouped/overlay bar chart comparing Top 16 benchmark complementary partners."""
    df_plot = df_rank.iloc[::-1].copy()
    colors_mod = [
        "#d24723" if str(n).lower() == str(active_name or "").lower() else "#0b6b68"
        for n in df_plot[partner_col]
    ]

    fig = go.Figure()
    if "常规退火 PCE (%)" in df_plot.columns:
        fig.add_trace(
            go.Bar(
                y=df_plot[partner_col],
                x=df_plot["常规退火 PCE (%)"],
                orientation="h",
                name="常规热退火 (80–110°C TA)",
                marker=dict(color="rgba(148, 163, 184, 0.55)"),
                hovertemplate="%{y} (常规退火): <b>%{x:.2f}%</b><extra></extra>",
            )
        )
    fig.add_trace(
        go.Bar(
            y=df_plot[partner_col],
            x=df_plot["当前工艺 PCE (%)"],
            orientation="h",
            name="当前所选工艺预测 PCE",
            marker=dict(color=colors_mod),
            text=[f"{v:.2f}%" for v in df_plot["当前工艺 PCE (%)"]],
            textposition="outside",
            hovertemplate="%{y}: <b>%{x:.2f}%</b> (Voc=%{customdata[0]:.3f}V, Jsc=%{customdata[1]:.1f}, FF=%{customdata[2]:.1f}%)<extra></extra>",
            customdata=df_plot[["Voc (V)", "Jsc (mA/cm²)", "FF (%)"]].values,
        )
    )
    max_x = max(22.5, float(df_plot["当前工艺 PCE (%)"].max()) * 1.16)
    fig.update_layout(
        barmode="overlay",
        xaxis=dict(title="预测光电转换效率 PCE (%)", range=[0, max_x], gridcolor="#eef2f6"),
        yaxis=dict(title=""),
        template="plotly_white",
        height=max(360, 26 * len(df_plot) + 70),
        margin=dict(l=110, r=42, t=24, b=42),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
    )
    return fig
