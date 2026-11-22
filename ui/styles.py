"""
Styling responsif (mobile-first) dan komponen visual hasil klasifikasi.
Semua teks dinamis di-escape dengan `html.escape` untuk mencegah XSS.
"""
from __future__ import annotations

import html

import streamlit as st

from core.model import PredictionResult


def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.2rem;
            padding-bottom: 2.5rem;
            max-width: 1080px;
        }
        .verdict-card {
            border-radius: 16px;
            padding: 1.25rem 1.4rem;
            margin: 0.75rem 0 1rem 0;
            border: 2px solid transparent;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.06);
        }
        .verdict-rapi {
            background: linear-gradient(135deg, #ECFDF5 0%, #D1FAE5 100%);
            border-color: #10B981;
            color: #064E3B;
        }
        .verdict-berantakan {
            background: linear-gradient(135deg, #FEF2F2 0%, #FEE2E2 100%);
            border-color: #EF4444;
            color: #7F1D1D;
        }
        .verdict-title {
            font-size: 1.75rem;
            font-weight: 800;
            letter-spacing: 0.02em;
            margin: 0;
            line-height: 1.2;
        }
        .verdict-sub {
            font-size: 0.98rem;
            margin-top: 0.35rem;
            opacity: 0.92;
        }
        .prob-row {
            display: flex;
            gap: 0.65rem;
            flex-wrap: wrap;
            margin-top: 0.75rem;
        }
        .prob-pill {
            background: rgba(255, 255, 255, 0.85);
            border-radius: 999px;
            padding: 0.3rem 0.75rem;
            font-size: 0.86rem;
            font-weight: 600;
            color: #0F172A;
        }
        .schema-badge {
            display: inline-block;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 600;
            margin-bottom: 0.5rem;
        }
        .schema-cv69 {
            background: #DBEAFE;
            color: #1E40AF;
        }
        .schema-legacy14 {
            background: #FEF3C7;
            color: #92400E;
        }
        .history-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 0.85rem;
            margin-bottom: 0.75rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_schema_badge(active_schema: str, n_features: int, total_dataset: int) -> None:
    if active_schema == "cv69":
        css_cls = "schema-cv69"
        label = f"Model Aktif: Notebook 69 Fitur CV (SVM RBF) · {total_dataset} data latih"
    elif active_schema == "nb14":
        css_cls = "schema-cv69"
        label = f"Model Aktif: Notebook 14 Fitur (dataset_sepatu_dengan_id.csv) · {total_dataset} data latih"
    else:
        css_cls = "schema-legacy14"
        label = f"Model Aktif: Fallback {n_features} Fitur (SVM RBF) · {total_dataset} data latih"
    st.markdown(
        f'<span class="schema-badge {css_cls}">{html.escape(label)}</span>',
        unsafe_allow_html=True,
    )


def render_verdict_card(result: PredictionResult, extra_note: str = "") -> None:
    is_rapi = result.label == "rapi"
    card_cls = "verdict-rapi" if is_rapi else "verdict-berantakan"
    icon = "✅" if is_rapi else "⚠️"
    title = "SEPATU RAPI" if is_rapi else "SEPATU BERANTAKAN"
    conf_pct = f"{result.confidence * 100:.1f}%"
    rapi_pct = f"{result.prob_rapi * 100:.1f}%"
    ber_pct = f"{result.prob_berantakan * 100:.1f}%"
    note_html = (
        f'<div class="verdict-sub" style="font-size:0.84rem;opacity:0.8;">{html.escape(extra_note)}</div>'
        if extra_note
        else ""
    )

    st.markdown(
        f"""
        <div class="verdict-card {card_cls}">
            <div class="verdict-title">{icon} {title}</div>
            <div class="verdict-sub">Tingkat keyakinan: <strong>{conf_pct}</strong></div>
            <div class="prob-row">
                <span class="prob-pill">Rapi: {rapi_pct}</span>
                <span class="prob-pill">Berantakan: {ber_pct}</span>
                <span class="prob-pill">Skema: {html.escape(result.schema_name)}</span>
            </div>
            {note_html}
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.progress(min(1.0, max(0.0, float(result.confidence))))
