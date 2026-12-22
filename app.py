"""
app.py — Main Streamlit application for WhatsApp Conversation Intelligence.

AI-Powered WhatsApp Conversation Intelligence & Analytics.
Professional dashboard with 13+ navigation sections covering:
Dashboard, Overview, Users, Compare, Activity, Response Time,
Content, Emojis, Links, Sentiment, Search, AI Assistant, Reports, Database.
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import io
import os
import base64
from datetime import datetime, timedelta

from preprocessor import parse_chat_upload
from analyzer import (
    fetch_stats, most_busy_users, create_wordcloud, most_common_words,
    emoji_helper, monthly_timeline, daily_timeline, week_activity_map,
    month_activity_map, activity_heatmap, analyze_sentiment,
    fetch_extended_stats, compare_users, calculate_response_times,
    format_response_time, build_interaction_network, keyword_trends,
    extract_topic_clusters, emoji_by_user, emoji_over_time,
    emoji_message_percentage, link_analytics, media_analytics, classify_media_type,
    generate_chat_summary, generate_advanced_insights, filter_by_user
)
import database
from chatbot import answer_question
try:
    from report_generator import generate_pdf_report
except ImportError:
    generate_pdf_report = None

# =====================================================================
# PAGE CONFIGURATION
# =====================================================================
st.set_page_config(
    page_title="WhatsApp Conversation Intelligence - Chat Analyzer",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================================
# CUSTOM CSS — Premium dark UI
# =====================================================================
def get_ai_icon_b64():
    icon_path = os.path.join(os.path.dirname(__file__), "ai_icon.png")
    if os.path.exists(icon_path):
        try:
            with open(icon_path, "rb") as f:
                return base64.b64encode(f.read()).decode("utf-8")
        except Exception:
            return ""
    return ""

AI_ICON_B64 = get_ai_icon_b64()

CSS_CONTENT = """
<style>
    /* Import Google Font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    /* Global font & wrapping defaults */
    html {
        scroll-padding-bottom: calc(5.5rem + env(safe-area-inset-bottom, 0px));
    }
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
        overflow-wrap: break-word;
    }
    :where(a, code) {
        overflow-wrap: anywhere;
    }
    img, video {
        max-inline-size: 100%;
        block-size: auto;
    }

    /* Accessible touch target sizing on touch devices (WCAG 2.5.5 / 2.5.8) */
    :root {
        --touch-target: 24px;
    }
    @media (pointer: coarse) {
        :root {
            --touch-target: 44px;
        }
        section[data-testid="stSidebar"] [data-testid="stRadio"] label,
        section[data-testid="stSidebar"] [data-testid="stCheckbox"] label,
        [data-testid="stButton"] button,
        [data-testid="stDownloadButton"] button,
        [data-testid="stSelectbox"] [data-baseweb="select"] > div {
            min-height: var(--touch-target);
        }
        section[data-testid="stSidebar"] [data-testid="stRadio"] label,
        section[data-testid="stSidebar"] [data-testid="stCheckbox"] label {
            display: flex;
            align-items: center;
            padding-block: 4px;
        }
    }

    /* ——— Glassmorphism KPI Card ——— */
    .kpi-card {
        background: linear-gradient(145deg, rgba(30,41,59,0.72) 0%, rgba(15,23,42,0.56) 100%);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid rgba(148,163,184,0.10);
        border-radius: 16px;
        padding: 22px 24px;
        box-shadow: 0 8px 32px rgba(0,0,0,0.25), inset 0 1px 0 rgba(255,255,255,0.04);
        transition: transform 0.25s cubic-bezier(.4,0,.2,1), box-shadow 0.25s cubic-bezier(.4,0,.2,1), border-color 0.25s;
        margin-bottom: 14px;
        position: relative;
        overflow: hidden;
    }
    .kpi-card::before {
        content: '';
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 3px;
        background: linear-gradient(90deg, #38bdf8, #a78bfa, #f472b6);
        border-radius: 16px 16px 0 0;
        opacity: 0;
        transition: opacity 0.25s;
    }
    .kpi-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 16px 48px rgba(56,189,248,0.12), inset 0 1px 0 rgba(255,255,255,0.06);
        border-color: rgba(56,189,248,0.25);
    }
    .kpi-card:hover::before {
        opacity: 1;
    }
    .kpi-value {
        font-size: clamp(1.35rem, 1.05rem + 1.2vw, 2rem);
        font-weight: 800;
        background: linear-gradient(135deg, #38bdf8, #818cf8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        line-height: 1.2;
        overflow-wrap: break-word;
    }
    .kpi-label {
        font-size: 0.72rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        margin-top: 6px;
        font-weight: 500;
    }
    .kpi-icon {
        font-size: 1.4rem;
        margin-bottom: 6px;
        filter: drop-shadow(0 2px 4px rgba(0,0,0,0.3));
    }

    /* ——— Section titles ——— */
    .section-title {
        font-size: clamp(1.05rem, 0.96rem + 0.45vw, 1.3rem);
        font-weight: 700;
        margin-top: 1.4rem;
        margin-bottom: 0.8rem;
        border-bottom: 2px solid rgba(56, 189, 248, 0.2);
        padding-bottom: 8px;
        color: #f1f5f9;
        letter-spacing: -0.01em;
        text-wrap: balance;
    }

    /* ——— Chart panel glass wrapper ——— */
    .chart-panel {
        background: linear-gradient(145deg, rgba(30,41,59,0.50) 0%, rgba(15,23,42,0.40) 100%);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(148,163,184,0.08);
        border-radius: 16px;
        padding: 20px 24px;
        margin-bottom: 16px;
        box-shadow: 0 4px 24px rgba(0,0,0,0.15);
    }
    .chart-panel h4 {
        margin-top: 0 !important;
        font-size: 1rem;
        font-weight: 600;
        color: #e2e8f0;
    }

    /* ——— Badges ——— */
    .badge-positive {
        background: linear-gradient(135deg, #059669, #10b981);
        color: white; padding: 4px 14px; border-radius: 9999px;
        font-weight: 600; font-size: 0.82rem;
        box-shadow: 0 2px 8px rgba(16,185,129,0.25);
    }
    .badge-neutral {
        background: linear-gradient(135deg, #475569, #64748b);
        color: white; padding: 4px 14px; border-radius: 9999px;
        font-weight: 600; font-size: 0.82rem;
    }
    .badge-negative {
        background: linear-gradient(135deg, #dc2626, #ef4444);
        color: white; padding: 4px 14px; border-radius: 9999px;
        font-weight: 600; font-size: 0.82rem;
        box-shadow: 0 2px 8px rgba(239,68,68,0.25);
    }

    /* ——— Privacy banner ——— */
    .privacy-banner {
        background: rgba(234,179,8,0.08);
        border: 1px solid rgba(234,179,8,0.2);
        border-radius: 12px;
        padding: 12px 18px;
        font-size: 0.82rem;
        color: #fbbf24;
        margin-bottom: 14px;
        backdrop-filter: blur(8px);
    }

    /* ——— Period banner ——— */
    .period-banner {
        background: rgba(56,189,248,0.06);
        border: 1px solid rgba(56,189,248,0.15);
        border-radius: 12px;
        padding: 10px 18px;
        font-size: 0.85rem;
        color: #7dd3fc;
        margin-bottom: 10px;
        text-align: center;
        backdrop-filter: blur(8px);
    }

    /* ——— Navigation styling ——— */
    div[data-testid="stSidebar"] .stRadio > label {
        font-size: 0.9rem;
    }

    section[data-testid="stSidebar"] {
        background:
            radial-gradient(ellipse at 8% 0%, rgba(56,189,248,0.08), transparent 32%),
            linear-gradient(180deg, #111b30 0%, #0d1526 100%);
        border-right: 1px solid rgba(148,163,184,0.1);
    }
    .sidebar-brand-card {
        position: relative;
        overflow: hidden;
        margin: 8px 0 22px;
        padding: 18px 18px 16px;
        border: 1px solid rgba(125,211,252,0.18);
        border-radius: 18px;
        background:
            radial-gradient(ellipse at 100% 0%, rgba(129,140,248,0.16), transparent 48%),
            linear-gradient(145deg, rgba(30,41,59,0.92), rgba(15,23,42,0.78));
        box-shadow: 0 14px 32px rgba(2,8,23,0.28), inset 0 1px 0 rgba(255,255,255,0.06);
    }
    .sidebar-brand-card::after {
        content: '';
        position: absolute;
        top: 0;
        left: 18px;
        width: 42px;
        height: 2px;
        border-radius: 0 0 4px 4px;
        background: linear-gradient(90deg, #38bdf8, #a78bfa);
        box-shadow: 0 0 14px rgba(56,189,248,0.45);
    }
    .sidebar-brand-kicker {
        display: flex;
        align-items: center;
        gap: 7px;
        margin-bottom: 8px;
        color: #7dd3fc;
        font-size: 0.64rem;
        font-weight: 800;
        letter-spacing: 0.14em;
    }
    .sidebar-brand-kicker span {
        color: #c4b5fd;
        font-size: 0.82rem;
    }
    .sidebar-brand-title {
        color: #f1f5f9;
        font-size: 1.25rem;
        font-weight: 750;
        letter-spacing: -0.045em;
        line-height: 1.16;
    }
    .sidebar-brand-title span {
        background: linear-gradient(100deg, #7dd3fc, #c4b5fd);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    .sidebar-brand-caption {
        display: flex;
        align-items: center;
        gap: 7px;
        margin-top: 12px;
        color: #94a3b8;
        font-size: 0.61rem;
        font-weight: 600;
        letter-spacing: 0.1em;
    }
    .sidebar-brand-caption::before {
        content: '';
        width: 5px;
        height: 5px;
        border-radius: 50%;
        background: #34d399;
        box-shadow: 0 0 8px rgba(52,211,153,0.55);
    }
    .sidebar-section-heading {
        display: flex;
        align-items: center;
        gap: 9px;
        margin: 0 0 10px;
        color: #e2e8f0;
        font-size: 0.84rem;
        font-weight: 700;
        letter-spacing: -0.01em;
    }
    .sidebar-section-index {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 22px;
        height: 22px;
        border: 1px solid rgba(56,189,248,0.24);
        border-radius: 7px;
        background: rgba(56,189,248,0.09);
        color: #7dd3fc;
        font-size: 0.65rem;
        font-weight: 800;
    }
    div[data-testid="stSidebar"] [data-testid="stFileUploader"] {
        margin: 0;
        padding: 10px;
        border: 1px solid rgba(148,163,184,0.14);
        border-radius: 15px;
        background:
            linear-gradient(145deg, rgba(30,41,59,0.82), rgba(15,23,42,0.70));
        box-shadow: 0 10px 26px rgba(2,8,23,0.22), inset 0 1px 0 rgba(255,255,255,0.04);
    }
    div[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
        min-height: 108px;
        border: 1px dashed rgba(125,211,252,0.38) !important;
        border-radius: 11px !important;
        background: linear-gradient(145deg, rgba(8,15,29,0.68), rgba(15,23,42,0.58)) !important;
        transition: border-color 180ms ease, background 180ms ease, box-shadow 180ms ease;
    }
    div[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"]:hover {
        border-color: rgba(125,211,252,0.72) !important;
        background: linear-gradient(145deg, rgba(8,15,29,0.72), rgba(56,189,248,0.07)) !important;
        box-shadow: 0 0 0 3px rgba(56,189,248,0.06);
    }
    div[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button {
        border: 1px solid rgba(125,211,252,0.3) !important;
        border-radius: 9px !important;
        background: linear-gradient(135deg, rgba(56,189,248,0.16), rgba(129,140,248,0.12)) !important;
        color: #e0f2fe !important;
        font-weight: 650 !important;
        transition: all 160ms ease;
    }
    div[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button:hover {
        border-color: rgba(125,211,252,0.62) !important;
        background: linear-gradient(135deg, rgba(56,189,248,0.24), rgba(129,140,248,0.20)) !important;
        box-shadow: 0 4px 14px rgba(56,189,248,0.12);
    }
    .sidebar-guide {
        position: relative;
        overflow: hidden;
        margin-top: 22px;
        padding: 17px 16px 16px;
        border: 1px solid rgba(148,163,184,0.13);
        border-radius: 16px;
        background:
            radial-gradient(ellipse at 100% 0%, rgba(56,189,248,0.08), transparent 52%),
            linear-gradient(145deg, rgba(30,41,59,0.70), rgba(15,23,42,0.54));
        box-shadow: 0 10px 26px rgba(2,8,23,0.18), inset 0 1px 0 rgba(255,255,255,0.04);
    }
    .sidebar-guide-eyebrow {
        margin-bottom: 5px;
        color: #7dd3fc;
        font-size: 0.61rem;
        font-weight: 800;
        letter-spacing: 0.13em;
        text-transform: uppercase;
    }
    .sidebar-guide-title {
        color: #e2e8f0;
        font-size: 0.98rem;
        font-weight: 750;
        letter-spacing: -0.025em;
    }
    .sidebar-guide-subtitle {
        margin: 4px 0 14px;
        color: #94a3b8;
        font-size: 0.74rem;
    }
    .sidebar-guide ol {
        list-style: none;
        counter-reset: export-step;
        margin: 0;
        padding: 0;
    }
    .sidebar-guide li {
        counter-increment: export-step;
        display: flex;
        align-items: flex-start;
        gap: 10px;
        margin: 10px 0 0;
        color: #d1d9e6;
        font-size: 0.78rem;
        line-height: 1.45;
    }
    .sidebar-guide li > span {
        flex: 1;
        min-width: 0;
    }
    .sidebar-guide li::before {
        content: counter(export-step);
        display: inline-flex;
        align-items: center;
        justify-content: center;
        flex: 0 0 19px;
        width: 19px;
        height: 19px;
        border: 1px solid rgba(56,189,248,0.22);
        border-radius: 50%;
        background: rgba(56,189,248,0.09);
        color: #7dd3fc;
        font-size: 0.65rem;
        font-weight: 700;
    }
    .sidebar-guide code {
        padding: 1px 5px;
        border: 1px solid rgba(56,189,248,0.18);
        border-radius: 5px;
        background: rgba(56,189,248,0.08);
        color: #7dd3fc;
        font-size: 0.72rem;
    }

    /* ——— Premium horizontal separators ——— */
    div[data-testid="stDivider"] {
        margin: 1rem 0 !important;
    }
    div[data-testid="stDivider"] hr,
    .stMarkdown hr {
        height: 1px !important;
        border: 0 !important;
        background: linear-gradient(
            90deg,
            transparent 0%,
            rgba(56,189,248,0.12) 10%,
            rgba(148,163,184,0.24) 50%,
            rgba(56,189,248,0.12) 90%,
            transparent 100%
        ) !important;
        box-shadow: 0 0 8px rgba(56,189,248,0.10);
        opacity: 1 !important;
    }

    /* ——— Reduce padding in main area & establish container query context ——— */
    .block-container {
        padding-top: 1.2rem;
        padding-bottom: calc(5.5rem + env(safe-area-inset-bottom, 0px));
        max-width: 100%;
        container: main / inline-size;
    }

    /* ——— Responsive layout ——— */
    [data-testid="stHorizontalBlock"] {
        flex-wrap: wrap;
        align-items: stretch;
        gap: 0.75rem;
    }
    [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
        flex: 1 1 min(200px, 100%);
        min-width: min(200px, 100%);
        min-inline-size: 0;
        width: auto !important;
    }
    section[data-testid="stSidebar"] {
        min-width: 0;
        overscroll-behavior: contain;
    }
    section[data-testid="stSidebar"] [data-testid="stHorizontalBlock"] {
        gap: 0.5rem;
    }
    section[data-testid="stSidebar"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
        flex: 1 1 min(105px, 100%);
        min-width: min(105px, 100%);
        width: auto !important;
    }
    [data-testid="stDataFrame"],
    [data-testid="stTable"],
    [data-testid="stArrowDataFrame"] {
        width: 100%;
        max-width: 100%;
        overflow-x: auto;
    }
    [data-testid="stDataFrame"] iframe,
    [data-testid="stDataFrame"] > div,
    [data-testid="stArrowDataFrame"] > div {
        max-width: 100%;
    }
    [data-testid="stImage"],
    [data-testid="stPlotlyChart"],
    [data-testid="stVegaLiteChart"],
    [data-testid="stPyplot"] {
        max-width: 100%;
    }
    [data-testid="stImage"] img,
    [data-testid="stPyplot"] img,
    [data-testid="stVegaLiteChart"] canvas,
    [data-testid="stVegaLiteChart"] svg {
        max-width: 100% !important;
        height: auto !important;
        display: block;
    }
    [data-testid="stChatMessage"] {
        border-radius: 12px;
    }
    [data-testid="stChatInput"] {
        width: 100%;
    }
    .kpi-card {
        min-height: 118px;
    }

    /* ——— View breadcrumb & AI status pill ——— */
    .view-breadcrumb {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 6px 14px;
        padding-top: 4px;
        margin-bottom: 12px;
    }
    .view-breadcrumb-label {
        font-size: 0.78rem;
        color: #94a3b8;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .view-breadcrumb-nav {
        font-size: 0.95rem;
        color: #38bdf8;
        font-weight: 700;
    }
    .view-breadcrumb-scope {
        font-size: 0.95rem;
        color: #f1f5f9;
        font-weight: 600;
        overflow-wrap: anywhere;
    }
    .ai-status-pill {
        border-radius: 8px;
        padding: 6px 12px;
        font-size: 0.75rem;
        font-weight: 600;
        text-align: center;
        margin-top: 8px;
    }
    .ai-status-pill.gemini {
        background: rgba(16,185,129,0.12);
        border: 1px solid rgba(16,185,129,0.4);
        color: #34d399;
    }
    .ai-status-pill.local {
        background: rgba(56,189,248,0.10);
        border: 1px solid rgba(56,189,248,0.3);
        color: #7dd3fc;
    }

    /* ——— Comparison table highlight ——— */
    .comparison-highlight {
        background: rgba(56,189,248,0.04);
        border-radius: 14px;
        padding: 18px;
        border: 1px solid rgba(56,189,248,0.08);
    }

    /* ——— Landing page hero ——— */
    .hero-container {
        text-align: center;
        padding: clamp(24px, 4vw, 48px) clamp(10px, 2.5vw, 24px) clamp(20px, 3vw, 36px);
    }
    .hero-title {
        font-size: clamp(1.75rem, 1rem + 4vw, 2.8rem);
        font-weight: 800;
        letter-spacing: -0.03em;
        line-height: 1.15;
        margin-bottom: 12px;
        background: linear-gradient(135deg, #38bdf8 0%, #818cf8 40%, #f472b6 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        text-wrap: balance;
    }
    .hero-subtitle {
        font-size: clamp(0.95rem, 0.88rem + 0.35vw, 1.1rem);
        color: #94a3b8;
        max-width: 620px;
        margin: 0 auto 32px;
        line-height: 1.6;
        font-weight: 400;
        text-wrap: pretty;
    }
    .hero-badge {
        display: inline-block;
        background: linear-gradient(135deg, rgba(56,189,248,0.12), rgba(129,140,248,0.12));
        border: 1px solid rgba(56,189,248,0.2);
        border-radius: 9999px;
        padding: 6px 18px;
        font-size: 0.78rem;
        color: #7dd3fc;
        font-weight: 600;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        margin-bottom: 20px;
    }

    /* ——— Feature cards ——— */
    .feature-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(min(230px, 100%), 1fr));
        gap: 16px;
        margin-top: 8px;
    }
    .feature-card {
        background: linear-gradient(145deg, rgba(30,41,59,0.65), rgba(15,23,42,0.5));
        backdrop-filter: blur(12px);
        border: 1px solid rgba(148,163,184,0.08);
        border-radius: 14px;
        padding: 20px;
        transition: transform 0.2s, border-color 0.3s, box-shadow 0.3s;
    }
    .feature-card:hover {
        transform: translateY(-3px);
        border-color: rgba(56,189,248,0.2);
        box-shadow: 0 8px 32px rgba(56,189,248,0.08);
    }
    .feature-card .f-icon {
        font-size: 1.6rem;
        margin-bottom: 10px;
        display: block;
    }
    .feature-card .f-title {
        font-size: 0.92rem;
        font-weight: 700;
        color: #e2e8f0;
        margin-bottom: 4px;
    }
    .feature-card .f-desc {
        font-size: 0.78rem;
        color: #94a3b8;
        line-height: 1.5;
        text-wrap: pretty;
    }

    /* ——— Quick start callout ——— */
    .qs-callout {
        background: linear-gradient(145deg, rgba(56,189,248,0.08), rgba(129,140,248,0.06));
        border: 1px solid rgba(56,189,248,0.15);
        border-radius: 14px;
        padding: 24px;
        text-align: center;
        margin: 28px auto 0;
        max-width: 600px;
    }
    .qs-callout .qs-title {
        font-size: 1rem;
        font-weight: 700;
        color: #e2e8f0;
        margin-bottom: 8px;
    }
    .qs-callout .qs-text {
        font-size: 0.88rem;
        color: #94a3b8;
        line-height: 1.6;
        text-wrap: pretty;
    }
    .qs-callout .qs-text b {
        color: #7dd3fc;
    }

    /* ——— Dashboard header ——— */
    .dash-header {
        margin-bottom: 24px;
    }
    .dash-header h2 {
        font-size: clamp(1.3rem, 1.1rem + 0.9vw, 1.7rem);
        font-weight: 800;
        letter-spacing: -0.02em;
        margin-bottom: 4px;
        color: #f1f5f9;
        text-wrap: balance;
    }
    .dash-header p {
        font-size: 0.88rem;
        color: #64748b;
        margin: 0;
        text-wrap: pretty;
    }

    /* ——— Insight summary card ——— */
    .insight-card {
        background: linear-gradient(145deg, rgba(30,41,59,0.50), rgba(15,23,42,0.38));
        backdrop-filter: blur(10px);
        border: 1px solid rgba(148,163,184,0.08);
        border-radius: 14px;
        padding: 18px 22px;
        margin-top: 8px;
        font-size: 0.88rem;
        color: #94a3b8;
        line-height: 1.65;
        text-wrap: pretty;
    }
    .insight-card b {
        color: #e2e8f0;
    }

    /* ——— Anomaly/pattern pill ——— */
    .pattern-pills {
        display: flex;
        flex-wrap: wrap;
        gap: 6px 8px;
        margin-top: 10px;
    }
    .pattern-pill {
        display: inline-block;
        max-width: 100%;
        padding: 5px 14px;
        border-radius: 9999px;
        font-size: 0.78rem;
        font-weight: 600;
        line-height: 1.35;
        white-space: normal;
        overflow-wrap: break-word;
    }
    .pattern-pill.high {
        background: rgba(239,68,68,0.12);
        color: #fca5a5;
        border: 1px solid rgba(239,68,68,0.2);
    }
    .pattern-pill.medium {
        background: rgba(234,179,8,0.10);
        color: #fde68a;
        border: 1px solid rgba(234,179,8,0.2);
    }
    .pattern-pill.low, .pattern-pill.info {
        background: rgba(56,189,248,0.10);
        color: #7dd3fc;
        border: 1px solid rgba(56,189,248,0.15);
    }

    /* ——— Completely Hide Streamlit Deploy Button & Header Clutter ——— */
    .stDeployButton,
    [data-testid="stDeployButton"],
    [data-testid="stAppDeployButton"],
    .stAppDeployButton,
    button[title="Deploy this app"],
    [data-testid="stToolbarActions"],
    [data-testid="stToolbarActions"] button,
    [data-testid="stToolbarActionButton"],
    header [data-testid="stToolbar"],
    [data-testid="stHeader"] [data-testid="stToolbarActions"],
    [data-testid="stHeader"] .stDeployButton,
    div[data-testid="stToolbar"] > div:has(button),
    div:has(> button[data-testid="stAppDeployButton"]) {
        display: none !important;
        visibility: hidden !important;
        opacity: 0 !important;
        pointer-events: none !important;
        width: 0 !important;
        height: 0 !important;
        margin: 0 !important;
        padding: 0 !important;
    }

    /* ——— Modern Floating Action Button for 'Ask me AI ✦' ——— */
    div[class*="st-key-omni_fab_container"],
    .st-key-omni_fab_container,
    div[class*="st-key-fab_open_ai_btn"],
    .st-key-fab_open_ai_btn {
        position: fixed !important;
        bottom: max(24px, env(safe-area-inset-bottom, 0px)) !important;
        right: max(24px, env(safe-area-inset-right, 0px)) !important;
        z-index: 9999999 !important;
        width: auto !important;
        height: auto !important;
        margin: 0 !important;
        padding: 0 !important;
        display: block !important;
    }

    div[class*="st-key-omni_fab_container"] div[data-testid="stButton"],
    div[class*="st-key-omni_fab_container"] .stButton,
    div[class*="st-key-fab_open_ai_btn"] div[data-testid="stButton"],
    div[class*="st-key-fab_open_ai_btn"] .stButton {
        width: auto !important;
        margin: 0 !important;
    }

    div[class*="st-key-omni_fab_container"] button,
    .st-key-omni_fab_container button,
    div[class*="st-key-fab_open_ai_btn"] button,
    .st-key-fab_open_ai_btn button {
        display: inline-flex !important;
        align-items: center !important;
        gap: 10px !important;
        padding: 8px 24px 8px 12px !important;
        height: 58px !important;
        border-radius: 9999px !important;
        background: linear-gradient(135deg, rgba(10,18,38,0.98) 0%, rgba(25,38,65,0.95) 100%) !important;
        box-shadow: 0 8px 36px rgba(2,132,199,0.55), 0 0 28px rgba(99,102,241,0.45), inset 0 1px 1px rgba(255,255,255,0.18) !important;
        border: 2.5px solid rgba(56,189,248,0.85) !important;
        backdrop-filter: blur(18px) !important;
        cursor: pointer !important;
        transition: all 0.3s cubic-bezier(0.34,1.56,0.64,1) !important;
        user-select: none !important;
    }

    div[class*="st-key-omni_fab_container"] button:hover,
    .st-key-omni_fab_container button:hover,
    div[class*="st-key-fab_open_ai_btn"] button:hover,
    .st-key-fab_open_ai_btn button:hover {
        transform: translateY(-4px) scale(1.06) !important;
        box-shadow: 0 14px 44px rgba(2,132,199,0.75), 0 0 36px rgba(168,85,247,0.70) !important;
        border-color: rgba(255,255,255,0.9) !important;
    }

    div[class*="st-key-omni_fab_container"] button:active,
    .st-key-omni_fab_container button:active,
    div[class*="st-key-fab_open_ai_btn"] button:active,
    .st-key-fab_open_ai_btn button:active {
        transform: scale(0.96) !important;
    }

    div[class*="st-key-omni_fab_container"] button p,
    div[class*="st-key-omni_fab_container"] button div,
    div[class*="st-key-omni_fab_container"] button span,
    .st-key-omni_fab_container button p,
    div[class*="st-key-fab_open_ai_btn"] button p,
    div[class*="st-key-fab_open_ai_btn"] button div,
    div[class*="st-key-fab_open_ai_btn"] button span,
    .st-key-fab_open_ai_btn button p {
        font-size: 1.05rem !important;
        font-weight: 800 !important;
        letter-spacing: 0.03em !important;
        background: linear-gradient(135deg, #38bdf8 0%, #818cf8 50%, #f472b6 100%) !important;
        -webkit-background-clip: text !important;
        -webkit-text-fill-color: transparent !important;
        white-space: nowrap !important;
        margin: 0 !important;
    }

    div[class*="st-key-omni_fab_container"] button::before,
    .st-key-omni_fab_container button::before,
    div[class*="st-key-fab_open_ai_btn"] button::before,
    .st-key-fab_open_ai_btn button::before {
        content: '' !important;
        width: 38px !important;
        height: 38px !important;
        min-width: 38px !important;
        border-radius: 50% !important;
        background: #030712 url('data:image/png;base64,__AI_ICON_B64__') center/110% no-repeat !important;
        box-shadow: 0 0 14px rgba(56,189,248,0.85), 0 0 10px rgba(168,85,247,0.75) !important;
        border: 2px solid rgba(56,189,248,0.95) !important;
        display: inline-block !important;
        margin-right: 6px !important;
        flex-shrink: 0 !important;
    }

    /* Pulse animation */
    @keyframes fab-pulse {
        0%, 100% { opacity: 1; transform: scale(1); }
        50% { opacity: 0.3; transform: scale(1.08); }
    }

    /* Modal dialog dark styling */
    div[data-testid="stDialog"] div[role="dialog"] {
        background: linear-gradient(145deg, rgba(15,23,42,0.98), rgba(20,30,55,0.98)) !important;
        border: 1.5px solid rgba(56,189,248,0.4) !important;
        border-radius: 20px !important;
        box-shadow: 0 24px 64px rgba(0,0,0,0.85), 0 0 35px rgba(56,189,248,0.2) !important;
        max-width: min(920px, calc(100dvw - 2rem)) !important;
        max-height: calc(100dvh - 2rem) !important;
        overflow-y: auto !important;
        overscroll-behavior: contain;
        box-sizing: border-box;
    }

    /* Container-driven responsiveness (adapts when sidebar opens/closes) */
    @container main (inline-size < 540px) {
        [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
            flex: 1 1 100% !important;
            min-width: 100% !important;
        }
        .kpi-card {
            min-height: 0;
            padding: 16px 18px;
            margin-bottom: 8px;
        }
        .chart-panel,
        .comparison-highlight,
        .insight-card {
            padding: 14px;
            border-radius: 12px;
        }
        .feature-grid {
            grid-template-columns: 1fr;
            gap: 10px;
        }
    }

    @container main (inline-size >= 540px) and (inline-size <= 820px) {
        [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
            flex: 1 1 min(230px, 100%);
            min-width: min(230px, 100%);
        }
        .feature-grid {
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }
    }

    @media (max-width: 640px) {
        .block-container {
            padding: 0.75rem 0.75rem calc(5.5rem + env(safe-area-inset-bottom, 0px)) 0.75rem !important;
        }
        section[data-testid="stSidebar"][aria-expanded="true"] {
            width: min(88dvw, 300px) !important;
        }
        [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
            flex: 1 1 100% !important;
            min-width: 100% !important;
        }
        section[data-testid="stSidebar"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
            flex: 1 1 min(105px, 100%) !important;
            min-width: min(105px, 100%) !important;
        }
        .kpi-card {
            min-height: 0;
            padding: 16px 18px;
            margin-bottom: 8px;
        }
        .chart-panel,
        .comparison-highlight,
        .insight-card {
            padding: 14px;
            border-radius: 12px;
        }
        .section-title {
            margin-top: 1rem;
        }
        .feature-grid {
            grid-template-columns: 1fr;
            gap: 10px;
        }
        .feature-card {
            padding: 16px;
        }
        .dash-header {
            margin-bottom: 16px;
        }
        .dash-header p,
        .period-banner,
        .privacy-banner {
            font-size: 0.78rem;
        }
        .period-banner,
        .privacy-banner {
            padding: 9px 12px;
        }
        [data-testid="stChatMessage"] {
            padding: 0.65rem;
        }
        [data-testid="stChatInput"] textarea {
            font-size: 16px;
        }
        .sidebar-brand-card {
            margin-top: 4px;
        }
        .sidebar-guide {
            margin-top: 16px;
        }
        div[data-testid="stDialog"] div[role="dialog"] {
            width: calc(100dvw - 1rem) !important;
            max-width: calc(100dvw - 1rem) !important;
            max-height: calc(100dvh - 1rem) !important;
            padding: 1rem !important;
        }
        div[data-testid="stDialog"] [data-testid="stVerticalBlockBorderWrapper"] {
            max-height: 42dvh !important;
        }

        div[class*="st-key-omni_fab_container"],
        .st-key-omni_fab_container,
        div[class*="st-key-fab_open_ai_btn"],
        .st-key-fab_open_ai_btn {
            right: max(12px, env(safe-area-inset-right, 0px)) !important;
            bottom: max(12px, env(safe-area-inset-bottom, 0px)) !important;
        }
        div[class*="st-key-omni_fab_container"] button,
        .st-key-omni_fab_container button,
        div[class*="st-key-fab_open_ai_btn"] button,
        .st-key-fab_open_ai_btn button {
            width: 52px !important;
            height: 52px !important;
            min-width: 52px !important;
            padding: 6px !important;
        }
        div[class*="st-key-omni_fab_container"] button p,
        .st-key-omni_fab_container button p,
        div[class*="st-key-fab_open_ai_btn"] button p,
        .st-key-fab_open_ai_btn button p {
            display: none !important;
        }
        div[class*="st-key-omni_fab_container"] button::before,
        .st-key-omni_fab_container button::before,
        div[class*="st-key-fab_open_ai_btn"] button::before,
        .st-key-fab_open_ai_btn button::before {
            width: 36px !important;
            height: 36px !important;
            min-width: 36px !important;
            margin: 0 !important;
        }
    }

    @media (min-width: 641px) and (max-width: 1024px) {
        .block-container {
            padding-left: 1rem !important;
            padding-right: 1rem !important;
        }
        [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
            flex: 1 1 min(220px, 100%);
            min-width: min(220px, 100%);
        }
        section[data-testid="stSidebar"][aria-expanded="true"] {
            width: 240px !important;
        }
        .feature-grid {
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }
    }

    @media (max-height: 700px) {
        div[data-testid="stDialog"] [data-testid="stVerticalBlockBorderWrapper"] {
            max-height: 38dvh !important;
        }
    }
</style>
"""
st.markdown(CSS_CONTENT.replace("__AI_ICON_B64__", AI_ICON_B64), unsafe_allow_html=True)



# =====================================================================
# HELPER: Render KPI card
# =====================================================================
def render_kpi(icon: str, label: str, value, col=None):
    """Renders a styled KPI metric card."""
    html = f"""
    <div class="kpi-card">
        <div class="kpi-icon">{icon}</div>
        <div class="kpi-value">{value}</div>
        <div class="kpi-label">{label}</div>
    </div>
    """
    if col:
        with col:
            st.markdown(html, unsafe_allow_html=True)
    else:
        st.markdown(html, unsafe_allow_html=True)


# =====================================================================
# HELPER: Dark chart styling
# =====================================================================
CHART_BG = "#0E1117"
CHART_TEXT = "white"
CHART_GRID_ALPHA = 0.15
CHART_ACCENT = "#38bdf8"
CHART_ACCENT2 = "#a855f7"


def style_chart(fig, ax):
    """Applies consistent dark theme and responsive layout to matplotlib charts."""
    ax.set_facecolor(CHART_BG)
    fig.patch.set_facecolor(CHART_BG)
    ax.tick_params(colors=CHART_TEXT)
    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)
    for spine in ['bottom', 'left']:
        ax.spines[spine].set_color('#334155')
    ax.yaxis.label.set_color(CHART_TEXT)
    ax.xaxis.label.set_color(CHART_TEXT)
    ax.title.set_color(CHART_TEXT)
    try:
        fig.tight_layout()
    except Exception:
        pass


def apply_privacy_mask(text: str, name_map: dict) -> str:
    """Applies privacy masking to a string using the name map."""
    for real_name, masked_name in name_map.items():
        text = text.replace(real_name, masked_name)
    return text


def get_display_name(user: str) -> str:
    """Returns masked name if privacy mode is on, otherwise the real name."""
    if st.session_state.get('privacy_mask_names', False) and user in st.session_state.get('privacy_name_map', {}):
        return st.session_state['privacy_name_map'][user]
    return user


def get_row_media_details(row, asset_lookup: dict):
    """Return media type and attached file names for a message row."""
    asset_ids = row.get('media_asset_ids', [])
    if not isinstance(asset_ids, (list, tuple)):
        asset_ids = []
    assets = [asset_lookup[asset_id] for asset_id in asset_ids if asset_id in asset_lookup]
    media_types = list(dict.fromkeys(asset['type'] for asset in assets))
    file_names = [asset['name'] for asset in assets]
    if not media_types and row.get('is_media', False):
        media_types = [classify_media_type(row.get('message', ''))]
    return ', '.join(media_types), ', '.join(file_names)


def render_attached_media_previews(media_data: dict, media_assets: list, key_prefix: str):
    """Render supported attachment previews for the current analysis scope."""
    attachments = media_data.get('attachments', pd.DataFrame())
    if attachments.empty:
        return

    visible_ids = set(attachments['Asset ID'])
    preview_assets = [asset for asset in media_assets if asset['id'] in visible_ids]
    if not preview_assets:
        return

    with st.expander("Preview attached media"):
        for asset in preview_assets[:20]:
            st.markdown(f"**{asset['name']}** · {asset['type']} · {asset['size_bytes'] / 1024:.1f} KB")
            if asset['type'] in {'Image', 'GIF'}:
                st.image(asset['data'], use_container_width=True)
            elif asset['type'] == 'Video':
                st.video(asset['data'])
            elif asset['type'] == 'Audio':
                audio_format = asset['mime_type'] if asset['mime_type'].startswith('audio/') else 'audio/ogg'
                st.audio(asset['data'], format=audio_format)
            else:
                st.download_button(
                    "Download attachment",
                    data=asset['data'],
                    file_name=asset['name'],
                    mime=asset['mime_type'],
                    key=f"{key_prefix}_download_{asset['id']}",
                )
        if len(preview_assets) > 20:
            st.info(f"Showing 20 of {len(preview_assets)} matched attachments.")


def render_ai_chat_interface(target_df, key_prefix: str = "ai"):
    """
    Renders the unified AI Assistant interface.
    Used both inside the floating modal dialog and the dedicated full-page view.
    All widget keys are prefixed with `key_prefix` to avoid any StreamlitDuplicateElementKey collisions.
    """
    has_data = target_df is not None and not target_df.empty

    # Top title & AI status banner
    col_t1, col_t2 = st.columns([5, 2])
    with col_t1:
        st.markdown("### AI Conversation Assistant")
        st.caption("Ask questions about participants, activity, response times, and conversation sentiment.")
    with col_t2:
        try:
            from chatbot import _init_gemini, _gemini_available
            _init_gemini()
            if _gemini_available:
                st.markdown(
                    '<div class="ai-status-pill gemini">🟢 Gemini 2.0 Flash AI — Active</div>',
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    '<div class="ai-status-pill local">⚡ Smart Analytics Engine — Active</div>',
                    unsafe_allow_html=True
                )
        except Exception:
            pass

    if not has_data:
        st.info("💡 No WhatsApp chat file is loaded yet. Upload your export in the sidebar to get started.")

    clicked_query = None
    if has_data:
        st.markdown("#### Suggested questions")
        col_q1, col_q2, col_q3 = st.columns(3)
        with col_q1:
            if st.button("Top participants", key=f"{key_prefix}_q_sender", use_container_width=True):
                clicked_query = "Top 5 senders"
            if st.button("Conversation summary", key=f"{key_prefix}_q_summary", use_container_width=True):
                clicked_query = "Summarize this chat"
        with col_q2:
            if st.button("Sentiment overview", key=f"{key_prefix}_q_sentiment", use_container_width=True):
                clicked_query = "What is the overall sentiment?"
            if st.button("Response-time insights", key=f"{key_prefix}_q_speed", use_container_width=True):
                clicked_query = "Who is the fastest responder?"
        with col_q3:
            if st.button("Activity patterns", key=f"{key_prefix}_q_nightowl", use_container_width=True):
                clicked_query = "Who is the night owl?"
            if st.button("Group health", key=f"{key_prefix}_q_health", use_container_width=True):
                clicked_query = "Group health score"

    st.divider()

    # Chat history display box
    chat_box = st.container(height=300 if key_prefix == "dialog" else 420)
    with chat_box:
        if not st.session_state.chat_messages:
            if has_data:
                st.caption("Your analysis will appear here. Choose a suggested question or ask your own.")
        else:
            for idx, msg in enumerate(st.session_state.chat_messages):
                with st.chat_message(msg["role"]):
                    content = msg.get("content", "")
                    if st.session_state.get('privacy_mask_names', False):
                        content = apply_privacy_mask(content, st.session_state.get('privacy_name_map', {}))
                    st.markdown(content)

                    # Render action widgets (metrics, charts, tables, downloads)
                    act = msg.get("action_data")
                    if act:
                        if 'metric_list' in act:
                            cols = st.columns(len(act['metric_list']))
                            for col, (label, val) in zip(cols, act['metric_list']):
                                col.metric(label, val)

                        if 'chart_df' in act:
                            cdf = act['chart_df']
                            st.bar_chart(cdf.set_index('label')['value'])

                        if 'table' in act:
                            st.dataframe(act['table'], use_container_width=True, hide_index=True)

                        if 'csv_bytes' in act:
                            st.download_button(
                                label="⬇️ Download CSV Report",
                                data=act['csv_bytes'],
                                file_name=act.get('csv_name', 'export.csv'),
                                mime='text/csv',
                                key=f"{key_prefix}_dl_csv_{idx}",
                                use_container_width=True
                            )

                        if 'json_bytes' in act:
                            st.download_button(
                                label="⬇️ Download JSON Data",
                                data=act['json_bytes'],
                                file_name=act.get('json_name', 'export.json'),
                                mime='application/json',
                                key=f"{key_prefix}_dl_json_{idx}",
                                use_container_width=True
                            )

    # Input handling
    user_query = st.chat_input(
        "Ask a question about this conversation" if has_data else "Load or upload a chat to ask questions",
        key=f"{key_prefix}_chat_input",
        disabled=not has_data,
    )
    active_query = clicked_query or user_query

    if active_query:
        st.session_state.chat_messages.append({"role": "user", "content": active_query})
        
        if not has_data:
            ans = "Upload a WhatsApp chat export from the sidebar before asking a question."
            action_data = None
        else:
            with st.spinner("🤖 Analyzing chat data..."):
                result = answer_question(active_query, target_df, st.session_state.get('current_session_id'))
                if len(result) == 3:
                    ans, intent_name, action_data = result
                else:
                    ans, intent_name = result
                    action_data = None
            if st.session_state.get('privacy_mask_names', False):
                ans = apply_privacy_mask(ans, st.session_state.get('privacy_name_map', {}))

        st.session_state.chat_messages.append({"role": "assistant", "content": ans, "action_data": action_data})
        st.rerun()

    # Clear chat history button
    if st.session_state.chat_messages:
        if st.button("🗑️ Clear Conversation History", key=f"{key_prefix}_clear_btn", use_container_width=True):
            st.session_state.chat_messages = []
            st.rerun()


def close_ai_dialog():
    st.session_state.show_ai_dialog_modal = False


@st.dialog("🤖 Ask me AI — WhatsApp Intelligence", width="large", on_dismiss=close_ai_dialog)
def show_ai_dialog(target_df):
    render_ai_chat_interface(target_df, key_prefix="dialog")


def render_floating_ai_button(target_df):
    """Renders the fixed floating 'Ask me AI ✦' button at the bottom-right corner."""
    with st.container(key="omni_fab_container"):
        if st.button("Ask me AI ✦", key="fab_open_ai_btn", help="Open AI Conversation Assistant"):
            st.session_state.show_ai_dialog_modal = True
            st.rerun()


# =====================================================================
# DATABASE INIT
# =====================================================================
try:
    database.init_db()
except Exception:
    pass

# =====================================================================
# SESSION STATE INITIALIZATION
# =====================================================================
defaults = {
    'df': None,
    'chat_filename': None,
    'media_assets': [],
    'current_session_id': None,
    'chat_messages': [],
    'filter_start': None,
    'filter_end': None,
    'privacy_mask_names': False,
    'privacy_hide_urls': False,
    'privacy_disable_storage': False,
    'privacy_name_map': {},
    'ai_nav_target': None,          # AI-driven navigation request
    'ai_user_filter': None,         # AI-driven user filter request
    'ai_load_sample': False,        # AI-driven sample load
    'ai_reset_filters': False,      # AI-driven filter reset
    'ai_privacy_on': False,         # AI-driven privacy toggle
    'ai_pending_action': None,      # Last AI action for feedback
    'show_ai_dialog_modal': False,  # Persist floating AI dialog across reruns
}
for key, val in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = val

# =====================================================================
# SIDEBAR
# =====================================================================
with st.sidebar:
    st.markdown(
        '<div class="sidebar-brand-card">'
        '<div class="sidebar-brand-kicker"><span>✦</span> AI-POWERED</div>'
        '<div class="sidebar-brand-title">WhatsApp<br><span>Intelligence</span></div>'
        '<div class="sidebar-brand-caption">CONVERSATION ANALYTICS</div>'
        '</div>',
        unsafe_allow_html=True
    )

    # ── Gemini AI status badge ──
    try:
        from chatbot import _init_gemini, _gemini_available
        _init_gemini()  # trigger once
        if _gemini_available:
            st.markdown(
                '<div style="background:rgba(16,185,129,0.12);border:1px solid rgba(16,185,129,0.4);'
                'border-radius:8px;padding:6px 12px;font-size:0.78rem;color:#34d399;font-weight:600;">'
                '🟢 Gemini AI — Active</div>',
                unsafe_allow_html=True
            )
    except Exception:
        pass

    # --- File Upload ---
    st.markdown(
        '<div class="sidebar-section-heading"><span class="sidebar-section-index">01</span>'
        'Upload conversation</div>',
        unsafe_allow_html=True
    )
    df_raw = st.session_state.df
    uploaded_file = st.file_uploader(
        "WhatsApp export (.txt or .zip)",
        type=["txt", "zip"],
        help="For media, export the chat with media and upload the resulting ZIP file.",
    )

    if uploaded_file is not None and st.session_state.chat_filename != uploaded_file.name:
        try:
            bytes_data = uploaded_file.getvalue()
            parsed_df, media_assets = parse_chat_upload(uploaded_file.name, bytes_data)
            if parsed_df is None or parsed_df.empty:
                st.error("⚠️ Could not parse any messages from this file. Please upload a valid WhatsApp .txt or ZIP export.")
            else:
                st.session_state.df = parsed_df
                st.session_state.chat_filename = uploaded_file.name
                st.session_state.media_assets = media_assets
                st.session_state.chat_messages = []
                st.session_state.current_session_id = None
                st.session_state.filter_start = None
                st.session_state.filter_end = None
                st.success(
                    f"✅ Parsed {uploaded_file.name} ({len(parsed_df):,} messages, "
                    f"{len(media_assets):,} attached media files)"
                )
        except Exception as e:
            st.error(f"Error parsing file: {e}")

    df_raw = st.session_state.df

    # --- User filter ---
    selected_user = "Overall"
    if df_raw is not None and not df_raw.empty:
        user_list = [u for u in df_raw['user'].unique() if u != 'group_notification']
        user_list.sort()
        user_list.insert(0, "Overall")
        selected_user = st.selectbox("👤 Analysis Scope", user_list, format_func=get_display_name)

    # --- Date Range Filter (Phase 2) ---
    if df_raw is not None and not df_raw.empty:
        st.divider()
        st.markdown("##### 📅 Date Range Filter")
        min_date = df_raw['date'].min().date()
        max_date = df_raw['date'].max().date()

        col_d1, col_d2 = st.columns(2)
        with col_d1:
            start_date = st.date_input("Start", value=st.session_state.filter_start or min_date, min_value=min_date, max_value=max_date, key="date_start")
        with col_d2:
            end_date = st.date_input("End", value=st.session_state.filter_end or max_date, min_value=min_date, max_value=max_date, key="date_end")

        col_b1, col_b2 = st.columns(2)
        with col_b1:
            if st.button("Apply", use_container_width=True, type="primary"):
                st.session_state.filter_start = start_date
                st.session_state.filter_end = end_date
                st.rerun()
        with col_b2:
            if st.button("Reset", use_container_width=True):
                st.session_state.filter_start = None
                st.session_state.filter_end = None
                st.rerun()

    # --- Privacy Mode (Phase 11) ---
    if df_raw is not None and not df_raw.empty:
        st.divider()
        st.markdown("##### 🔒 Privacy Mode")
        st.session_state.privacy_mask_names = st.checkbox("Mask participant names", value=st.session_state.privacy_mask_names)
        st.session_state.privacy_hide_urls = st.checkbox("Hide URLs", value=st.session_state.privacy_hide_urls)
        st.session_state.privacy_disable_storage = st.checkbox("Disable persistent storage", value=st.session_state.privacy_disable_storage)

        if st.button("🗑️ Clear Current Session", use_container_width=True):
            st.session_state.df = None
            st.session_state.chat_filename = None
            st.session_state.media_assets = []
            st.session_state.current_session_id = None
            st.session_state.chat_messages = []
            st.session_state.filter_start = None
            st.session_state.filter_end = None
            st.session_state.privacy_name_map = {}
            st.rerun()

    # --- Navigation ---
    if df_raw is not None and not df_raw.empty:
        st.divider()
    nav_options = [
        "🏠 Dashboard",
        "🤖 AI Assistant",
        "📊 Overview",
        "👥 Users",
        "⚖️ Compare Users",
        "📈 Activity",
        "⏱️ Response Time",
        "🔤 Content",
        "😊 Emojis",
        "🔗 Links",
        "🧠 Sentiment",
        "🔎 Search",
        "📄 Reports",
        "🗄️ Database",
    ]

    # ── AI-driven navigation override ──
    _ai_nav = st.session_state.get('ai_nav_target')
    _default_nav_idx = 0
    if _ai_nav and _ai_nav in nav_options:
        _default_nav_idx = nav_options.index(_ai_nav)
        st.session_state.ai_nav_target = None  # consume

    if df_raw is not None and not df_raw.empty:
        nav = st.radio("Navigate", nav_options, index=_default_nav_idx, label_visibility="collapsed")
    else:
        nav = "🏠 Dashboard"

    st.markdown("""
    <div class="sidebar-guide">
        <div class="sidebar-guide-eyebrow">Quick guide</div>
        <div class="sidebar-guide-title">Export a WhatsApp chat</div>
        <div class="sidebar-guide-subtitle">Export the chat with attachments</div>
        <ol>
            <li><span>Open the chat in WhatsApp.</span></li>
            <li><span>Choose <b>More</b>, then <b>Export chat</b>.</span></li>
            <li><span>Select <b>Include media</b> for attachments.</span></li>
            <li><span>Upload the <code>.zip</code> export above.</span></li>
        </ol>
    </div>
    """, unsafe_allow_html=True)


# =====================================================================
# PREPARE FILTERED DATAFRAME
# =====================================================================
df = df_raw  # original, never mutated
filtered_df = df_raw

if df is not None and not df.empty:
    # Apply date filter
    if st.session_state.filter_start and st.session_state.filter_end:
        start_dt = pd.Timestamp(st.session_state.filter_start)
        end_dt = pd.Timestamp(st.session_state.filter_end) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
        filtered_df = df[(df['date'] >= start_dt) & (df['date'] <= end_dt)].copy()
    else:
        filtered_df = df.copy()

    # Build privacy name map
    if st.session_state.privacy_mask_names:
        real_users = sorted([u for u in df['user'].unique() if u != 'group_notification'])
        if not st.session_state.privacy_name_map:
            st.session_state.privacy_name_map = {u: f"User {i+1}" for i, u in enumerate(real_users)}
    else:
        st.session_state.privacy_name_map = {}

    name_map = st.session_state.privacy_name_map

    # Save session to DB (once, if storage is enabled)
    if st.session_state.current_session_id is None and not st.session_state.privacy_disable_storage:
        try:
            stats = fetch_stats("Overall", filtered_df)
            sent = analyze_sentiment("Overall", filtered_df)
            _, user_pct = most_busy_users(filtered_df)
            sess_id = database.save_analysis_session(
                st.session_state.chat_filename or "Chat", stats, sent, user_pct
            )
            if sess_id and sess_id > 0:
                st.session_state.current_session_id = sess_id
        except Exception:
            pass


# =====================================================================
# FLOATING AI ASSISTANT ICON & MODAL (Fixed in down-side right-most corner)
# Skipped when the user is already viewing the full-page AI Assistant
# to avoid duplicate st.chat_input widgets.
# =====================================================================
if nav != "🤖 AI Assistant":
    render_floating_ai_button(filtered_df)
    if st.session_state.get('show_ai_dialog_modal', False):
        show_ai_dialog(filtered_df)


# =====================================================================
# LANDING PAGE (No data loaded)
# =====================================================================
if df is None or df.empty:
    # ——— Hero Section ———
    st.markdown("""
    <div class="hero-container">
        <div class="hero-badge">✦ AI-Powered Analytics Platform</div>
        <div class="hero-title">WhatsApp Conversation<br>Intelligence</div>
    </div>
    """, unsafe_allow_html=True)

    # ——— Feature Cards Grid ———
    st.markdown("""
    <div class="feature-grid">
        <div class="feature-card">
            <span class="f-icon">📊</span>
            <div class="f-title">Executive Dashboard</div>
            <div class="f-desc">8+ live KPI cards with engagement scores and AI-detected anomalies</div>
        </div>
        <div class="feature-card">
            <span class="f-icon">🧠</span>
            <div class="f-title">Sentiment Analysis</div>
            <div class="f-desc">NLP-powered mood tracking with timelines and per-user breakdowns</div>
        </div>
        <div class="feature-card">
            <span class="f-icon">⏱️</span>
            <div class="f-title">Response Metrics</div>
            <div class="f-desc">Average, median, and fastest response times across all participants</div>
        </div>
        <div class="feature-card">
            <span class="f-icon">⚖️</span>
            <div class="f-title">User Comparison</div>
            <div class="f-desc">Side-by-side visual comparison of up to 6 participants</div>
        </div>
        <div class="feature-card">
            <span class="f-icon">🔤</span>
            <div class="f-title">Content & Keywords</div>
            <div class="f-desc">TF-IDF topic extraction, word clouds, and trending keyword analysis</div>
        </div>
        <div class="feature-card">
            <span class="f-icon">🤖</span>
            <div class="f-title">AI Chat Assistant</div>
            <div class="f-desc">Ask questions about your chat data in plain English and get instant answers</div>
        </div>
        <div class="feature-card">
            <span class="f-icon">😊</span>
            <div class="f-title">Emoji & Media</div>
            <div class="f-desc">Deep emoji analytics, link tracking, and media sharing patterns</div>
        </div>
        <div class="feature-card">
            <span class="f-icon">📄</span>
            <div class="f-title">Export & Reports</div>
            <div class="f-desc">Generate PDF reports, CSV/Excel downloads, and SQLite persistence</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ——— Quick Start Callout ———
    st.markdown("""
    <div class="qs-callout">
        <div class="qs-title">Get started</div>
        <div class="qs-text">
            Upload a WhatsApp <b>.txt</b> export, or a <b>.zip</b> export with media, in the sidebar to explore your conversation analytics and AI assistant.
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("")

    st.stop()

# =====================================================================
# PRIVACY & PERIOD BANNERS
# =====================================================================
if st.session_state.privacy_mask_names or st.session_state.privacy_hide_urls:
    st.markdown('<div class="privacy-banner">🔒 <b>Privacy Mode Active</b> — Your WhatsApp chat may contain personal information. Participant names are masked and/or URLs are hidden.</div>', unsafe_allow_html=True)

if st.session_state.filter_start and st.session_state.filter_end:
    period_str = f"{st.session_state.filter_start.strftime('%d-%m-%Y')} → {st.session_state.filter_end.strftime('%d-%m-%Y')}"
    st.markdown(f'<div class="period-banner">📅 Analysis Period: <b>{period_str}</b></div>', unsafe_allow_html=True)

if filtered_df.empty:
    st.warning("No messages found in the selected date range. Try adjusting the filter.")
    st.stop()


# =====================================================================
# VIEW BREADCRUMB
# =====================================================================
scope_display = get_display_name(selected_user) if selected_user != 'Overall' else 'All Participants'
st.markdown(f"""
<div class="view-breadcrumb">
    <span><span class="view-breadcrumb-label">VIEW:</span> <span class="view-breadcrumb-nav">{nav}</span></span>
    <span><span class="view-breadcrumb-label">SCOPE:</span> <span class="view-breadcrumb-scope">{scope_display}</span></span>
</div>
""", unsafe_allow_html=True)


# =====================================================================
# 🤖 AI ASSISTANT VIEW
# =====================================================================
if nav == "🤖 AI Assistant":
    render_ai_chat_interface(filtered_df, key_prefix="full_page")

# =====================================================================
# 🏠 DASHBOARD
# =====================================================================
elif nav == "🏠 Dashboard":
    # ——— Dashboard Header ———
    scope_label = get_display_name(selected_user) if selected_user != 'Overall' else 'All Participants'
    st.markdown(f"""
    <div class="dash-header">
        <h2>📊 Executive Dashboard</h2>
        <p>Real-time analytics overview · Scope: <b>{scope_label}</b></p>
    </div>
    """, unsafe_allow_html=True)

    with st.spinner("Computing dashboard metrics..."):
        ext_stats = fetch_extended_stats(selected_user, filtered_df)

    # ——— KPI Row 1 ———
    cols = st.columns(4)
    render_kpi("💬", "Total Messages", f"{ext_stats['total_messages']:,}", cols[0])
    render_kpi("📝", "Total Words", f"{ext_stats['total_words']:,}", cols[1])
    render_kpi("👥", "Participants", ext_stats['users_count'], cols[2])
    render_kpi("📷", "Media Shared", f"{ext_stats['media_count']:,}", cols[3])

    # ——— KPI Row 2 ———
    cols2 = st.columns(4)
    render_kpi("🔗", "Links Shared", f"{ext_stats['links_count']:,}", cols2[0])
    render_kpi("📊", "Avg Words / Msg", ext_stats['avg_words_per_msg'], cols2[1])
    render_kpi("📈", "Avg Msgs / Day", ext_stats['avg_msgs_per_day'], cols2[2])
    render_kpi("📅", "Chat Duration", ext_stats['chat_duration'], cols2[3])

    st.markdown("")

    # ——— Advanced Intelligence Panel ———
    insights = generate_advanced_insights(filtered_df)
    st.markdown('<div class="section-title">🧠 Advanced Intelligence</div>', unsafe_allow_html=True)
    c_insight_1, c_insight_2, c_insight_3 = st.columns(3)
    render_kpi("📈", "Engagement Score", f"{insights['engagement_score']:.1f}/100", c_insight_1)
    render_kpi("⚖️", "Balance Index", f"{insights['user_balance']['balance_index']:.1f}", c_insight_2)
    render_kpi("⏰", "Peak Window", insights['peak_window']['day'] if insights['peak_window']['day'] != 'N/A' else 'N/A', c_insight_3)

    # Insight summary
    st.markdown(f'<div class="insight-card">{insights["summary"]}</div>', unsafe_allow_html=True)

    # AI-Detected patterns as pills
    if insights['anomalies']:
        pills_html = ''.join(
            f'<span class="pattern-pill {item["severity"]}">{item["severity"].upper()}: {item["message"]}</span>'
            for item in insights['anomalies']
        )
        st.markdown(f'<div class="pattern-pills">{pills_html}</div>', unsafe_allow_html=True)

    st.markdown("")

    # ——— Dashboard Charts Row 1 ———
    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="chart-panel"><h4>📈 Message Activity Trend</h4></div>', unsafe_allow_html=True)
        daily = daily_timeline(selected_user, filtered_df)
        if not daily.empty:
            fig, ax = plt.subplots(figsize=(8, 3.5))
            ax.fill_between(range(len(daily)), daily['message_count'], alpha=0.15, color=CHART_ACCENT)
            ax.plot(range(len(daily)), daily['message_count'], color=CHART_ACCENT, linewidth=2.2)
            ax.set_ylabel("Messages", fontsize=9)
            ax.set_xticks([])
            style_chart(fig, ax)
            ax.grid(True, linestyle='--', alpha=CHART_GRID_ALPHA)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.info("Not enough data for activity trend.")

    with c2:
        st.markdown('<div class="chart-panel"><h4>📅 Monthly Activity</h4></div>', unsafe_allow_html=True)
        timeline = monthly_timeline(selected_user, filtered_df)
        if not timeline.empty:
            fig, ax = plt.subplots(figsize=(8, 3.5))
            gradient_colors = [CHART_ACCENT2 if i % 2 == 0 else '#7c3aed' for i in range(len(timeline))]
            ax.bar(range(len(timeline)), timeline['message'], color=gradient_colors, alpha=0.85, width=0.7)
            ax.set_xticks(range(len(timeline)))
            ax.set_xticklabels(timeline['time'], rotation=45, ha='right', fontsize=7)
            ax.set_ylabel("Messages", fontsize=9)
            style_chart(fig, ax)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.info("Not enough data for monthly timeline.")

    # ——— Dashboard Charts Row 2 ———
    c3, c4 = st.columns(2)
    with c3:
        st.markdown('<div class="chart-panel"><h4>🏆 Top Users</h4></div>', unsafe_allow_html=True)
        busy_users, _ = most_busy_users(filtered_df)
        if not busy_users.empty:
            display_users = busy_users.head(6)
            labels = [get_display_name(u) for u in display_users.index]
            fig, ax = plt.subplots(figsize=(8, 3.5))
            colors = sns.color_palette("viridis", len(display_users))
            ax.barh(labels[::-1], display_users.values[::-1], color=colors[::-1], height=0.6)
            ax.set_xlabel("Messages", fontsize=9)
            style_chart(fig, ax)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.info("No user data available.")

    with c4:
        st.markdown('<div class="chart-panel"><h4>🧠 Sentiment Distribution</h4></div>', unsafe_allow_html=True)
        with st.spinner("Analyzing sentiment..."):
            sentiment_res = analyze_sentiment(selected_user, filtered_df)
        labels_s = ['Positive', 'Neutral', 'Negative']
        sizes = [sentiment_res['pos_percent'], sentiment_res['neu_percent'], sentiment_res['neg_percent']]
        colors_pie = ['#10b981', '#64748b', '#ef4444']
        explode = (0.03, 0.01, 0.03)
        fig, ax = plt.subplots(figsize=(5, 3.5))
        wedges, texts, autotexts = ax.pie(
            sizes, labels=labels_s, autopct='%1.1f%%', colors=colors_pie,
            startangle=140, explode=explode,
            textprops={'color': 'white', 'fontsize': 9, 'fontweight': '600'},
            wedgeprops={'linewidth': 2, 'edgecolor': CHART_BG}
        )
        ax.axis('equal')
        fig.patch.set_facecolor(CHART_BG)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    # ——— Dashboard Row 3 — top emojis & top words ———
    c5, c6 = st.columns(2)
    with c5:
        st.markdown('<div class="chart-panel"><h4>😊 Top Emojis</h4></div>', unsafe_allow_html=True)
        emoji_df = emoji_helper(selected_user, filtered_df)
        if not emoji_df.empty:
            st.dataframe(emoji_df.head(8), use_container_width=True, hide_index=True, height=250)
        else:
            st.info("No emojis found.")

    with c6:
        st.markdown('<div class="chart-panel"><h4>🔤 Top Words</h4></div>', unsafe_allow_html=True)
        common_words = most_common_words(selected_user, filtered_df, top_n=8)
        if not common_words.empty:
            st.dataframe(common_words, use_container_width=True, hide_index=True, height=250)
        else:
            st.info("No word data available.")

    # ——— Dashboard Row 4 — media shared by type ———
    media_data = media_analytics(filtered_df, st.session_state.media_assets)
    st.markdown('<div class="section-title">📷 Media Analysis</div>', unsafe_allow_html=True)
    media_chart, media_files = st.columns(2)
    with media_chart:
        st.markdown('<div class="chart-panel"><h4>Image, Audio & Video Breakdown</h4></div>', unsafe_allow_html=True)
        type_distribution = media_data['type_distribution']
        if not type_distribution.empty:
            fig, ax = plt.subplots(figsize=(8, 3.5))
            colors = sns.color_palette("viridis", len(type_distribution))
            ax.barh(type_distribution['Type'][::-1], type_distribution['Count'][::-1], color=colors[::-1])
            ax.set_xlabel("Files / Media Messages", fontsize=9)
            style_chart(fig, ax)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.info("No media files or media messages found in this chat.")

    with media_files:
        st.markdown('<div class="chart-panel"><h4>Attached Files</h4></div>', unsafe_allow_html=True)
        if not media_data['attachments'].empty:
            attachment_table = media_data['attachments'].drop(columns=['Asset ID']).copy()
            if st.session_state.privacy_mask_names:
                attachment_table['User'] = attachment_table['User'].map(
                    lambda user: get_display_name(user) if user != 'Unmatched' else user
                )
            st.dataframe(attachment_table, use_container_width=True, hide_index=True, height=250)
            render_attached_media_previews(media_data, st.session_state.media_assets, "dashboard_media")
        else:
            st.info("Upload a WhatsApp ZIP exported with Include media to view attached files here.")


# =====================================================================
# 📊 OVERVIEW
# =====================================================================
elif nav == "📊 Overview":
    st.subheader(f"📊 Chat Overview — {get_display_name(selected_user) if selected_user != 'Overall' else 'Overall'}")
    stats = fetch_stats(selected_user, filtered_df)

    c1, c2, c3, c4, c5 = st.columns(5)
    render_kpi("💬", "Total Messages", f"{stats['total_messages']:,}", c1)
    render_kpi("📝", "Total Words", f"{stats['total_words']:,}", c2)
    render_kpi("📷", "Media Shared", f"{stats['media_count']:,}", c3)
    render_kpi("🔗", "Links Shared", f"{stats['links_count']:,}", c4)
    render_kpi("👥", "Participants", stats['users_count'], c5)

    st.markdown('<div class="section-title">📋 Message Data Explorer</div>', unsafe_allow_html=True)
    display_df = filtered_df if selected_user == 'Overall' else filtered_df[filtered_df['user'] == selected_user]
    media_asset_lookup = {asset['id']: asset for asset in st.session_state.media_assets}
    media_details = [
        get_row_media_details(row, media_asset_lookup)
        for _, row in display_df.iterrows()
    ]

    # Apply privacy masking for display
    if st.session_state.privacy_mask_names:
        show_df = display_df[['date', 'user', 'message', 'word_count', 'is_media', 'url_count', 'emoji_count']].copy()
        show_df['user'] = show_df['user'].map(lambda u: get_display_name(u))
    else:
        show_df = display_df[['date', 'user', 'message', 'word_count', 'is_media', 'url_count', 'emoji_count']].copy()

    show_df['Media Type'] = [details[0] for details in media_details]
    show_df['Attached File(s)'] = [details[1] for details in media_details]
    if st.session_state.privacy_hide_urls:
        show_df = show_df.copy()
        show_df['message'] = show_df['message'].str.replace(r'https?://\S+', '[URL hidden]', regex=True)

    st.dataframe(show_df, use_container_width=True, height=400)


# =====================================================================
# 👥 USER ANALYSIS
# =====================================================================
elif nav == "👥 Users":
    st.subheader("👥 User Contribution & Activity Breakdown")

    busy_users, user_percent = most_busy_users(filtered_df)

    if not busy_users.empty:
        col1, col2 = st.columns([3, 2])
        with col1:
            st.markdown("#### 🏆 Most Active Users")
            fig, ax = plt.subplots(figsize=(8, 4.5))
            labels = [get_display_name(u) for u in busy_users.index]
            colors = sns.color_palette("viridis", len(busy_users))
            sns.barplot(x=labels, y=busy_users.values, ax=ax, palette=colors)
            plt.xticks(rotation=45, ha='right')
            ax.set_ylabel("Messages Sent")
            style_chart(fig, ax)
            st.pyplot(fig)
            plt.close(fig)

        with col2:
            st.markdown("#### 📊 Percentage Share")
            disp_pct = user_percent.copy()
            if st.session_state.privacy_mask_names:
                disp_pct['user'] = disp_pct['user'].map(lambda u: get_display_name(u))
            st.dataframe(disp_pct, use_container_width=True, height=350, hide_index=True)
    else:
        st.info("No individual user messages found.")


# =====================================================================
# ⚖️ COMPARE USERS
# =====================================================================
elif nav == "⚖️ Compare Users":
    st.subheader("⚖️ User Comparison")
    all_users = [u for u in filtered_df['user'].unique() if u != 'group_notification']

    if len(all_users) < 2:
        st.info("Need at least 2 participants to compare.")
    else:
        display_options = [get_display_name(u) for u in all_users]
        reverse_map = {get_display_name(u): u for u in all_users}

        selected_display = st.multiselect(
            "Select users to compare",
            display_options,
            default=display_options[:2] if len(display_options) >= 2 else display_options,
            max_selections=6
        )
        selected_real = [reverse_map[d] for d in selected_display if d in reverse_map]

        if len(selected_real) >= 2:
            with st.spinner("Comparing users..."):
                comp_df = compare_users(selected_real, filtered_df)

            if not comp_df.empty:
                # Apply privacy masking
                if st.session_state.privacy_mask_names:
                    comp_df['User'] = comp_df['User'].map(lambda u: get_display_name(u))

                st.dataframe(comp_df, use_container_width=True, hide_index=True)

                # Comparison bar charts (responsive grid of individual charts)
                st.markdown("#### 📊 Visual Comparison")
                metrics_to_plot = ['Messages', 'Words', 'Media', 'Links', 'Emojis']
                comp_colors = sns.color_palette("viridis", len(comp_df))
                for row_start in range(0, len(metrics_to_plot), 3):
                    row_metrics = metrics_to_plot[row_start:row_start + 3]
                    row_cols = st.columns(len(row_metrics))
                    for col, metric in zip(row_cols, row_metrics):
                        with col:
                            fig, ax = plt.subplots(figsize=(5.5, 3.6))
                            ax.bar(comp_df['User'], comp_df[metric], color=comp_colors)
                            ax.set_title(metric, fontsize=11, color=CHART_TEXT, fontweight='bold')
                            ax.tick_params(axis='x', rotation=35, labelsize=8)
                            style_chart(fig, ax)
                            st.pyplot(fig)
                            plt.close(fig)
            else:
                st.warning("Could not generate comparison for selected users.")
        else:
            st.info("Select at least 2 users to compare.")


# =====================================================================
# 📈 ACTIVITY & HEATMAPS
# =====================================================================
elif nav == "📈 Activity":
    st.subheader(f"📈 Temporal Activity Patterns — {get_display_name(selected_user) if selected_user != 'Overall' else 'Overall'}")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### 📅 Monthly Timeline")
        timeline = monthly_timeline(selected_user, filtered_df)
        if not timeline.empty:
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.plot(timeline['time'], timeline['message'], color=CHART_ACCENT, marker='o', linewidth=2.5)
            plt.xticks(rotation=45, ha='right')
            ax.set_ylabel("Message Volume")
            style_chart(fig, ax)
            ax.grid(True, linestyle='--', alpha=CHART_GRID_ALPHA)
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.info("Not enough data for monthly timeline.")

    with c2:
        st.markdown("#### 📆 Daily Activity Timeline")
        daily = daily_timeline(selected_user, filtered_df)
        if not daily.empty:
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.plot(daily['date'], daily['message_count'], color=CHART_ACCENT2, linewidth=2)
            plt.xticks(rotation=45, ha='right')
            ax.set_ylabel("Message Volume")
            style_chart(fig, ax)
            ax.grid(True, linestyle='--', alpha=CHART_GRID_ALPHA)
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.info("Not enough data for daily timeline.")

    c3, c4 = st.columns(2)
    with c3:
        st.markdown("#### 🗓️ Most Active Days of Week")
        week_map = week_activity_map(selected_user, filtered_df)
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.barplot(x=week_map.index, y=week_map.values, ax=ax, palette='mako')
        plt.xticks(rotation=30)
        style_chart(fig, ax)
        st.pyplot(fig)
        plt.close(fig)

    with c4:
        st.markdown("#### 🌙 Most Active Months")
        m_map = month_activity_map(selected_user, filtered_df)
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.barplot(x=m_map.index, y=m_map.values, ax=ax, palette='rocket')
        plt.xticks(rotation=45, ha='right')
        style_chart(fig, ax)
        st.pyplot(fig)
        plt.close(fig)

    st.markdown("#### 🕒 Hourly Activity Heatmap (Day vs Hour)")
    heat_df = activity_heatmap(selected_user, filtered_df)
    if not heat_df.empty:
        fig, ax = plt.subplots(figsize=(12, 5.5))
        sns.heatmap(heat_df, cmap='crest', linewidths=0.5, linecolor='#1e293b', ax=ax, cbar_kws={'label': 'Messages'})
        plt.xticks(rotation=45, ha='right')
        style_chart(fig, ax)
        st.pyplot(fig)
        plt.close(fig)


# =====================================================================
# ⏱️ RESPONSE TIME
# =====================================================================
elif nav == "⏱️ Response Time":
    st.subheader("⏱️ Response Time Analysis")

    with st.spinner("Calculating response times..."):
        rt = calculate_response_times(filtered_df)

    if rt['total_responses'] == 0:
        st.info("Not enough consecutive messages from different users to calculate response times. This typically requires a group chat or a two-person conversation with back-and-forth exchanges.")
    else:
        # KPI cards
        cols = st.columns(4)
        render_kpi("⏱️", "Average Response", format_response_time(rt['avg_seconds']), cols[0])
        render_kpi("📊", "Median Response", format_response_time(rt['median_seconds']), cols[1])
        render_kpi("⚡", "Fastest Response", format_response_time(rt['fastest_seconds']), cols[2])
        render_kpi("🐌", "Longest Gap", format_response_time(rt['longest_seconds']), cols[3])

        st.markdown(f"*Based on **{rt['total_responses']:,}** measured responses (gaps > 24h excluded)*")

        # By user table
        if not rt['by_user'].empty:
            st.markdown("#### 👤 Response Time by User")
            by_user_display = rt['by_user'].copy()
            by_user_display['avg_response'] = by_user_display['avg_response'].apply(format_response_time)
            by_user_display['median_response'] = by_user_display['median_response'].apply(format_response_time)
            by_user_display['fastest'] = by_user_display['fastest'].apply(format_response_time)
            by_user_display['slowest'] = by_user_display['slowest'].apply(format_response_time)
            if st.session_state.privacy_mask_names:
                by_user_display['user'] = by_user_display['user'].map(lambda u: get_display_name(u))
            by_user_display.columns = ['User', 'Avg Response', 'Median', 'Fastest', 'Slowest', 'Count']
            st.dataframe(by_user_display, use_container_width=True, hide_index=True)

        # By hour chart
        c1, c2 = st.columns(2)
        with c1:
            if not rt['by_hour'].empty:
                st.markdown("#### 🕐 Avg Response Time by Hour")
                fig, ax = plt.subplots(figsize=(8, 4))
                by_hour = rt['by_hour'].sort_values('hour')
                ax.bar(by_hour['hour'], by_hour['avg_response'] / 60, color=CHART_ACCENT, alpha=0.8)
                ax.set_xlabel("Hour of Day")
                ax.set_ylabel("Avg Response (minutes)")
                style_chart(fig, ax)
                st.pyplot(fig)
                plt.close(fig)

        with c2:
            if not rt['by_day'].empty:
                st.markdown("#### 📅 Avg Response Time by Day")
                fig, ax = plt.subplots(figsize=(8, 4))
                by_day = rt['by_day']
                ax.bar(by_day['day_name'].astype(str), by_day['avg_response'] / 60, color=CHART_ACCENT2, alpha=0.8)
                ax.set_ylabel("Avg Response (minutes)")
                plt.xticks(rotation=30)
                style_chart(fig, ax)
                st.pyplot(fig)
                plt.close(fig)


# =====================================================================
# 🔤 CONTENT & TOPICS
# =====================================================================
elif nav == "🔤 Content":
    st.subheader(f"🔤 Content, Vocabulary & Topics — {get_display_name(selected_user) if selected_user != 'Overall' else 'Overall'}")

    # Wordcloud
    st.markdown("#### ☁️ Word Cloud")
    try:
        with st.spinner("Generating word cloud..."):
            wc = create_wordcloud(selected_user, filtered_df)
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.imshow(wc, interpolation='bilinear')
        ax.axis('off')
        fig.patch.set_facecolor(CHART_BG)
        st.pyplot(fig)
        plt.close(fig)
    except Exception:
        st.warning("Could not generate WordCloud from available text.")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### 🔠 Most Frequent Words")
        common_words = most_common_words(selected_user, filtered_df, top_n=15)
        if not common_words.empty:
            fig, ax = plt.subplots(figsize=(7, 5))
            sns.barplot(x='count', y='word', data=common_words, palette='cool', ax=ax)
            style_chart(fig, ax)
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.info("No common words found.")

    with col2:
        st.markdown("#### 📈 Keyword Trends Over Time")
        with st.spinner("Analyzing keyword trends..."):
            trends = keyword_trends(filtered_df, top_n=6)
        if not trends.empty:
            fig, ax = plt.subplots(figsize=(7, 5))
            for kw in trends['keyword'].unique():
                kw_data = trends[trends['keyword'] == kw]
                ax.plot(kw_data['year_month'], kw_data['count'], marker='o', label=kw, linewidth=1.5)
            ax.legend(fontsize=7, loc='upper left', facecolor=CHART_BG, edgecolor='#334155', labelcolor='white')
            ax.set_ylabel("Frequency")
            plt.xticks(rotation=45, ha='right', fontsize=7)
            style_chart(fig, ax)
            ax.grid(True, linestyle='--', alpha=CHART_GRID_ALPHA)
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.info("Not enough data for keyword trends.")

    # Topic Clusters
    st.markdown("#### 🧩 Topic Clusters")
    st.caption("Algorithm: TF-IDF keyword extraction with frequency-based grouping. These are keyword clusters, not statistical topic models.")
    with st.spinner("Extracting topic clusters..."):
        topics = extract_topic_clusters(filtered_df)
    if topics:
        for t in topics:
            kw_str = ", ".join(t['keywords'])
            st.markdown(f"**{t['topic']}**: {kw_str} *(relevance: {t['score']})*")
    else:
        st.info("Not enough text data for topic extraction.")


# =====================================================================
# 😊 EMOJIS
# =====================================================================
elif nav == "😊 Emojis":
    st.subheader(f"😊 Emoji Analytics — {get_display_name(selected_user) if selected_user != 'Overall' else 'Overall'}")

    emoji_pct = emoji_message_percentage(filtered_df)
    emoji_df = emoji_helper(selected_user, filtered_df)

    cols = st.columns(3)
    render_kpi("😊", "Unique Emojis", len(emoji_df), cols[0])
    render_kpi("📊", "Total Usage", f"{emoji_df['count'].sum():,}" if not emoji_df.empty else "0", cols[1])
    render_kpi("📝", "Messages with Emojis", f"{emoji_pct}%", cols[2])

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### 🏆 Top Emojis")
        if not emoji_df.empty:
            fig, ax = plt.subplots(figsize=(7, 5))
            top_em = emoji_df.head(10)
            ax.barh(top_em['emoji'][::-1], top_em['count'][::-1], color=sns.color_palette("viridis", len(top_em)))
            ax.set_xlabel("Usage Count")
            style_chart(fig, ax)
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.info("No emojis found.")

    with c2:
        st.markdown("#### 👤 Emoji Usage by User")
        eu = emoji_by_user(filtered_df)
        if not eu.empty:
            if st.session_state.privacy_mask_names:
                eu['User'] = eu['User'].map(lambda u: get_display_name(u))
            st.dataframe(eu, use_container_width=True, hide_index=True, height=350)
        else:
            st.info("No emoji data by user.")

    st.markdown("#### 📈 Emoji Usage Over Time")
    eot = emoji_over_time(filtered_df)
    if not eot.empty:
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.bar(eot['month'], eot['emoji_count'], color=CHART_ACCENT, alpha=0.85)
        ax.set_ylabel("Emoji Count")
        plt.xticks(rotation=45, ha='right', fontsize=8)
        style_chart(fig, ax)
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.info("Not enough data for emoji timeline.")


# =====================================================================
# 🔗 LINKS
# =====================================================================
elif nav == "🔗 Links":
    st.subheader("🔗 Link & URL Analytics")

    link_data = link_analytics(filtered_df)

    cols = st.columns(3)
    render_kpi("🔗", "Total Links", f"{link_data['total_links']:,}", cols[0])
    render_kpi("🌐", "Unique Domains", len(link_data['top_domains']) if not link_data['top_domains'].empty else 0, cols[1])
    render_kpi("👥", "Users Sharing Links", len(link_data['by_user']) if not link_data['by_user'].empty else 0, cols[2])

    if link_data['total_links'] == 0:
        st.info("No links/URLs found in this chat.")
    else:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### 🌐 Top Domains")
            if not link_data['top_domains'].empty and not st.session_state.privacy_hide_urls:
                fig, ax = plt.subplots(figsize=(7, 5))
                td = link_data['top_domains'].head(10)
                ax.barh(td['Domain'][::-1], td['Count'][::-1], color=sns.color_palette("cool", len(td)))
                ax.set_xlabel("Count")
                style_chart(fig, ax)
                st.pyplot(fig)
                plt.close(fig)
            elif st.session_state.privacy_hide_urls:
                st.info("URLs hidden due to Privacy Mode.")
            else:
                st.info("No domain data available.")

        with c2:
            st.markdown("#### 👤 Links by User")
            if not link_data['by_user'].empty:
                disp_lu = link_data['by_user'].copy()
                if st.session_state.privacy_mask_names:
                    disp_lu['User'] = disp_lu['User'].map(lambda u: get_display_name(u))
                st.dataframe(disp_lu, use_container_width=True, hide_index=True, height=300)

        if not link_data['by_month'].empty:
            st.markdown("#### 📅 Links by Month")
            fig, ax = plt.subplots(figsize=(10, 4))
            ax.bar(link_data['by_month']['Month'], link_data['by_month']['Links'], color=CHART_ACCENT2, alpha=0.85)
            ax.set_ylabel("Links Shared")
            plt.xticks(rotation=45, ha='right', fontsize=8)
            style_chart(fig, ax)
            st.pyplot(fig)
            plt.close(fig)


# =====================================================================
# 🧠 SENTIMENT
# =====================================================================
elif nav == "🧠 Sentiment":
    st.subheader(f"🧠 Sentiment & Tone Analysis — {get_display_name(selected_user) if selected_user != 'Overall' else 'Overall'}")

    with st.spinner("Analyzing sentiment..."):
        sentiment_res = analyze_sentiment(selected_user, filtered_df)

    score = sentiment_res['overall_score']
    if score > 0.05:
        badge_html = f"<span class='badge-positive'>Positive 😊 (Score: {score})</span>"
    elif score < -0.05:
        badge_html = f"<span class='badge-negative'>Negative 😟 (Score: {score})</span>"
    else:
        badge_html = f"<span class='badge-neutral'>Neutral 😐 (Score: {score})</span>"

    st.markdown(f"**Overall Chat Polarity**: {badge_html}", unsafe_allow_html=True)
    st.write("")

    c1, c2 = st.columns([1, 2])
    with c1:
        st.markdown("#### 🥧 Sentiment Distribution")
        labels = ['Positive', 'Neutral', 'Negative']
        sizes = [sentiment_res['pos_percent'], sentiment_res['neu_percent'], sentiment_res['neg_percent']]
        colors = ['#10b981', '#64748b', '#ef4444']
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.pie(sizes, labels=labels, autopct='%1.1f%%', colors=colors, startangle=140, textprops={'color': 'white'})
        ax.axis('equal')
        fig.patch.set_facecolor(CHART_BG)
        st.pyplot(fig)
        plt.close(fig)

    with c2:
        st.markdown("#### 📈 Sentiment Trend Over Time")
        sent_time = sentiment_res['sentiment_timeline']
        if not sent_time.empty:
            fig, ax = plt.subplots(figsize=(8, 4.5))
            ax.plot(sent_time['date'], sent_time['avg_polarity'], color=CHART_ACCENT, marker='.', linewidth=2)
            ax.axhline(0, color='#94a3b8', linestyle='--', alpha=0.5)
            plt.xticks(rotation=45, ha='right')
            ax.set_ylabel("Polarity Score (-1.0 to +1.0)")
            style_chart(fig, ax)
            st.pyplot(fig)
            plt.close(fig)

    st.markdown("#### 👥 User-Wise Sentiment Scores")
    if not sentiment_res['user_sentiment'].empty:
        user_sent_disp = sentiment_res['user_sentiment'].copy()
        if st.session_state.privacy_mask_names:
            user_sent_disp['user'] = user_sent_disp['user'].map(lambda u: get_display_name(u))
        st.dataframe(user_sent_disp, use_container_width=True, hide_index=True)


# =====================================================================
# 🔎 SEARCH
# =====================================================================
elif nav == "🔎 Search":
    st.subheader("🔎 Advanced Message Search")

    clean_search_df = filtered_df[filtered_df['user'] != 'group_notification']

    col1, col2 = st.columns(2)
    with col1:
        search_text = st.text_input("🔍 Search message text", placeholder="e.g. project deployment")
    with col2:
        all_users_search = ['All Users'] + sorted([u for u in clean_search_df['user'].unique()])
        search_user = st.selectbox("👤 User", all_users_search)

    col3, col4 = st.columns(2)
    with col3:
        search_type = st.selectbox("📌 Message Type", ["All", "Text Only", "Media Only", "Links Only", "With Emojis"])
    with col4:
        # Date range for search (uses main filter dates)
        pass

    # Apply search filters
    results = clean_search_df.copy()
    if search_text:
        results = results[results['message'].str.contains(search_text, case=False, na=False)]
    if search_user != 'All Users':
        results = results[results['user'] == search_user]
    if search_type == "Text Only":
        results = results[~results['is_media']]
    elif search_type == "Media Only":
        results = results[results['is_media']]
    elif search_type == "Links Only":
        results = results[results['url_count'] > 0]
    elif search_type == "With Emojis":
        results = results[results['emoji_count'] > 0]

    st.markdown(f"**Results: {len(results):,} messages found**")

    if not results.empty:
        disp_results = results[['date', 'user', 'message', 'word_count']].copy()
        if st.session_state.privacy_mask_names:
            disp_results['user'] = disp_results['user'].map(lambda u: get_display_name(u))
        if st.session_state.privacy_hide_urls:
            disp_results['message'] = disp_results['message'].str.replace(r'https?://\S+', '[URL hidden]', regex=True)
        st.dataframe(disp_results, use_container_width=True, height=400, hide_index=True)

        # CSV download
        csv_data = disp_results.to_csv(index=False).encode('utf-8')
        st.download_button("📥 Download Search Results (CSV)", csv_data, "search_results.csv", "text/csv", use_container_width=True)
    else:
        st.info("No messages match your search criteria.")


# =====================================================================
# 📄 REPORTS
# =====================================================================
elif nav == "📄 Reports":
    st.subheader("📄 Reports & Exports")

    # --- Chat Summary (Phase 13) ---
    st.markdown("#### 📋 Chat Summary")
    with st.spinner("Generating summary..."):
        summary = generate_chat_summary(filtered_df)

    if 'error' not in summary:
        ext_stats = fetch_extended_stats(selected_user, filtered_df)

        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"**📅 Duration**: {summary['chat_duration']}")
            st.markdown(f"**💬 Total Messages**: {summary['total_messages']:,}")
            st.markdown(f"**📝 Total Words**: {summary['total_words']:,}")
            st.markdown(f"**👥 Participants**: {summary['participants']}")
            st.markdown(f"**📊 Avg Words/Msg**: {summary['avg_words_per_msg']}")
            st.markdown(f"**📈 Avg Msgs/Day**: {summary['avg_msgs_per_day']}")
        with c2:
            st.markdown(f"**📷 Media**: {summary['media_count']:,} ({summary['media_percentage']}%)")
            st.markdown(f"**🔗 Links**: {summary['links_count']:,}")
            st.markdown(f"**🗓️ Most Active Day**: {summary['most_active_day_of_week']}")
            sent = summary['sentiment']
            st.markdown(f"**🧠 Sentiment**: {sent['positive']}% Pos / {sent['neutral']}% Neu / {sent['negative']}% Neg")
            if summary['top_keywords']:
                st.markdown(f"**🔤 Top Keywords**: {', '.join(summary['top_keywords'][:6])}")
            if summary['top_emojis']:
                emoji_str = '  '.join([f"{e['emoji']} ({e['count']})" for e in summary['top_emojis'][:5]])
                st.markdown(f"**😊 Top Emojis**: {emoji_str}")

        st.divider()

        # --- PDF Report (Phase 14) ---
        st.markdown("#### 📥 Download Reports")

        # PDF
        try:
            from report_generator import generate_pdf_report
            with st.spinner("Generating PDF report..."):
                sentiment_res = analyze_sentiment(selected_user, filtered_df)
                busy_users, _ = most_busy_users(filtered_df)
                rt = calculate_response_times(filtered_df)
                common_words = most_common_words(selected_user, filtered_df, top_n=15)
                emoji_df = emoji_helper(selected_user, filtered_df)
                link_data = link_analytics(filtered_df)
                media_data = media_analytics(filtered_df, st.session_state.media_assets)

                period_str = ""
                if st.session_state.filter_start and st.session_state.filter_end:
                    period_str = f"{st.session_state.filter_start.strftime('%d-%m-%Y')} to {st.session_state.filter_end.strftime('%d-%m-%Y')}"

                pdf_bytes = generate_pdf_report(
                    summary=summary,
                    ext_stats=ext_stats,
                    sentiment=sentiment_res,
                    busy_users_series=busy_users,
                    response_times=rt,
                    common_words=common_words,
                    emoji_df=emoji_df,
                    link_data=link_data,
                    media_data=media_data,
                    analysis_period=period_str,
                    privacy_mode=st.session_state.privacy_mask_names,
                    user_name_map=st.session_state.privacy_name_map if st.session_state.privacy_mask_names else None,
                )

            pdf_payload = pdf_bytes if isinstance(pdf_bytes, (bytes, bytearray)) else bytes(pdf_bytes)
            st.download_button(
                "📥 Download PDF Report",
                data=bytes(pdf_payload) if isinstance(pdf_payload, bytearray) else pdf_payload,
                file_name="whatsapp_conversation_intelligence_report.pdf",
                mime="application/pdf",
                use_container_width=True,
                type="primary"
            )
        except Exception as e:
            st.warning(f"PDF generation unavailable: {e}")

        # --- CSV / Excel Exports (Phase 15) ---
        st.markdown("#### 📊 Data Exports")

        export_cols = st.columns(3)

        # Filtered Data CSV
        with export_cols[0]:
            export_df = filtered_df[filtered_df['user'] != 'group_notification'][['date', 'user', 'message', 'word_count', 'is_media', 'url_count', 'emoji_count']].copy()
            if st.session_state.privacy_mask_names:
                export_df['user'] = export_df['user'].map(lambda u: get_display_name(u))
            if st.session_state.privacy_hide_urls:
                export_df['message'] = export_df['message'].str.replace(r'https?://\S+', '[URL hidden]', regex=True)
            csv = export_df.to_csv(index=False).encode('utf-8')
            st.download_button("📥 Filtered Data CSV", csv, "filtered_data.csv", "text/csv", use_container_width=True)

        # User Statistics CSV
        with export_cols[1]:
            _, user_pct = most_busy_users(filtered_df)
            if st.session_state.privacy_mask_names:
                user_pct_exp = user_pct.copy()
                user_pct_exp['user'] = user_pct_exp['user'].map(lambda u: get_display_name(u))
            else:
                user_pct_exp = user_pct
            csv2 = user_pct_exp.to_csv(index=False).encode('utf-8')
            st.download_button("📥 User Statistics CSV", csv2, "user_statistics.csv", "text/csv", use_container_width=True)

        # Emoji Statistics CSV
        with export_cols[2]:
            emoji_exp = emoji_helper(selected_user, filtered_df)
            csv3 = emoji_exp.to_csv(index=False).encode('utf-8') if not emoji_exp.empty else b"emoji,count\n"
            st.download_button("📥 Emoji Statistics CSV", csv3, "emoji_statistics.csv", "text/csv", use_container_width=True)

        export_cols2 = st.columns(3)

        # Word Statistics CSV
        with export_cols2[0]:
            words_exp = most_common_words(selected_user, filtered_df, top_n=50)
            csv4 = words_exp.to_csv(index=False).encode('utf-8') if not words_exp.empty else b"word,count\n"
            st.download_button("📥 Word Statistics CSV", csv4, "word_statistics.csv", "text/csv", use_container_width=True)

        # Response Time CSV
        with export_cols2[1]:
            rt_data = calculate_response_times(filtered_df)
            if not rt_data['by_user'].empty:
                rt_exp = rt_data['by_user'].copy()
                if st.session_state.privacy_mask_names:
                    rt_exp['user'] = rt_exp['user'].map(lambda u: get_display_name(u))
                csv5 = rt_exp.to_csv(index=False).encode('utf-8')
            else:
                csv5 = b"user,avg_response,median_response,fastest,slowest,count\n"
            st.download_button("📥 Response Time CSV", csv5, "response_times.csv", "text/csv", use_container_width=True)

        # Excel Report
        with export_cols2[2]:
            try:
                output = io.BytesIO()
                with pd.ExcelWriter(output, engine='openpyxl') as writer:
                    export_df.to_excel(writer, sheet_name='Messages', index=False)
                    if not user_pct_exp.empty:
                        user_pct_exp.to_excel(writer, sheet_name='Users', index=False)
                    if not emoji_exp.empty:
                        emoji_exp.to_excel(writer, sheet_name='Emojis', index=False)
                    if not words_exp.empty:
                        words_exp.to_excel(writer, sheet_name='Words', index=False)
                excel_data = output.getvalue()
                st.download_button("📥 Excel Report", excel_data, "whatsapp_conversation_intelligence_report.xlsx",
                                   "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                                   use_container_width=True)
            except Exception as e:
                st.warning(f"Excel export unavailable: {e}")
    else:
        st.warning(summary.get('error', 'Could not generate summary.'))


# =====================================================================
# 🗄️ DATABASE
# =====================================================================
elif nav == "🗄️ Database":
    st.subheader("🗄️ Database Records & Saved Sessions")

    c1, c2 = st.columns([3, 1])
    with c1:
        st.markdown("#### 📁 Saved Analysis Sessions")
    with c2:
        if st.button("🗑️ Clear All History"):
            database.clear_all_history()
            st.session_state.current_session_id = None
            st.success("Database records cleared.")
            st.rerun()

    try:
        sessions_df = database.get_all_sessions()
        if not sessions_df.empty:
            st.dataframe(sessions_df, use_container_width=True, hide_index=True)
        else:
            st.info("No recorded sessions in database yet.")
    except Exception:
        st.warning("Could not load database sessions.")

    st.markdown("#### 💬 Chatbot Interaction Logs")
    try:
        chat_logs_df = database.get_chatbot_history(st.session_state.current_session_id)
        if not chat_logs_df.empty:
            display_cols = [c for c in ['timestamp', 'user_query', 'query_type', 'bot_response'] if c in chat_logs_df.columns]
            st.dataframe(chat_logs_df[display_cols], use_container_width=True, hide_index=True)
        else:
            st.info("No chatbot questions logged for this session yet.")
    except Exception:
        st.warning("Could not load chatbot history.")

    # Interaction Network (Phase 6) — placed here as a bonus section
    st.divider()
    st.markdown("#### 🕸️ Conversation Interaction Network")
    st.caption("⚠️ Inferred from message sequence — not actual WhatsApp reply metadata.")

    with st.spinner("Building interaction network..."):
        network = build_interaction_network(filtered_df)

    if not network['pairs'].empty:
        pairs_disp = network['pairs'].copy()
        if st.session_state.privacy_mask_names:
            pairs_disp['User A'] = pairs_disp['User A'].map(lambda u: get_display_name(u))
            pairs_disp['User B'] = pairs_disp['User B'].map(lambda u: get_display_name(u))
        st.dataframe(pairs_disp, use_container_width=True, hide_index=True)

        # Network graph
        try:
            import networkx as nx
            G = nx.Graph()
            for _, row in network['pairs'].iterrows():
                u_a = get_display_name(row['User A'])
                u_b = get_display_name(row['User B'])
                G.add_edge(u_a, u_b, weight=row['Interactions'])

            if len(G.nodes) > 1:
                fig, ax = plt.subplots(figsize=(8, 6))
                pos = nx.spring_layout(G, seed=42, k=2)
                weights = [G[u][v]['weight'] for u, v in G.edges()]
                max_w = max(weights) if weights else 1
                widths = [1 + (w / max_w) * 5 for w in weights]

                nx.draw_networkx_nodes(G, pos, ax=ax, node_size=800, node_color=CHART_ACCENT, alpha=0.9)
                nx.draw_networkx_labels(G, pos, ax=ax, font_size=8, font_color='white', font_weight='bold')
                nx.draw_networkx_edges(G, pos, ax=ax, width=widths, edge_color='#64748b', alpha=0.6)

                edge_labels = {(u, v): d['weight'] for u, v, d in G.edges(data=True)}
                nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, ax=ax, font_size=7, font_color='#94a3b8')

                ax.set_facecolor(CHART_BG)
                fig.patch.set_facecolor(CHART_BG)
                ax.axis('off')
                st.pyplot(fig)
                plt.close(fig)
        except ImportError:
            st.info("Install `networkx` for network visualization.")
        except Exception as e:
            st.warning(f"Could not render network graph: {e}")
    else:
        st.info("Not enough interaction data to build a network.")

    # Media Analytics (Phase 10) — displayed as bonus section in Database/Overview
    st.divider()
    st.markdown("#### 📷 Media Analytics")
    media_data = media_analytics(filtered_df, st.session_state.media_assets)
    cols = st.columns(4)
    render_kpi("📷", "Total Media", f"{media_data['total_media']:,}", cols[0])
    render_kpi("📊", "Media %", f"{media_data['media_percentage']}%", cols[1])
    render_kpi("📁", "Media Types", len(media_data['type_distribution']) if not media_data['type_distribution'].empty else 0, cols[2])
    render_kpi("📎", "Attached Files", f"{media_data['total_attachments']:,}", cols[3])

    if media_data['total_media'] > 0:
        c1, c2 = st.columns(2)
        with c1:
            if not media_data['type_distribution'].empty:
                st.markdown("**Type Distribution**")
                st.dataframe(media_data['type_distribution'], use_container_width=True, hide_index=True)
        with c2:
            if not media_data['by_user'].empty:
                st.markdown("**Media by User**")
                mu = media_data['by_user'].copy()
                if st.session_state.privacy_mask_names:
                    mu['User'] = mu['User'].map(lambda u: get_display_name(u))
                st.dataframe(mu, use_container_width=True, hide_index=True)

    if not media_data['attachments'].empty:
        attachment_table = media_data['attachments'].drop(columns=['Asset ID']).copy()
        if st.session_state.privacy_mask_names:
            attachment_table['User'] = attachment_table['User'].map(
                lambda user: get_display_name(user) if user != 'Unmatched' else user
            )
        st.markdown("**Attached media files**")
        st.dataframe(attachment_table, use_container_width=True, hide_index=True)
        st.caption(
            f"Attachments in the selected analysis total {media_data['attachment_size_bytes'] / (1024 * 1024):.2f} MB. "
            "Images, audio, and video can be previewed; file contents are not automatically transcribed or interpreted."
        )

        render_attached_media_previews(media_data, st.session_state.media_assets, "media_analytics")
