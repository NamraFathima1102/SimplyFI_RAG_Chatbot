"""Streamlit Glassmorphism UI for the SimplyFI – College FAQ Assistant."""

import html
from pathlib import Path

import streamlit as st

DATASET_PATH = Path(__file__).parent / "college_faq.csv"
DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
DEFAULT_SIMILARITY_THRESHOLD = 0.35

# Module-level flag avoids re-rendering the loading screen across sessions once cached.
_RESOURCES_WARMED = False

SAMPLE_QUESTIONS = [
    "What is the minimum CGPA required for campus placements?",
    "How much are the annual B.Tech tuition fees?",
    "What happens if my attendance is below 75%?",
    "Are merit scholarships offered to first-year students?",
    "What is the capital of France?",
]

WELCOME_SUGGESTIONS = [
    {
        "category": "Placements",
        "title": "Placement Eligibility",
        "question": "What is the minimum CGPA required for campus placements?",
    },
    {
        "category": "Fees & Aid",
        "title": "Annual B.Tech Tuition",
        "question": "How much are the annual B.Tech tuition fees?",
    },
    {
        "category": "Academics",
        "title": "Attendance Policy",
        "question": "What happens if my attendance is below 75%?",
    },
    {
        "category": "Scholarships",
        "title": "Merit Fee Waivers",
        "question": "Are merit scholarships offered to first-year students?",
    },
]

st.set_page_config(
    page_title="SimplyFI – College FAQ Assistant",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def load_cached_dataset(csv_path: str) -> tuple[object, dict[str, int], list[dict]]:
    """Load, clean, and prepare FAQ documents from CSV once."""
    from data_loader import load_and_clean_dataset, prepare_documents

    df, stats = load_and_clean_dataset(csv_path)
    documents = prepare_documents(df)
    return df, stats, documents


@st.cache_resource(show_spinner=False)
def load_cached_embedder(model_name: str = DEFAULT_EMBEDDING_MODEL) -> object:
    """Load the Sentence Transformer embedding model once (local cache first)."""
    import os

    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    from sentence_transformers import SentenceTransformer

    try:
        return SentenceTransformer(model_name, local_files_only=True)
    except Exception:
        return SentenceTransformer(model_name)


@st.cache_resource(show_spinner=False)
def load_cached_vector_store(
    _embedder: object,
    _documents: list[dict],
    model_name: str = DEFAULT_EMBEDDING_MODEL,
) -> object:
    """Build and cache the FAISS vector index once."""
    from vector_store import FAISSVectorStore

    store = FAISSVectorStore(model_name=model_name, embedder=_embedder)
    store.build_index(_documents)
    return store


@st.cache_resource(show_spinner=False)
def load_chatbot(csv_path: str = str(DATASET_PATH)) -> object:
    """Assemble and cache the RAG chatbot from cached dataset, embedder, and FAISS index."""
    from rag_pipeline import CollegeRAGChatbot

    df, stats, documents = load_cached_dataset(csv_path)
    embedder = load_cached_embedder(DEFAULT_EMBEDDING_MODEL)
    vector_store = load_cached_vector_store(embedder, documents, DEFAULT_EMBEDDING_MODEL)
    return CollegeRAGChatbot(
        csv_path=csv_path,
        embedding_model=DEFAULT_EMBEDDING_MODEL,
        df=df,
        cleaning_stats=stats,
        documents=documents,
        vector_store=vector_store,
    )


def inject_glass_theme_css(dark_mode: bool) -> None:
    """Inject layered glassmorphism CSS for dark navy or light frost theme."""
    if dark_mode:
        t = {
            "app_bg": (
                "radial-gradient(circle at 12% 14%, rgba(56, 189, 248, 0.18) 0%, transparent 42%), "
                "radial-gradient(circle at 86% 18%, rgba(139, 92, 246, 0.22) 0%, transparent 44%), "
                "radial-gradient(circle at 52% 92%, rgba(37, 99, 235, 0.18) 0%, transparent 48%), "
                "linear-gradient(145deg, #060916 0%, #0B132B 45%, #16133B 100%)"
            ),
            "glass_panel": "rgba(15, 23, 46, 0.58)",
            "glass_panel_strong": "rgba(17, 27, 54, 0.72)",
            "glass_sidebar": "rgba(10, 16, 36, 0.68)",
            "glass_user": "linear-gradient(135deg, rgba(37, 99, 235, 0.28) 0%, rgba(124, 58, 237, 0.22) 100%)",
            "glass_assistant": "rgba(15, 24, 48, 0.62)",
            "glass_source": "rgba(11, 18, 38, 0.66)",
            "glass_btn": "rgba(255, 255, 255, 0.05)",
            "glass_btn_hover": "rgba(59, 130, 246, 0.18)",
            "border_glass": "rgba(255, 255, 255, 0.14)",
            "border_glass_hover": "rgba(96, 165, 250, 0.55)",
            "border_user": "rgba(96, 165, 250, 0.42)",
            "text_primary": "#F8FAFC",
            "text_secondary": "#CBD5E1",
            "text_muted": "#94A3B8",
            "accent": "#60A5FA",
            "accent_solid": "#3B82F6",
            "accent_violet": "#A78BFA",
            "accent_soft": "rgba(59, 130, 246, 0.18)",
            "pill_bg": "rgba(59, 130, 246, 0.16)",
            "pill_border": "rgba(96, 165, 250, 0.35)",
            "chip_bg": "rgba(255, 255, 255, 0.08)",
            "input_bg": "rgba(14, 22, 46, 0.84)",
            "input_text": "#F8FAFC",
            "input_placeholder": "#94A3B8",
            "input_border": "rgba(148, 163, 184, 0.28)",
            "input_shadow": "0 10px 32px rgba(2, 6, 23, 0.55), 0 0 24px rgba(59, 130, 246, 0.18)",
            "input_focus_shadow": "0 12px 36px rgba(2, 6, 23, 0.65), 0 0 28px rgba(99, 102, 241, 0.40)",
            "dropdown_bg": "#0F172A",
            "success_bg": "rgba(16, 185, 129, 0.16)",
            "success_fg": "#34D399",
            "success_border": "rgba(52, 211, 153, 0.35)",
            "warn_bg": "rgba(245, 158, 11, 0.18)",
            "warn_fg": "#FBBF24",
            "warn_border": "rgba(251, 191, 36, 0.35)",
            "low_bg": "rgba(148, 163, 184, 0.16)",
            "low_fg": "#CBD5E1",
            "shadow_glass": "0 12px 38px rgba(2, 6, 23, 0.45), inset 0 1px 0 rgba(255, 255, 255, 0.08)",
            "shadow_lift": "0 16px 42px rgba(2, 6, 23, 0.55), 0 0 24px rgba(96, 165, 250, 0.16)",
            "header_icon": "#E2E8F0",
        }
    else:
        t = {
            "app_bg": (
                "radial-gradient(circle at 10% 15%, rgba(59, 130, 246, 0.18) 0%, transparent 44%), "
                "radial-gradient(circle at 88% 12%, rgba(139, 92, 246, 0.16) 0%, transparent 42%), "
                "radial-gradient(circle at 50% 90%, rgba(14, 165, 233, 0.12) 0%, transparent 48%), "
                "linear-gradient(145deg, #EEF2FF 0%, #E0E7FF 42%, #F0F9FF 76%, #F5F3FF 100%)"
            ),
            "glass_panel": "rgba(255, 255, 255, 0.68)",
            "glass_panel_strong": "rgba(255, 255, 255, 0.80)",
            "glass_sidebar": "rgba(255, 255, 255, 0.72)",
            "glass_user": "linear-gradient(135deg, rgba(219, 234, 254, 0.86) 0%, rgba(237, 233, 254, 0.82) 100%)",
            "glass_assistant": "rgba(255, 255, 255, 0.76)",
            "glass_source": "rgba(255, 255, 255, 0.84)",
            "glass_btn": "rgba(255, 255, 255, 0.74)",
            "glass_btn_hover": "rgba(239, 246, 255, 0.96)",
            "border_glass": "rgba(255, 255, 255, 0.85)",
            "border_glass_hover": "rgba(59, 130, 246, 0.55)",
            "border_user": "rgba(59, 130, 246, 0.36)",
            "text_primary": "#0F172A",
            "text_secondary": "#334155",
            "text_muted": "#475569",
            "accent": "#2563EB",
            "accent_solid": "#2563EB",
            "accent_violet": "#7C3AED",
            "accent_soft": "rgba(37, 99, 235, 0.11)",
            "pill_bg": "rgba(37, 99, 235, 0.10)",
            "pill_border": "rgba(37, 99, 235, 0.25)",
            "chip_bg": "rgba(241, 245, 249, 0.92)",
            "input_bg": "rgba(255, 255, 255, 0.94)",
            "input_text": "#0F172A",
            "input_placeholder": "#64748B",
            "input_border": "rgba(59, 130, 246, 0.30)",
            "input_shadow": "0 10px 30px rgba(30, 41, 59, 0.10), 0 0 22px rgba(59, 130, 246, 0.14)",
            "input_focus_shadow": "0 12px 34px rgba(30, 41, 59, 0.14), 0 0 26px rgba(99, 102, 241, 0.28)",
            "dropdown_bg": "#FFFFFF",
            "success_bg": "rgba(16, 185, 129, 0.13)",
            "success_fg": "#047857",
            "success_border": "rgba(5, 150, 105, 0.28)",
            "warn_bg": "rgba(245, 158, 11, 0.14)",
            "warn_fg": "#B45309",
            "warn_border": "rgba(217, 119, 6, 0.30)",
            "low_bg": "rgba(100, 116, 139, 0.12)",
            "low_fg": "#475569",
            "shadow_glass": "0 10px 32px rgba(30, 41, 59, 0.08), inset 0 1px 0 rgba(255, 255, 255, 0.90)",
            "shadow_lift": "0 14px 36px rgba(37, 99, 235, 0.14), inset 0 1px 0 rgba(255, 255, 255, 0.95)",
            "header_icon": "#1E293B",
        }

    st.markdown(
        f"""
        <style>
        :root {{
            --app-bg: {t['app_bg']};
            --glass-panel: {t['glass_panel']};
            --glass-panel-strong: {t['glass_panel_strong']};
            --glass-sidebar: {t['glass_sidebar']};
            --glass-user: {t['glass_user']};
            --glass-assistant: {t['glass_assistant']};
            --glass-source: {t['glass_source']};
            --glass-btn: {t['glass_btn']};
            --glass-btn-hover: {t['glass_btn_hover']};
            --border-glass: {t['border_glass']};
            --border-glass-hover: {t['border_glass_hover']};
            --border-user: {t['border_user']};
            --text-primary: {t['text_primary']};
            --text-secondary: {t['text_secondary']};
            --text-muted: {t['text_muted']};
            --accent: {t['accent']};
            --accent-solid: {t['accent_solid']};
            --accent-violet: {t['accent_violet']};
            --accent-soft: {t['accent_soft']};
            --pill-bg: {t['pill_bg']};
            --pill-border: {t['pill_border']};
            --chip-bg: {t['chip_bg']};
            --input-bg: {t['input_bg']};
            --input-text: {t['input_text']};
            --input-placeholder: {t['input_placeholder']};
            --input-border: {t['input_border']};
            --input-shadow: {t['input_shadow']};
            --input-focus-shadow: {t['input_focus_shadow']};
            --dropdown-bg: {t['dropdown_bg']};
            --success-bg: {t['success_bg']};
            --success-fg: {t['success_fg']};
            --success-border: {t['success_border']};
            --warn-bg: {t['warn_bg']};
            --warn-fg: {t['warn_fg']};
            --warn-border: {t['warn_border']};
            --low-bg: {t['low_bg']};
            --low-fg: {t['low_fg']};
            --shadow-glass: {t['shadow_glass']};
            --shadow-lift: {t['shadow_lift']};
            --header-icon: {t['header_icon']};
        }}

        @keyframes fadeSlideIn {{
            from {{
                opacity: 0;
                transform: translateY(8px);
            }}
            to {{
                opacity: 1;
                transform: translateY(0);
            }}
        }}

        @keyframes pulseDot {{
            0%, 100% {{
                opacity: 1;
                transform: scale(1);
                box-shadow: 0 0 0 0 currentColor;
            }}
            50% {{
                opacity: 0.78;
                transform: scale(1.12);
                box-shadow: 0 0 8px 2px currentColor;
            }}
        }}

        @keyframes shimmerLoad {{
            0% {{
                transform: translateX(-60%);
            }}
            100% {{
                transform: translateX(160%);
            }}
        }}

        /* Professional Glassmorphism Loading Screen */
        .glass-loader-card {{
            max-width: 540px;
            margin: 5rem auto 2rem auto;
            background: var(--glass-panel);
            backdrop-filter: blur(24px) saturate(175%);
            -webkit-backdrop-filter: blur(24px) saturate(175%);
            border: 1px solid var(--border-glass);
            border-radius: 24px;
            padding: 2.2rem 2rem;
            box-shadow: var(--shadow-glass);
            text-align: center;
            animation: fadeSlideIn 0.3s ease;
        }}
        .loader-title {{
            margin: 1rem 0 0.35rem 0;
            font-size: 1.28rem;
            font-weight: 700;
            color: var(--text-primary);
            letter-spacing: -0.02em;
        }}
        .loader-sub {{
            margin: 0 0 1.25rem 0;
            font-size: 0.86rem;
            color: var(--text-muted);
        }}
        .loader-bar-track {{
            width: 100%;
            height: 6px;
            border-radius: 999px;
            background: var(--chip-bg);
            overflow: hidden;
            margin-bottom: 1rem;
        }}
        .loader-bar-fill {{
            width: 45%;
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, #3B82F6 0%, #8B5CF6 100%);
            animation: shimmerLoad 1.3s infinite ease-in-out;
        }}
        .loader-steps {{
            display: flex;
            justify-content: center;
            gap: 0.5rem;
            flex-wrap: wrap;
        }}

        /* App Background & Typography */
        html, body, .stApp {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: var(--app-bg) !important;
            background-attachment: fixed !important;
            color: var(--text-primary);
            transition: background 0.35s ease, color 0.25s ease;
            overflow-x: hidden;
        }}

        [data-testid="stHeader"] {{
            background: transparent !important;
        }}
        [data-testid="stHeader"] button,
        [data-testid="stHeader"] svg {{
            color: var(--header-icon) !important;
            fill: var(--header-icon) !important;
        }}

        [data-testid="stAppViewContainer"] > .main .block-container {{
            max-width: 1000px;
            padding-top: 1.4rem;
            padding-bottom: 5.5rem;
            padding-left: 1.5rem;
            padding-right: 1.5rem;
        }}

        /* Translucent Glass Sidebar */
        [data-testid="stSidebar"] {{
            background: var(--glass-sidebar) !important;
            backdrop-filter: blur(22px) saturate(165%) !important;
            -webkit-backdrop-filter: blur(22px) saturate(165%) !important;
            border-right: 1px solid var(--border-glass) !important;
            box-shadow: 8px 0 32px rgba(2, 6, 23, 0.12);
        }}
        [data-testid="stSidebar"] > div:first-child {{
            background: transparent !important;
        }}
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] span,
        [data-testid="stSidebar"] div {{
            color: var(--text-primary);
        }}
        [data-testid="stSidebar"] .stCaption,
        [data-testid="stSidebar"] small {{
            color: var(--text-muted) !important;
        }}

        /* Sidebar KPI Card */
        [data-testid="stMetric"] {{
            background: var(--glass-panel-strong);
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
            border: 1px solid var(--border-glass);
            border-radius: 14px;
            padding: 0.8rem 0.95rem;
            box-shadow: var(--shadow-glass);
            transition: transform 0.2s ease, border-color 0.2s ease;
        }}
        [data-testid="stMetric"]:hover {{
            transform: translateY(-2px);
            border-color: var(--border-glass-hover);
        }}
        [data-testid="stMetricLabel"] p {{
            color: var(--text-muted) !important;
            font-size: 0.72rem !important;
            font-weight: 700 !important;
            text-transform: uppercase;
            letter-spacing: 0.06em;
        }}
        [data-testid="stMetricValue"] {{
            color: var(--text-primary) !important;
            font-size: 1.65rem !important;
            font-weight: 800 !important;
        }}

        /* Selectbox & Dropdown Theme Fix */
        [data-testid="stSelectbox"] [data-baseweb="select"] > div {{
            background: var(--glass-panel-strong) !important;
            border: 1px solid var(--border-glass) !important;
            border-radius: 11px !important;
            color: var(--text-primary) !important;
            backdrop-filter: blur(12px);
        }}
        [data-testid="stSelectbox"] [data-baseweb="select"] span,
        [data-testid="stSelectbox"] [data-baseweb="select"] div {{
            color: var(--text-primary) !important;
        }}
        [data-testid="stSelectbox"] svg {{
            fill: var(--text-secondary) !important;
        }}
        div[data-baseweb="popover"] ul[role="listbox"],
        div[data-baseweb="popover"] > div {{
            background-color: var(--dropdown-bg) !important;
            border: 1px solid var(--border-glass) !important;
            color: var(--text-primary) !important;
        }}
        div[data-baseweb="popover"] li[role="option"] {{
            color: var(--text-primary) !important;
        }}
        div[data-baseweb="popover"] li[role="option"]:hover {{
            background-color: var(--accent-soft) !important;
        }}

        /* Glass Buttons */
        .stButton > button {{
            background: var(--glass-btn) !important;
            backdrop-filter: blur(14px) !important;
            -webkit-backdrop-filter: blur(14px) !important;
            color: var(--text-primary) !important;
            border: 1px solid var(--border-glass) !important;
            border-radius: 12px !important;
            padding: 0.62rem 0.9rem !important;
            font-size: 0.84rem !important;
            font-weight: 500 !important;
            text-align: left !important;
            justify-content: flex-start !important;
            box-shadow: var(--shadow-glass) !important;
            transition: transform 0.2s ease, border-color 0.2s ease, background 0.2s ease, box-shadow 0.2s ease !important;
        }}
        .stButton > button p {{
            color: var(--text-primary) !important;
        }}
        .stButton > button:hover {{
            background: var(--glass-btn-hover) !important;
            border-color: var(--border-glass-hover) !important;
            box-shadow: var(--shadow-lift) !important;
            transform: translateY(-2px);
        }}
        .stButton > button:hover p {{
            color: var(--accent) !important;
        }}

        /* Branded Glass Header */
        .glass-header {{
            background: var(--glass-panel);
            backdrop-filter: blur(22px) saturate(175%);
            -webkit-backdrop-filter: blur(22px) saturate(175%);
            border: 1px solid var(--border-glass);
            border-radius: 20px;
            padding: 1.2rem 1.45rem;
            margin-bottom: 1.35rem;
            box-shadow: var(--shadow-glass);
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
            flex-wrap: wrap;
            animation: fadeSlideIn 0.4s ease;
        }}
        .brand-left {{
            display: flex;
            align-items: center;
            gap: 0.95rem;
        }}
        .brand-logo {{
            width: 48px;
            height: 48px;
            border-radius: 14px;
            background: linear-gradient(135deg, #3B82F6 0%, #6366F1 55%, #8B5CF6 100%);
            color: #FFFFFF;
            display: flex;
            align-items: center;
            justify-content: center;
            font-weight: 800;
            font-size: 1.08rem;
            letter-spacing: -0.02em;
            box-shadow: 0 8px 22px rgba(79, 70, 229, 0.42), inset 0 1px 1px rgba(255, 255, 255, 0.35);
            flex-shrink: 0;
        }}
        .brand-title {{
            margin: 0;
            font-size: 1.34rem;
            font-weight: 700;
            color: var(--text-primary);
            letter-spacing: -0.02em;
            line-height: 1.2;
        }}
        .brand-subtitle {{
            margin: 0.25rem 0 0 0;
            font-size: 0.84rem;
            color: var(--text-muted);
            line-height: 1.4;
        }}
        .brand-subtitle code {{
            background: var(--chip-bg);
            color: var(--accent);
            padding: 0.1rem 0.4rem;
            border-radius: 6px;
            font-size: 0.78rem;
        }}
        .header-badges {{
            display: flex;
            align-items: center;
            gap: 0.5rem;
            flex-wrap: wrap;
        }}
        .glass-pill {{
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            padding: 0.32rem 0.72rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 600;
            background: var(--pill-bg);
            color: var(--accent);
            border: 1px solid var(--pill-border);
            backdrop-filter: blur(10px);
        }}
        .glass-pill-neutral {{
            background: var(--chip-bg);
            color: var(--text-secondary);
            border: 1px solid var(--border-glass);
        }}
        .glass-pill-live {{
            background: var(--success-bg);
            color: var(--success-fg);
            border: 1px solid var(--success-border);
        }}
        .glass-pill-warn {{
            background: var(--warn-bg);
            color: var(--warn-fg);
            border: 1px solid var(--warn-border);
        }}
        .live-dot {{
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background-color: currentColor;
            display: inline-block;
            animation: pulseDot 2.2s infinite ease-in-out;
        }}

        /* Sidebar Branding & Status Cards */
        .sidebar-brand {{
            display: flex;
            align-items: center;
            gap: 0.65rem;
            padding-bottom: 0.85rem;
            margin-bottom: 0.85rem;
            border-bottom: 1px solid var(--border-glass);
        }}
        .sidebar-label {{
            font-size: 0.71rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: var(--text-muted) !important;
            margin: 1rem 0 0.45rem 0;
        }}
        .glass-status-card {{
            background: var(--glass-panel-strong);
            backdrop-filter: blur(14px);
            border: 1px solid var(--border-glass);
            border-radius: 14px;
            padding: 0.75rem 0.9rem;
            margin: 0.55rem 0;
            box-shadow: var(--shadow-glass);
        }}
        .status-row {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.5rem;
            font-size: 0.81rem;
            font-weight: 500;
            color: var(--text-secondary);
        }}
        .status-pill {{
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.18rem 0.55rem;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 600;
        }}

        /* Welcome Hero Glass Section */
        .welcome-glass {{
            background: var(--glass-panel);
            backdrop-filter: blur(22px) saturate(175%);
            -webkit-backdrop-filter: blur(22px) saturate(175%);
            border: 1px solid var(--border-glass);
            border-radius: 22px;
            padding: 2.1rem 1.8rem 1.65rem 1.8rem;
            margin: 0.4rem 0 1.3rem 0;
            box-shadow: var(--shadow-glass);
            text-align: center;
            animation: fadeSlideIn 0.45s ease;
        }}
        .welcome-kicker {{
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            padding: 0.28rem 0.8rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 600;
            background: var(--pill-bg);
            border: 1px solid var(--pill-border);
            color: var(--accent);
            margin-bottom: 0.85rem;
        }}
        .welcome-title {{
            margin: 0;
            font-size: 1.55rem;
            font-weight: 700;
            color: var(--text-primary);
            letter-spacing: -0.025em;
            line-height: 1.25;
        }}
        .welcome-sub {{
            margin: 0.6rem auto 0 auto;
            max-width: 620px;
            font-size: 0.91rem;
            color: var(--text-muted);
            line-height: 1.55;
        }}
        .suggest-meta {{
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: var(--accent);
            margin: 0.2rem 0 0.3rem 0.15rem;
        }}

        /* Distinct Frosted Chat Bubbles */
        [data-testid="stChatMessage"] {{
            background: var(--glass-assistant) !important;
            backdrop-filter: blur(18px) saturate(165%) !important;
            -webkit-backdrop-filter: blur(18px) saturate(165%) !important;
            border: 1px solid var(--border-glass) !important;
            border-radius: 18px !important;
            padding: 1.05rem 1.2rem !important;
            margin-bottom: 0.95rem !important;
            box-shadow: var(--shadow-glass) !important;
            animation: fadeSlideIn 0.3s ease;
            transition: border-color 0.2s ease, transform 0.2s ease;
        }}
        [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {{
            background: var(--glass-user) !important;
            border-color: var(--border-user) !important;
        }}
        [data-testid="stChatMessage"] p,
        [data-testid="stChatMessage"] li {{
            color: var(--text-primary) !important;
            font-size: 0.94rem;
            line-height: 1.6;
        }}
        .msg-tag {{
            font-size: 0.71rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: var(--text-muted);
            margin-bottom: 0.35rem;
        }}
        .msg-tag-user {{
            color: var(--accent);
        }}

        /* Expandable Retrieved Sources */
        [data-testid="stExpander"] {{
            background: var(--glass-panel-strong) !important;
            backdrop-filter: blur(14px) !important;
            border: 1px solid var(--border-glass) !important;
            border-radius: 14px !important;
            margin-top: 0.85rem !important;
            overflow: hidden;
        }}
        [data-testid="stExpander"] summary p {{
            font-size: 0.83rem !important;
            font-weight: 600 !important;
            color: var(--text-secondary) !important;
        }}
        [data-testid="stExpander"] summary svg {{
            fill: var(--text-secondary) !important;
        }}

        /* Retrieved Source Glass Card */
        .source-glass-card {{
            background: var(--glass-source);
            backdrop-filter: blur(14px);
            border: 1px solid var(--border-glass);
            border-left: 3px solid var(--accent-solid);
            border-radius: 13px;
            padding: 0.95rem 1.05rem;
            margin-bottom: 0.75rem;
            box-shadow: var(--shadow-glass);
            transition: transform 0.2s ease, border-color 0.2s ease;
        }}
        .source-glass-card:hover {{
            transform: translateY(-2px);
            border-color: var(--border-glass-hover);
        }}
        .source-glass-card:last-child {{
            margin-bottom: 0;
        }}
        .source-top {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.5rem;
            flex-wrap: wrap;
            margin-bottom: 0.55rem;
        }}
        .source-badges {{
            display: flex;
            align-items: center;
            gap: 0.4rem;
            flex-wrap: wrap;
        }}
        .source-rank {{
            font-size: 0.76rem;
            font-weight: 700;
            color: var(--accent);
        }}
        .source-chip {{
            font-size: 0.71rem;
            font-weight: 600;
            padding: 0.16rem 0.55rem;
            border-radius: 999px;
            background: var(--chip-bg);
            border: 1px solid var(--border-glass);
            color: var(--text-secondary);
        }}
        .sim-badge {{
            font-size: 0.73rem;
            font-weight: 700;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            font-variant-numeric: tabular-nums;
        }}
        .sim-high {{
            background: var(--success-bg);
            color: var(--success-fg);
            border: 1px solid var(--success-border);
        }}
        .sim-mid {{
            background: var(--pill-bg);
            color: var(--accent);
            border: 1px solid var(--pill-border);
        }}
        .sim-low {{
            background: var(--low-bg);
            color: var(--low-fg);
            border: 1px solid var(--border-glass);
        }}
        .sim-track {{
            width: 100%;
            height: 4px;
            background: var(--chip-bg);
            border-radius: 999px;
            overflow: hidden;
            margin-bottom: 0.65rem;
        }}
        .sim-fill {{
            height: 100%;
            background: linear-gradient(90deg, #3B82F6 0%, #8B5CF6 100%);
            border-radius: 999px;
        }}
        .source-q {{
            font-size: 0.87rem;
            font-weight: 600;
            color: var(--text-primary);
            margin-bottom: 0.28rem;
        }}
        .source-a {{
            font-size: 0.84rem;
            color: var(--text-secondary);
            line-height: 1.5;
            margin-bottom: 0.4rem;
        }}
        .source-office {{
            font-size: 0.74rem;
            color: var(--text-muted);
        }}

        /* =========================================================
           CHAT INPUT – Explicit High-Contrast Glass Floating Bar
           Overrides Streamlit 1.68 inner secondaryBg wrapper (Ne)
           ========================================================= */
        [data-testid="stBottom"],
        [data-testid="stBottom"] > div,
        [data-testid="stBottomBlockContainer"] {{
            background: transparent !important;
            background-color: transparent !important;
        }}

        [data-testid="stChatInput"] {{
            background: transparent !important;
            background-color: transparent !important;
            border: none !important;
            box-shadow: none !important;
        }}

        /* Inner BaseWeb/Emotion box that caused dark-on-dark in Light Mode */
        [data-testid="stChatInput"] > div {{
            background: var(--input-bg) !important;
            background-color: var(--input-bg) !important;
            backdrop-filter: blur(22px) saturate(180%) !important;
            -webkit-backdrop-filter: blur(22px) saturate(180%) !important;
            border: 1.5px solid var(--input-border) !important;
            border-radius: 18px !important;
            box-shadow: var(--input-shadow) !important;
            padding: 0.55rem 0.75rem !important;
            transition: border-color 0.22s ease, box-shadow 0.22s ease, background 0.25s ease !important;
        }}

        [data-testid="stChatInput"] > div:hover {{
            border-color: var(--border-glass-hover) !important;
        }}

        [data-testid="stChatInput"] > div:focus-within {{
            border-color: var(--accent) !important;
            box-shadow: var(--input-focus-shadow) !important;
        }}

        [data-testid="stChatInput"] [data-baseweb="textarea"],
        [data-testid="stChatInput"] [data-baseweb="base-input"] {{
            background: transparent !important;
            background-color: transparent !important;
        }}

        textarea[data-testid="stChatInputTextArea"] {{
            background: transparent !important;
            background-color: transparent !important;
            color: var(--input-text) !important;
            -webkit-text-fill-color: var(--input-text) !important;
            caret-color: var(--accent-solid) !important;
            font-size: 0.94rem !important;
            line-height: 1.5 !important;
        }}

        textarea[data-testid="stChatInputTextArea"]::placeholder {{
            color: var(--input-placeholder) !important;
            -webkit-text-fill-color: var(--input-placeholder) !important;
            opacity: 1 !important;
        }}

        button[data-testid="stChatInputSubmitButton"] {{
            background: linear-gradient(135deg, #3B82F6 0%, #7C3AED 100%) !important;
            color: #FFFFFF !important;
            border: none !important;
            border-radius: 12px !important;
            width: 38px !important;
            height: 38px !important;
            display: inline-flex !important;
            align-items: center !important;
            justify-content: center !important;
            opacity: 1 !important;
            box-shadow: 0 4px 14px rgba(99, 102, 241, 0.38) !important;
            transition: transform 0.16s ease, box-shadow 0.16s ease, opacity 0.16s ease !important;
        }}
        button[data-testid="stChatInputSubmitButton"]:disabled {{
            opacity: 0.45 !important;
            box-shadow: none !important;
        }}
        button[data-testid="stChatInputSubmitButton"]:not(:disabled):hover {{
            transform: translateY(-1px) scale(1.03);
            box-shadow: 0 6px 20px rgba(99, 102, 241, 0.55) !important;
        }}
        button[data-testid="stChatInputSubmitButton"] svg {{
            fill: #FFFFFF !important;
            color: #FFFFFF !important;
        }}

        /* Responsive Layout */
        @media (max-width: 768px) {{
            [data-testid="stAppViewContainer"] > .main .block-container {{
                padding-left: 0.85rem;
                padding-right: 0.85rem;
                padding-top: 1rem;
                padding-bottom: 5rem;
            }}
            .glass-header {{
                padding: 1rem 1.05rem;
                border-radius: 16px;
            }}
            .brand-title {{
                font-size: 1.12rem;
            }}
            .welcome-glass {{
                padding: 1.4rem 1.05rem 1.15rem 1.05rem;
                border-radius: 16px;
            }}
            .welcome-title {{
                font-size: 1.25rem;
            }}
            [data-testid="stChatMessage"] {{
                padding: 0.85rem 0.9rem !important;
                border-radius: 14px !important;
            }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header(indexed_count: int, groq_model: str, api_ready: bool) -> None:
    """Render the frosted glass header with SimplyFI branding and live status."""
    api_pill = (
        "<span class='glass-pill glass-pill-live'><span class='live-dot'></span>Groq API Live</span>"
        if api_ready
        else "<span class='glass-pill glass-pill-warn'><span class='live-dot'></span>API Key Missing</span>"
    )
    st.markdown(
        f"""
        <div class="glass-header">
            <div class="brand-left">
                <div class="brand-logo">SF</div>
                <div>
                    <h1 class="brand-title">SimplyFI – College FAQ Assistant</h1>
                    <p class="brand-subtitle">
                        Futuristic RAG Knowledge Assistant grounded in sample dataset <code>college_faq.csv</code>
                    </p>
                </div>
            </div>
            <div class="header-badges">
                {api_pill}
                <span class="glass-pill">{indexed_count} FAQs Indexed</span>
                <span class="glass-pill glass-pill-neutral">{html.escape(groq_model)}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_retrieved_sources(records: list[dict]) -> None:
    """Render retrieved FAQ records inside frosted glass cards with similarity badges."""
    if not records:
        st.info("No matching records were retrieved from the dataset.")
        return

    cards_html = []
    for record in records:
        score = float(record["similarity_score"])
        score_pct = max(0.0, min(100.0, score * 100.0))

        if score >= 0.70:
            badge_cls = "sim-high"
            tier_label = "High Match"
        elif score >= 0.45:
            badge_cls = "sim-mid"
            tier_label = "Relevant"
        else:
            badge_cls = "sim-low"
            tier_label = "Low Match"

        faq_id = html.escape(str(record["faq_id"]))
        category = html.escape(str(record["category"]))
        office = html.escape(str(record["contact_office"]))
        question = html.escape(str(record["question"]))
        answer = html.escape(str(record["answer"]))

        cards_html.append(
            f"""
            <div class="source-glass-card">
                <div class="source-top">
                    <div class="source-badges">
                        <span class="source-rank">Rank #{int(record['rank'])}</span>
                        <span class="source-chip">{faq_id}</span>
                        <span class="source-chip">{category}</span>
                    </div>
                    <span class="sim-badge {badge_cls}">{tier_label} · {score:.4f}</span>
                </div>
                <div class="sim-track">
                    <div class="sim-fill" style="width: {score_pct:.1f}%;"></div>
                </div>
                <div class="source-q">{question}</div>
                <div class="source-a">{answer}</div>
                <div class="source-office">Contact Office: {office}</div>
            </div>
            """
        )

    st.markdown("".join(cards_html), unsafe_allow_html=True)


def _queue_prompt(question: str) -> None:
    """Store a clicked sample or suggested question for immediate execution."""
    st.session_state.pending_prompt = question


def _clear_chat() -> None:
    """Clear stored chat history and any queued prompt."""
    st.session_state.messages = []
    st.session_state.pop("pending_prompt", None)


def render_welcome_screen() -> None:
    """Render the glass welcome hero and suggested question cards."""
    st.markdown(
        """
        <div class="welcome-glass">
            <span class="welcome-kicker">FAISS Semantic Search · Top-3 Context Grounding</span>
            <h2 class="welcome-title">Welcome to SimplyFI College FAQ Assistant</h2>
            <p class="welcome-sub">
                Ask about admissions, B.Tech tuition fees, campus placements, attendance rules, hostels, or library hours.
                Responses are strictly grounded in retrieved dataset records with similarity transparency.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2, gap="medium")
    columns = [col1, col2]

    for idx, item in enumerate(WELCOME_SUGGESTIONS):
        with columns[idx % 2]:
            st.markdown(
                f"<div class='suggest-meta'>{html.escape(item['category'])} · {html.escape(item['title'])}</div>",
                unsafe_allow_html=True,
            )
            st.button(
                item["question"],
                key=f"welcome_q_{idx}",
                use_container_width=True,
                on_click=_queue_prompt,
                args=(item["question"],),
            )


def render_loading_screen(placeholder: st.delta_generator.DeltaGenerator, stage: str) -> None:
    """Render a frosted glass loading screen while initial resources warm up."""
    placeholder.markdown(
        f"""
        <div class="glass-loader-card">
            <div class="brand-logo" style="margin:0 auto;width:54px;height:54px;font-size:1.18rem;">SF</div>
            <h2 class="loader-title">Initializing SimplyFI AI Assistant</h2>
            <p class="loader-sub">{html.escape(stage)}</p>
            <div class="loader-bar-track">
                <div class="loader-bar-fill"></div>
            </div>
            <div class="loader-steps">
                <span class="glass-pill">FAQ Dataset</span>
                <span class="glass-pill">Sentence Transformers</span>
                <span class="glass-pill">FAISS Vector Index</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    """Run the SimplyFI Glassmorphism Streamlit application."""
    global _RESOURCES_WARMED

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "dark_mode" not in st.session_state:
        st.session_state.dark_mode = True

    inject_glass_theme_css(st.session_state.dark_mode)

    loader_placeholder = st.empty()
    if not _RESOURCES_WARMED:
        render_loading_screen(
            loader_placeholder,
            "Loading college FAQ dataset, embedding model, and FAISS index (cached after first start)...",
        )

    try:
        chatbot = load_chatbot(str(DATASET_PATH))
        _RESOURCES_WARMED = True
    except Exception as exc:
        loader_placeholder.empty()
        st.error(f"Failed to initialize the RAG pipeline: {exc}")
        st.stop()

    loader_placeholder.empty()

    api_ready = chatbot.is_api_key_configured()
    stats = chatbot.cleaning_stats

    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <div class="brand-logo" style="width:36px;height:36px;font-size:0.86rem;border-radius:10px;">SF</div>
                <div>
                    <div style="font-weight:700;font-size:0.96rem;line-height:1.2;">SimplyFI Control</div>
                    <div style="font-size:0.74rem;color:var(--text-muted);">Glass RAG Workspace</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.toggle("Dark Glass Theme", key="dark_mode")

        st.markdown("<div class='sidebar-label'>System Status</div>", unsafe_allow_html=True)
        st.metric("Indexed FAQ Records", stats["clean_rows"])
        st.caption(
            f"Sample CSV: {stats['raw_rows']} raw · "
            f"{stats['dropped_missing']} missing · "
            f"{stats['dropped_duplicates']} duplicates removed"
        )

        groq_badge = (
            "<span class='status-pill glass-pill-live'><span class='live-dot'></span>Connected</span>"
            if api_ready
            else "<span class='status-pill glass-pill-warn'><span class='live-dot'></span>Key Missing</span>"
        )
        st.markdown(
            f"""
            <div class="glass-status-card">
                <div class="status-row">
                    <span>FAISS Vector Index</span>
                    <span class="status-pill glass-pill-live"><span class='live-dot'></span>Ready</span>
                </div>
                <div class="status-row" style="margin-top:0.5rem;">
                    <span>Groq API Status</span>
                    {groq_badge}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if not api_ready:
            st.warning(
                "GROQ_API_KEY is not configured. Add `GROQ_API_KEY=your_key` to `.env` and restart."
            )

        st.markdown("<div class='sidebar-label'>Model &amp; Retrieval</div>", unsafe_allow_html=True)
        model_options = ["openai/gpt-oss-20b", "openai/gpt-oss-120b", "qwen/qwen3.8-27b"]
        default_idx = (
            model_options.index(chatbot.groq_model)
            if chatbot.groq_model in model_options
            else 0
        )
        selected_model = st.selectbox(
            "Groq Model",
            options=model_options,
            index=default_idx,
        )
        similarity_threshold = st.slider(
            "Similarity Threshold",
            min_value=0.10,
            max_value=0.75,
            value=float(DEFAULT_SIMILARITY_THRESHOLD),
            step=0.05,
            help="Queries below this cosine similarity score return the exact out-of-dataset fallback.",
        )

        st.markdown("<div class='sidebar-label'>Sample Questions</div>", unsafe_allow_html=True)
        for idx, sample_q in enumerate(SAMPLE_QUESTIONS):
            st.button(
                sample_q,
                key=f"sample_{idx}",
                use_container_width=True,
                on_click=_queue_prompt,
                args=(sample_q,),
            )

        st.divider()
        st.button(
            "Clear Chat History",
            icon=":material/delete_sweep:",
            use_container_width=True,
            on_click=_clear_chat,
        )

    render_header(stats["clean_rows"], selected_model, api_ready)

    user_input = st.chat_input(
        "Ask about placements, admissions, fees, hostels, or campus facilities..."
    )
    queued_prompt = st.session_state.pop("pending_prompt", None)
    prompt = queued_prompt or user_input

    if not st.session_state.messages and not prompt:
        render_welcome_screen()

    for msg in st.session_state.messages:
        is_user = msg["role"] == "user"
        avatar = ":material/person:" if is_user else ":material/smart_toy:"
        with st.chat_message(msg["role"], avatar=avatar):
            role_label = "You" if is_user else "SimplyFI Assistant"
            role_cls = "msg-tag msg-tag-user" if is_user else "msg-tag"
            st.markdown(f"<div class='{role_cls}'>{role_label}</div>", unsafe_allow_html=True)
            st.markdown(msg["content"])
            if not is_user and "retrieved_records" in msg:
                top_score = msg.get("top_score", 0.0)
                with st.expander(
                    f"Retrieved Source Records (Top 3) · Top Similarity: {top_score:.4f}",
                    expanded=False,
                ):
                    render_retrieved_sources(msg["retrieved_records"])

    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user", avatar=":material/person:"):
            st.markdown("<div class='msg-tag msg-tag-user'>You</div>", unsafe_allow_html=True)
            st.markdown(prompt)

        with st.chat_message("assistant", avatar=":material/smart_toy:"):
            st.markdown("<div class='msg-tag'>SimplyFI Assistant</div>", unsafe_allow_html=True)
            with st.spinner("Searching FAISS index and generating grounded response..."):
                try:
                    result = chatbot.answer_question(
                        prompt,
                        similarity_threshold=similarity_threshold,
                        groq_model=selected_model,
                    )
                    response_text = result["answer"]
                    retrieved_records = result["retrieved_records"]
                    top_score = result["top_score"]

                    st.markdown(response_text)
                    with st.expander(
                        f"Retrieved Source Records (Top 3) · Top Similarity: {top_score:.4f}",
                        expanded=True,
                    ):
                        render_retrieved_sources(retrieved_records)

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": response_text,
                            "retrieved_records": retrieved_records,
                            "top_score": top_score,
                        }
                    )
                except ValueError as err:
                    st.error(str(err))
                except Exception as err:
                    st.error(f"Error querying Groq API: {err}")


if __name__ == "__main__":
    main()
