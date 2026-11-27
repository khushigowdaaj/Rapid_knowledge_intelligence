import os
import tempfile
import pandas as pd
import plotly.express as px
import requests
import streamlit as st
from pyvis.network import Network
API_URL = "https://rapid-knowledge-intelligence-1.onrender.com"
TOPIC_PALETTE = ["#5269D8", "#0D9488", "#D97706", "#7C3AED"]

st.set_page_config(
    page_title="Rapid Knowledge Intelligence",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =============================================================================
# AUDITED STREAMLIT DESIGN SYSTEM (WCAG 2.1 AA CONTRAST, ZERO CONFLICTS)
# Palette:
#   Warm Ivory:      #F7F6F2
#   Midnight Navy:   #17243A
#   Indigo Blue:     #5269D8
#   Soft Periwinkle: #A7B8E8
#   Sage:            #DDE9E1
#   Sand:            #E9E3D9
#   White:           #FFFFFF
#   Main text:       #17243A
#   Secondary text:  #667085
# =============================================================================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

    /* 1. Base Canvas & Typography */
    html, body, .stApp, [data-testid="stAppViewContainer"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
        background-color: #F7F6F2 !important;
        color: #17243A !important;
        font-size: 15.5px !important;
    }

    [data-testid="stHeader"] {
        background-color: #F7F6F2 !important;
        border-bottom: 1px solid #E9E3D9 !important;
    }

    .block-container {
        padding-top: 1.75rem !important;
        padding-bottom: 3rem !important;
        max-width: 1260px !important;
    }

    h1 {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
        font-size: 30px !important;
        font-weight: 800 !important;
        color: #17243A !important;
        letter-spacing: -0.025em !important;
    }
    h2, h3 {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
        font-size: 22px !important;
        font-weight: 700 !important;
        color: #17243A !important;
        letter-spacing: -0.02em !important;
    }
    h4 {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
        font-size: 18px !important;
        font-weight: 700 !important;
        color: #17243A !important;
    }

    [data-testid="stAppViewContainer"] p,
    [data-testid="stAppViewContainer"] li,
    [data-testid="stAppViewContainer"] label {
        color: #17243A !important;
        font-size: 15px !important;
        line-height: 1.55 !important;
    }

    [data-testid="stAppViewContainer"] .stCaption,
    [data-testid="stAppViewContainer"] small {
        color: #667085 !important;
        font-size: 13.5px !important;
    }

    /* 2. Midnight Navy Sidebar (#17243A) */
    section[data-testid="stSidebar"] {
        background-color: #17243A !important;
        border-right: 1px solid #243656 !important;
    }
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] h4,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] label {
        color: #FFFFFF !important;
    }
    section[data-testid="stSidebar"] small,
    section[data-testid="stSidebar"] .stCaption {
        color: #A7B8E8 !important;
        font-size: 13px !important;
    }

    /* Sidebar Buttons (High-Contrast White on Navy, Active Indigo #5269D8) */
    section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"],
    section[data-testid="stSidebar"] button[kind="secondary"] {
        background-color: #21324F !important;
        border: 1px solid #334B75 !important;
        border-radius: 9px !important;
        padding: 0.55rem 0.9rem !important;
        justify-content: flex-start !important;
        text-align: left !important;
        margin-bottom: 0.2rem !important;
    }
    section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"] p,
    section[data-testid="stSidebar"] button[kind="secondary"] p,
    section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"] span {
        color: #FFFFFF !important;
        font-size: 14.5px !important;
        font-weight: 500 !important;
    }
    section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"]:hover,
    section[data-testid="stSidebar"] button[kind="secondary"]:hover {
        background-color: #2C4369 !important;
        border-color: #A7B8E8 !important;
    }

    section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"],
    section[data-testid="stSidebar"] button[kind="primary"] {
        background-color: #5269D8 !important;
        border: 1px solid #A7B8E8 !important;
        border-radius: 9px !important;
        padding: 0.55rem 0.9rem !important;
        justify-content: flex-start !important;
        text-align: left !important;
        margin-bottom: 0.2rem !important;
    }
    section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] p,
    section[data-testid="stSidebar"] button[kind="primary"] p,
    section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] span {
        color: #FFFFFF !important;
        font-size: 14.5px !important;
        font-weight: 700 !important;
    }

    /* 3. Main Area Primary Buttons (#5269D8 Background, #FFFFFF Text) */
    [data-testid="stAppViewContainer"] button[data-testid="stBaseButton-primary"],
    [data-testid="stAppViewContainer"] button[kind="primary"],
    [data-testid="stAppViewContainer"] div[data-testid="stFormSubmitButton"] button {
        background-color: #5269D8 !important;
        border: 1.5px solid #5269D8 !important;
        border-radius: 9px !important;
        padding: 0.5rem 1.15rem !important;
        box-shadow: 0 2px 5px rgba(23, 36, 58, 0.14) !important;
    }
    [data-testid="stAppViewContainer"] button[data-testid="stBaseButton-primary"] p,
    [data-testid="stAppViewContainer"] button[kind="primary"] p,
    [data-testid="stAppViewContainer"] button[data-testid="stBaseButton-primary"] span,
    [data-testid="stAppViewContainer"] div[data-testid="stFormSubmitButton"] button p {
        color: #FFFFFF !important;
        font-size: 14.5px !important;
        font-weight: 600 !important;
    }
    [data-testid="stAppViewContainer"] button[data-testid="stBaseButton-primary"]:hover,
    [data-testid="stAppViewContainer"] div[data-testid="stFormSubmitButton"] button:hover {
        background-color: #3E53BD !important;
        border-color: #3E53BD !important;
    }
    [data-testid="stAppViewContainer"] button:disabled {
        background-color: #E9E3D9 !important;
        border-color: #D2CBBF !important;
    }
    [data-testid="stAppViewContainer"] button:disabled p {
        color: #667085 !important;
    }

    /* 4. Main Area Secondary & Popover Buttons (#FFFFFF Background, #17243A Text, Visible Border) */
    [data-testid="stAppViewContainer"] button[data-testid="stBaseButton-secondary"],
    [data-testid="stAppViewContainer"] button[kind="secondary"],
    [data-testid="stAppViewContainer"] div[data-testid="stPopover"] > button {
        background-color: #FFFFFF !important;
        border: 1.5px solid #C8C3B8 !important;
        border-radius: 9px !important;
        padding: 0.48rem 1rem !important;
    }
    [data-testid="stAppViewContainer"] button[data-testid="stBaseButton-secondary"] p,
    [data-testid="stAppViewContainer"] button[kind="secondary"] p,
    [data-testid="stAppViewContainer"] button[data-testid="stBaseButton-secondary"] span,
    [data-testid="stAppViewContainer"] div[data-testid="stPopover"] > button p {
        color: #17243A !important;
        font-size: 14.5px !important;
        font-weight: 600 !important;
    }
    [data-testid="stAppViewContainer"] button[data-testid="stBaseButton-secondary"]:hover,
    [data-testid="stAppViewContainer"] div[data-testid="stPopover"] > button:hover {
        background-color: #EEF1FC !important;
        border-color: #5269D8 !important;
    }
    [data-testid="stAppViewContainer"] button[data-testid="stBaseButton-secondary"]:hover p,
    [data-testid="stAppViewContainer"] div[data-testid="stPopover"] > button:hover p {
        color: #17243A !important;
    }

    /* 5. Inputs, Textareas, Selectboxes & Dropdown Menus */
    input, textarea,
    [data-baseweb="input"] > div,
    [data-baseweb="textarea"] > div,
    [data-baseweb="select"] > div {
        background-color: #FFFFFF !important;
        color: #17243A !important;
        border: 1.5px solid #C8C3B8 !important;
        border-radius: 9px !important;
        font-size: 15px !important;
    }
    input::placeholder, textarea::placeholder {
        color: #667085 !important;
        opacity: 1 !important;
    }
    [data-baseweb="select"] span,
    [data-baseweb="select"] div {
        color: #17243A !important;
    }
    input:focus, textarea:focus, [data-baseweb="select"] > div:focus-within {
        border-color: #5269D8 !important;
        box-shadow: 0 0 0 3px rgba(82, 105, 216, 0.18) !important;
    }

    /* Dropdown Popover Options & Dialogs */
    div[data-baseweb="popover"],
    div[data-baseweb="popover"] ul,
    div[data-baseweb="popover"] li,
    div[role="listbox"],
    div[role="option"],
    div[data-testid="stPopoverBody"] {
        background-color: #FFFFFF !important;
        color: #17243A !important;
    }
    div[role="option"]:hover,
    div[role="option"][aria-selected="true"] {
        background-color: #EEF1FC !important;
        color: #17243A !important;
    }

    /* 6. Radio Buttons (Including Quiz Answer Options) & Checkboxes */
    div[role="radiogroup"] label {
        background-color: #FFFFFF !important;
        border: 1.5px solid #D6D1C7 !important;
        border-radius: 10px !important;
        padding: 0.65rem 0.95rem !important;
        margin-bottom: 0.45rem !important;
        cursor: pointer !important;
        transition: all 0.15s ease;
    }
    div[role="radiogroup"] label:hover {
        border-color: #5269D8 !important;
        background-color: #F4F6FF !important;
    }
    div[role="radiogroup"] label[data-checked="true"],
    div[role="radiogroup"] label:has(input:checked) {
        background-color: #EEF1FC !important;
        border: 2px solid #5269D8 !important;
    }
    div[role="radiogroup"] label p,
    div[role="radiogroup"] label span,
    div[data-testid="stCheckbox"] label p,
    div[data-testid="stCheckbox"] label span {
        color: #17243A !important;
        font-size: 15px !important;
        font-weight: 500 !important;
    }

    /* 7. Tabs */
    button[data-baseweb="tab"] {
        background-color: transparent !important;
        color: #667085 !important;
        font-size: 15px !important;
        font-weight: 600 !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: #17243A !important;
        border-bottom-color: #5269D8 !important;
    }

    /* 8. Cards, Metrics, Status Badges & Alerts */
    .rki-card {
        background-color: #FFFFFF;
        border: 1.5px solid #E4E0D8;
        border-radius: 14px;
        padding: 1.35rem 1.5rem;
        margin-bottom: 0.95rem;
        box-shadow: 0 2px 8px rgba(23, 36, 58, 0.04);
    }
    .rki-card:hover {
        border-color: #A7B8E8;
    }

    .rki-metric {
        background-color: #FFFFFF;
        border: 1.5px solid #E4E0D8;
        border-radius: 12px;
        padding: 1rem 1.25rem;
        margin-bottom: 0.85rem;
    }
    .rki-metric-lbl {
        font-size: 13px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #667085;
        margin-bottom: 0.25rem;
    }
    .rki-metric-val {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 28px;
        font-weight: 800;
        color: #17243A;
        line-height: 1.15;
    }
    .rki-metric-sub {
        font-size: 13px;
        color: #667085;
        margin-top: 0.25rem;
    }

    .badge-sage {
        background-color: #DDE9E1;
        color: #17243A !important;
        border: 1px solid #B7D1C0;
        padding: 4px 11px;
        border-radius: 999px;
        font-size: 13px;
        font-weight: 600;
        display: inline-block;
    }
    .badge-indigo {
        background-color: #EEF1FC;
        color: #17243A !important;
        border: 1px solid #A7B8E8;
        padding: 4px 11px;
        border-radius: 999px;
        font-size: 13px;
        font-weight: 600;
        display: inline-block;
    }
    .badge-sand {
        background-color: #E9E3D9;
        color: #17243A !important;
        border: 1px solid #D3C9B8;
        padding: 4px 11px;
        border-radius: 999px;
        font-size: 13px;
        font-weight: 600;
        display: inline-block;
    }
    .cite-pill {
        background-color: #5269D8;
        color: #FFFFFF !important;
        padding: 4px 11px;
        border-radius: 999px;
        font-size: 13px;
        font-weight: 600;
        display: inline-block;
    }

    /* Expanders & File Uploader */
    div[data-testid="stExpander"] {
        background-color: #FFFFFF !important;
        border: 1.5px solid #E4E0D8 !important;
        border-radius: 12px !important;
    }
    div[data-testid="stExpander"] summary p {
        color: #17243A !important;
        font-weight: 600 !important;
        font-size: 15px !important;
    }
    section[data-testid="stFileUploaderDropzone"] {
        background-color: #FFFFFF !important;
        border: 2px dashed #5269D8 !important;
        border-radius: 12px !important;
    }
    section[data-testid="stFileUploaderDropzone"] span,
    section[data-testid="stFileUploaderDropzone"] small {
        color: #17243A !important;
    }

    /* Alerts */
    div[data-testid="stAlert"] p {
        color: #17243A !important;
        font-size: 15px !important;
    }
</style>
""", unsafe_allow_html=True)


def api_get(path):
    try:
        r = requests.get(f"{API_URL}{path}", timeout=15)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        st.error(f"Backend service unavailable at `{API_URL}`. Start Terminal 1 with `py -m uvicorn backend:app --reload`. ({e})")
        st.stop()


def render_guide(what: str, why: str, next_step: str, result: str):
    with st.expander("Guide: How this section works", expanded=False):
        c1, c2 = st.columns(2)
        c1.markdown(f"**What this is:** {what}")
        c1.markdown(f"**Why it helps:** {why}")
        c2.markdown(f"**What to do next:** {next_step}")
        c2.markdown(f"**What you get:** {result}")


def render_upload_widget(research_id: str, batch_tag: str, key_prefix: str):
    uploaded = st.file_uploader(
        "Drop PDF research papers here (supports batch uploads of 50+ papers)",
        type=["pdf"],
        accept_multiple_files=True,
        key=f"{key_prefix}_files",
    )
    if uploaded:
        st.caption(f"{len(uploaded)} PDF file(s) queued — processing 8 papers concurrently.")
        if st.button("Start Analysing Papers", type="primary", key=f"{key_prefix}_run"):
            bar = st.progress(0.0, text="Starting parallel extraction...")
            log_box = st.container()
            analysed, duplicates, failed = [], [], []
            chunk_size = 12
            total = len(uploaded)

            for start_i in range(0, total, chunk_size):
                chunk = uploaded[start_i:start_i + chunk_size]
                end_i = min(start_i + chunk_size, total)
                bar.progress(start_i / total, text=f"Analysing papers {start_i + 1}–{end_i} of {total}...")
                files_payload = [("files", (f.name, f.getvalue(), "application/pdf")) for f in chunk]
                resp = requests.post(
                    f"{API_URL}/projects/{research_id}/upload_batch_fast",
                    files=files_payload,
                    data={"batch_tag": batch_tag if start_i == 0 else "Newly Added"},
                    timeout=300,
                )
                if resp.status_code == 200:
                    for item in resp.json().get("results", []):
                        if item["status"] == "analysed":
                            analysed.append(item)
                            log_box.success(f"Analysed: **{item['file']}** ({item['pages']} pages)")
                        elif item["status"] == "duplicate":
                            duplicates.append(item)
                            log_box.info(f"Duplicate skipped: **{item['file']}** — {item['reason']}")
                        else:
                            failed.append(item)
                            log_box.warning(f"Failed: **{item['file']}** — {item['reason']}")
                else:
                    for f in chunk:
                        failed.append({"file": f.name, "reason": resp.text})
                    log_box.error(f"Batch error: {resp.text}")

            bar.progress(1.0, text=f"Finished processing {total} file(s).")
            st.session_state["last_upload_summary"] = {
                "analysed": analysed,
                "duplicates": duplicates,
                "failed": failed,
            }
            st.rerun()


def build_editorial_network(papers, edges, filter_rel, height_px="440px"):
    net = Network(height=height_px, width="100%", bgcolor="#FFFFFF", font_color="#17243A", directed=True)
    net.barnes_hut(gravity=-2800, central_gravity=0.25, spring_length=150, spring_strength=0.04)

    for p in papers:
        color = TOPIC_PALETTE[p["cluster_id"] % len(TOPIC_PALETTE)]
        size = 15 + int(p["authority_score"] * 65)
        short_lbl = p["title"][:26] + ("..." if len(p["title"]) > 26 else "")
        tip = f"{p['title']} ({p['year']})\nTopic: {p['cluster_name']}\nTakeaway: {p['card'].get('tldr', '')}"
        net.add_node(p["id"], label=short_lbl, title=tip, color=color, size=size)

    for e in edges:
        rel = e["relation"]
        if filter_rel != "All" and rel != filter_rel:
            continue
        if rel == "contradicts":
            color, width, dashes, lbl = "#DC2626", 2.4, True, "Contradicts"
        elif rel == "builds_on":
            color, width, dashes, lbl = "#0D9488", 2.2, False, "Builds On"
        else:
            color, width, dashes, lbl = "#94A3B8", 1.1, True, "Related"
        net.add_edge(e["source"], e["target"], color=color, width=width, dashes=dashes, label=lbl, title=e.get("evidence", lbl))

    with tempfile.NamedTemporaryFile(delete=False, suffix=".html", mode="w", encoding="utf-8") as tmp:
        net.save_graph(tmp.name)
        tmp_path = tmp.name
    with open(tmp_path, "r", encoding="utf-8") as f:
        html = f.read()
    os.remove(tmp_path)
    return html


def main():
    st.session_state.setdefault("active_research_id", None)
    st.session_state.setdefault("top_nav", "My Research")
    st.session_state.setdefault("ws_nav", "Overview")
    st.session_state.setdefault("confirm_delete_id", None)

    # =========================================================================
    # MIDNIGHT NAVY SIDEBAR (#17243A)
    # =========================================================================
    st.sidebar.markdown("""
    <div style="padding: 0.25rem 0.25rem 0.65rem 0.25rem;">
        <div style="font-family:'Plus Jakarta Sans',sans-serif; font-size:20px; font-weight:800; color:#FFFFFF; line-height:1.25;">
            Rapid Knowledge<br>Intelligence
        </div>
        <div style="font-size:13px; color:#A7B8E8; margin-top:0.35rem;">
            From Information Overload to Connected Understanding.
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.sidebar.markdown("---")

    if st.session_state["active_research_id"]:
        if st.sidebar.button("← Back to My Research", use_container_width=True):
            st.session_state["active_research_id"] = None
            st.session_state["top_nav"] = "My Research"
            st.session_state.pop("last_upload_summary", None)
            st.rerun()

        st.sidebar.markdown("<div style='font-size:12px; text-transform:uppercase; letter-spacing:0.06em; color:#A7B8E8; margin:0.85rem 0 0.4rem 0.2rem; font-weight:700;'>Workspace</div>", unsafe_allow_html=True)
        ws_items = [
            "Overview",
            "Research Landscape",
            "Knowledge Connections",
            "Prioritize Papers",
            "Research Insights",
            "Ask Questions",
            "Test Understanding",
        ]
        for label in ws_items:
            is_active = st.session_state["ws_nav"] == label
            if st.sidebar.button(label, key=f"nav_ws_{label}", type="primary" if is_active else "secondary", use_container_width=True):
                st.session_state["ws_nav"] = label
                st.rerun()
    else:
        top_items = ["My Research", "Create Research", "Settings", "About"]
        for item in top_items:
            is_active = st.session_state["top_nav"] == item
            if st.sidebar.button(item, key=f"nav_top_{item}", type="primary" if is_active else "secondary", use_container_width=True):
                st.session_state["top_nav"] = item
                st.rerun()

    # =========================================================================
    # PART A: TOP-LEVEL PAGES
    # =========================================================================
    if not st.session_state["active_research_id"]:
        nav = st.session_state["top_nav"]

        if nav == "My Research":
            st.markdown("<h1 style='margin-bottom:0.1rem;'>My Research</h1>", unsafe_allow_html=True)
            st.markdown("<p style='color:#667085; margin-top:0; margin-bottom:1.1rem;'>Your research projects, organized in one intelligent workspace.</p>", unsafe_allow_html=True)

            s_col, b_col = st.columns([4, 1.4])
            with s_col:
                q_filter = st.text_input("Search projects", placeholder="Search projects, documents, or objectives...", label_visibility="collapsed")
            with b_col:
                if st.button("+ Create New Research", type="primary", use_container_width=True):
                    st.session_state["top_nav"] = "Create Research"
                    st.rerun()

            projects = api_get("/projects").get("projects", [])

            if not projects:
                st.markdown("""
                <div class="rki-card" style="text-align:center; padding:3.5rem 2rem; margin-top:1rem;">
                    <div class="badge-indigo" style="margin-bottom:0.75rem;">Getting Started</div>
                    <h3 style="margin-bottom:0.5rem;">Your research journey starts here</h3>
                    <p style="color:#667085; max-width:520px; margin:0 auto 1.25rem auto;">
                        Create an independent research workspace and upload your first PDF papers to map topics, discover connections, and surface research gaps.
                    </p>
                </div>
                """, unsafe_allow_html=True)
                mid = st.columns([2, 1.4, 2])[1]
                if mid.button("Create Your First Research", type="primary", use_container_width=True):
                    st.session_state["top_nav"] = "Create Research"
                    st.rerun()
            else:
                shown_projects = [
                    p for p in projects
                    if not q_filter.strip()
                    or q_filter.lower() in p["research_name"].lower()
                    or q_filter.lower() in (p.get("research_objective") or "").lower()
                    or q_filter.lower() in (p.get("description") or "").lower()
                ]

                cols = st.columns(2)
                for idx, proj in enumerate(shown_projects):
                    with cols[idx % 2]:
                        pill_cls = "badge-sage" if proj["status"] == "Ready" else "badge-sand"
                        obj_txt = proj.get("research_objective") or proj.get("description") or "No objective specified."
                        st.markdown(f"""
                        <div class="rki-card">
                            <h4 style="margin:0 0 0.45rem 0;">{proj['research_name']}</h4>
                            <p style="color:#667085; margin:0 0 0.85rem 0; min-height:2.7rem;">{obj_txt}</p>
                            <div style="font-size:14px; color:#17243A; margin-bottom:0.85rem;">
                                <strong>{proj['paper_count']} Papers</strong> &nbsp;•&nbsp; <span style="color:#667085;">Last updated {proj['updated_at']}</span>
                            </div>
                            <div style="display:flex; justify-content:space-between; align-items:center;">
                                <span class="{pill_cls}">{proj['status']}</span>
                                <span style="font-size:13.5px; color:#667085;">{proj['analysed_count']} Analysed</span>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)

                        b1, b2, b3, b4 = st.columns([1.8, 1.4, 1, 1])
                        if b1.button("Open Research", key=f"open_{proj['id']}", type="primary", use_container_width=True):
                            st.session_state["active_research_id"] = proj["id"]
                            st.session_state["ws_nav"] = "Overview"
                            st.rerun()
                        if b2.button("Add Papers", key=f"add_{proj['id']}", use_container_width=True):
                            st.session_state["active_research_id"] = proj["id"]
                            st.session_state["ws_nav"] = "Overview"
                            st.session_state["open_upload_box"] = True
                            st.rerun()
                        with b3.popover("Rename", use_container_width=True):
                            r_name = st.text_input("Project Name", value=proj["research_name"], key=f"rn_{proj['id']}")
                            r_obj = st.text_input("Objective", value=proj.get("research_objective", ""), key=f"ro_{proj['id']}")
                            if st.button("Save", key=f"rs_{proj['id']}", type="primary"):
                                requests.put(
                                    f"{API_URL}/projects/{proj['id']}",
                                    json={"research_name": r_name, "description": proj.get("description", ""), "research_objective": r_obj},
                                    timeout=10,
                                )
                                st.rerun()
                        if b4.button("Delete", key=f"del_{proj['id']}", use_container_width=True):
                            st.session_state["confirm_delete_id"] = proj["id"]

                        if st.session_state.get("confirm_delete_id") == proj["id"]:
                            st.warning(f"Delete **{proj['research_name']}** and all {proj['paper_count']} paper(s)?")
                            cd1, cd2 = st.columns(2)
                            if cd1.button("Confirm Delete", key=f"yes_del_{proj['id']}", type="primary", use_container_width=True):
                                requests.delete(f"{API_URL}/projects/{proj['id']}", timeout=10)
                                st.session_state["confirm_delete_id"] = None
                                st.rerun()
                            if cd2.button("Cancel", key=f"no_del_{proj['id']}", use_container_width=True):
                                st.session_state["confirm_delete_id"] = None
                                st.rerun()

        elif nav == "Create Research":
            st.markdown("<h1 style='margin-bottom:0.15rem;'>Create New Research</h1>", unsafe_allow_html=True)
            st.markdown("<p style='color:#667085; margin-top:0;'>Set up an isolated workspace so your papers, maps, and insights never mix across projects.</p>", unsafe_allow_html=True)

            with st.form("create_project_form"):
                name = st.text_input("Research Name *", placeholder="e.g., Artificial Intelligence in Healthcare")
                desc = st.text_area("Topic Description", placeholder="e.g., Analysing clinical diagnostic models and patient outcome studies.")
                obj = st.text_input("Research Objective (Optional)", placeholder="e.g., Identify main methods, limitations, and future opportunities.")
                submitted = st.form_submit_button("Create Research Workspace", type="primary")
                if submitted:
                    if not name.strip():
                        st.error("Please enter a Research Name.")
                    else:
                        res = requests.post(
                            f"{API_URL}/projects",
                            json={"research_name": name, "description": desc, "research_objective": obj},
                            timeout=10,
                        )
                        if res.status_code == 200:
                            st.session_state["active_research_id"] = res.json()["id"]
                            st.session_state["ws_nav"] = "Overview"
                            st.rerun()
                        else:
                            st.error(res.text)

        elif nav == "Settings":
            st.markdown("<h1 style='margin-bottom:0.15rem;'>Settings</h1>", unsafe_allow_html=True)
            st.markdown("""
            <div class="rki-card">
                <h4>Reading & Cognitive Load Preferences</h4>
                <p style="color:#667085; margin-bottom:0;">
                    Rapid Knowledge Intelligence caps lists at 6 papers per page and keeps verbatim PDF quotes tucked inside expandable sections so you can study dense literature without visual clutter.
                </p>
            </div>
            """, unsafe_allow_html=True)
            st.session_state["show_advanced_metrics"] = st.checkbox(
                "Show optional technical weights in charts and lists",
                value=st.session_state.get("show_advanced_metrics", False),
            )

        elif nav == "About":
            st.markdown("<h1 style='margin-bottom:0.15rem;'>About Rapid Knowledge Intelligence</h1>", unsafe_allow_html=True)
            st.markdown("""
            <div class="rki-card">
                <h4>From Information Overload to Connected Understanding</h4>
                <p style="color:#667085; margin-bottom:0;">
                    Rapid Knowledge Intelligence transforms dense collections of academic PDFs into structured, page-verified knowledge workspaces. Every project maintains isolated papers, topic maps, relationship graphs, reading priorities, grounded Q&A, and source-verified quizzes.
                </p>
            </div>
            """, unsafe_allow_html=True)

        return

    # =========================================================================
    # PART B: ISOLATED RESEARCH WORKSPACE
    # =========================================================================
    rid = st.session_state["active_research_id"]
    ws = api_get(f"/projects/{rid}/workspace")
    proj = ws["project"]
    papers = ws["papers"]
    edges = ws["edges"]
    clusters = ws["clusters"]
    latest_quiz = ws.get("latest_quiz")
    ws_nav = st.session_state["ws_nav"]
    show_adv = st.session_state.get("show_advanced_metrics", False)

    st.markdown(f"<h1 style='margin-bottom:0.15rem;'>{proj['research_name']}</h1>", unsafe_allow_html=True)
    sub_line = proj.get("research_objective") or proj.get("description") or ""
    if sub_line:
        st.markdown(f"<p style='color:#667085; margin-top:0; margin-bottom:1rem;'>{sub_line}</p>", unsafe_allow_html=True)

    # -------------------------------------------------------------------------
    # 1. OVERVIEW
    # -------------------------------------------------------------------------
    if ws_nav == "Overview":
        render_guide(
            "Your workspace home showing metrics, topic clusters, connection network, and structured paper summaries.",
            "See the entire research landscape on one clean screen and add new PDFs anytime.",
            "Upload PDFs below or inspect any paper card for verified findings and page citations.",
            "Structured summaries with page citations, topic groupings, and connection counts.",
        )

        if not papers:
            st.markdown(f"""
            <div class="rki-card">
                <h4>{proj['research_name']} — Workspace Ready</h4>
                <p style="color:#667085; margin-bottom:0;">Upload your research PDFs below to extract structured findings, map topics, and discover connections.</p>
            </div>
            """, unsafe_allow_html=True)
            render_upload_widget(rid, batch_tag="Initial Upload", key_prefix="first_upload")
            return

        k1, k2, k3, k4 = st.columns(4)
        analysed_cnt = sum(1 for p in papers if p["processing_status"] == "Analysed")
        k1.markdown(f'<div class="rki-metric"><div class="rki-metric-lbl">Total Papers</div><div class="rki-metric-val">{len(papers)}</div></div>', unsafe_allow_html=True)
        k2.markdown(f'<div class="rki-metric"><div class="rki-metric-lbl">Successfully Analysed</div><div class="rki-metric-val">{analysed_cnt}</div></div>', unsafe_allow_html=True)
        k3.markdown(f'<div class="rki-metric"><div class="rki-metric-lbl">Topics Discovered</div><div class="rki-metric-val">{len(clusters)}</div></div>', unsafe_allow_html=True)
        k4.markdown(f'<div class="rki-metric"><div class="rki-metric-lbl">Connections</div><div class="rki-metric-val">{len(edges)}</div></div>', unsafe_allow_html=True)

        u_col, r_col = st.columns([3.6, 1])
        with u_col:
            with st.expander("+ Add More Papers to This Research", expanded=st.session_state.pop("open_upload_box", False)):
                st.caption("New PDFs are added strictly to this project. Existing papers and insights remain preserved.")
                render_upload_widget(rid, batch_tag="Newly Added", key_prefix="more_upload")
        with r_col:
            if st.button("Refresh Analysis", use_container_width=True):
                requests.post(f"{API_URL}/projects/{rid}/refresh", timeout=25)
                st.rerun()

        if "last_upload_summary" in st.session_state:
            rep = st.session_state["last_upload_summary"]
            s1, s2, s3 = st.columns(3)
            s1.success(f"Newly Analysed: {len(rep['analysed'])}")
            s2.info(f"Duplicates Skipped: {len(rep['duplicates'])}")
            s3.warning(f"Failed / Unreadable: {len(rep['failed'])}")

        v1, v2 = st.columns(2)
        with v1:
            st.markdown('<div class="rki-card" style="padding-bottom:0.5rem;"><h4 style="margin:0 0 0.25rem 0;">Topic Clusters</h4>', unsafe_allow_html=True)
            df_mini = pd.DataFrame([
                {"Paper": p["title"], "Theme": p["cluster_name"], "X": p["pca_x"], "Y": p["pca_y"], "Size": max(p["authority_score"], 0.03)}
                for p in papers
            ])
            fig_mini = px.scatter(
                df_mini, x="X", y="Y", color="Theme", size="Size", hover_name="Paper",
                color_discrete_sequence=TOPIC_PALETTE, template="plotly_white", height=270,
            )
            fig_mini.update_layout(
                margin=dict(l=10, r=10, t=10, b=10),
                xaxis_visible=False,
                yaxis_visible=False,
                showlegend=True,
                font=dict(color="#17243A", size=13),
            )
            st.plotly_chart(fig_mini, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

        with v2:
            st.markdown('<div class="rki-card" style="padding-bottom:0.5rem;"><h4 style="margin:0 0 0.25rem 0;">Paper Connection Network</h4>', unsafe_allow_html=True)
            st.iframe(build_editorial_network(papers, edges, "All", height_px="270px"), height=275)
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("### Structured Paper Summaries")
        f_col1, f_col2 = st.columns(2)
        batch_filter = f_col1.radio("Filter Papers", ["All Papers", "Newly Added", "Previously Analysed"], horizontal=True)
        read_depth = f_col2.radio("Reading Depth", ["10-Second Takeaway", "Structured Summary", "Summary + Page Quotes"], index=1, horizontal=True)

        visible_papers = [p for p in papers if batch_filter == "All Papers" or p.get("batch_tag") == batch_filter]
        page_size = 6
        max_pg = max(1, (len(visible_papers) + page_size - 1) // page_size)
        pg = st.number_input("Page (6 papers per page)", 1, max_pg, 1)
        start = (pg - 1) * page_size
        page_slice = visible_papers[start:start + page_size]

        p_cols = st.columns(2)
        for idx, p in enumerate(page_slice):
            with p_cols[idx % 2]:
                c = p["card"]
                pages = c.get("evidence_pages") or {}
                res_pg = pages.get("result", 1)
                tldr = c.get("tldr") or c.get("result") or ""
                st.markdown(f"""
                <div class="rki-card">
                    <h4 style="margin:0 0 0.4rem 0;">{p['title']}</h4>
                    <p style="color:#667085; margin:0 0 0.85rem 0;">{tldr}</p>
                    <div style="display:flex; justify-content:space-between; align-items:center;">
                        <span style="font-size:13.5px; color:#667085;">Published {p['year']} • {p.get('page_count', 1)} Pages</span>
                        <span class="cite-pill">Citation: p. {res_pg}</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)

                if read_depth != "10-Second Takeaway":
                    with st.expander("View Full Extracted Details & Quotes"):
                        evidence = c.get("evidence", {})
                        for fld, lbl in [
                            ("problem", "Research Problem"),
                            ("method", "Methodology"),
                            ("dataset", "Dataset"),
                            ("result", "Main Findings"),
                            ("limitation", "Limitations"),
                        ]:
                            val = c.get(fld)
                            if val:
                                pg_num = pages.get(fld, 1)
                                st.markdown(f"**{lbl} (p. {pg_num}):** {val}")
                                if read_depth == "Summary + Page Quotes" and evidence.get(fld):
                                    st.caption(f"“{evidence[fld]}” — Page {pg_num}")

    # -------------------------------------------------------------------------
    # 2. RESEARCH LANDSCAPE
    # -------------------------------------------------------------------------
    elif ws_nav == "Research Landscape":
        st.subheader("Research Landscape")
        st.markdown("<p style='color:#667085; margin-top:-0.5rem;'>Explore how your uploaded papers group into natural research themes.</p>", unsafe_allow_html=True)

        if not papers:
            st.info("Upload papers in Overview to generate the Research Landscape.")
            return

        t_cols = st.columns(len(clusters))
        for idx, cl in enumerate(clusters):
            cnt = sum(1 for p in papers if p["cluster_id"] == cl["id"])
            t_cols[idx].markdown(
                f'<div class="rki-metric"><div class="rki-metric-lbl">Theme {idx+1}</div><div style="font-weight:700; color:#17243A;">{cl["name"]}</div><div class="rki-metric-sub">{cnt} paper(s)</div></div>',
                unsafe_allow_html=True,
            )

        df_land = pd.DataFrame([
            {
                "Paper": p["title"],
                "Year": str(p["year"]),
                "Theme": p["cluster_name"],
                "X": p["pca_x"],
                "Y": p["pca_y"],
                "Importance": max(p["authority_score"], 0.03),
                "Takeaway": p["card"].get("tldr", ""),
            }
            for p in papers
        ])
        fig = px.scatter(
            df_land, x="X", y="Y", color="Theme", size="Importance", hover_name="Paper",
            hover_data={"Year": True, "Takeaway": True, "X": False, "Y": False, "Importance": show_adv},
            color_discrete_sequence=TOPIC_PALETTE, template="plotly_white", height=480,
        )
        fig.update_layout(
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            font=dict(color="#17243A", size=14),
            xaxis_title="Topic Dimension 1",
            yaxis_title="Topic Dimension 2",
        )
        st.plotly_chart(fig, use_container_width=True)

    # -------------------------------------------------------------------------
    # 3. KNOWLEDGE CONNECTIONS
    # -------------------------------------------------------------------------
    elif ws_nav == "Knowledge Connections":
        st.subheader("Knowledge Connections")
        st.markdown("<p style='color:#667085; margin-top:-0.5rem;'>See how ideas evolved over time and inspect supporting evidence for every link.</p>", unsafe_allow_html=True)

        if not papers:
            st.info("Upload papers in Overview to map knowledge connections.")
            return

        r1, r2, r3 = st.columns(3)
        r1.markdown('<div class="rki-card"><span class="badge-sage">Builds On</span><p style="margin:0.5rem 0 0 0; color:#667085;">One paper extends methods or findings from earlier work.</p></div>', unsafe_allow_html=True)
        r2.markdown('<div class="rki-card"><span class="badge-sand">Contradicts</span><p style="margin:0.5rem 0 0 0; color:#667085;">Evidence suggests conflicting results or limitations.</p></div>', unsafe_allow_html=True)
        r3.markdown('<div class="rki-card"><span class="badge-indigo">Related</span><p style="margin:0.5rem 0 0 0; color:#667085;">Papers discuss closely related topics (not proof of contradiction).</p></div>', unsafe_allow_html=True)

        rel_filter = st.selectbox(
            "Filter relationship type:",
            ["All", "builds_on", "contradicts", "semantic"],
            format_func=lambda x: {"All": "All Connections", "builds_on": "Builds On", "contradicts": "Contradicts", "semantic": "Related Topics"}[x],
        )

        st.iframe(build_editorial_network(papers, edges, rel_filter, height_px="480px"), height=495)

        filtered_edges = [e for e in edges if rel_filter == "All" or e["relation"] == rel_filter]
        if filtered_edges:
            st.markdown("#### Inspect Connection Evidence")
            paper_titles = {p["id"]: p["title"] for p in papers}
            edge_options = {
                f"{paper_titles.get(e['source'], e['source'])[:36]} -> {paper_titles.get(e['target'], e['target'])[:36]} ({ {'builds_on':'Builds On','contradicts':'Contradicts','semantic':'Related'}[e['relation']] })": e
                for e in filtered_edges
            }
            chosen_lbl = st.selectbox("Select a connection to inspect its evidence:", list(edge_options.keys()))
            chosen_edge = edge_options[chosen_lbl]
            st.info(f"**Supporting Evidence:** {chosen_edge.get('evidence', 'Relationship derived from paper metadata.')}")

    # -------------------------------------------------------------------------
    # 4. PRIORITIZE PAPERS
    # -------------------------------------------------------------------------
    elif ws_nav == "Prioritize Papers":
        st.subheader("Read First Priority")
        st.markdown("<p style='color:#667085; margin-top:-0.5rem;'>Recommended based on your current research goals.</p>", unsafe_allow_html=True)

        if not papers:
            st.info("Upload papers in Overview first.")
            return

        default_obj = proj.get("research_objective") or "Understand the main methods, findings, and open limitations in this research."
        goal = st.text_input("What is your research objective?", value=default_obj)
        diverse = st.checkbox("Prioritize diverse perspectives (avoid repetitive papers)", value=True)

        if st.button("Rank My Reading List", type="primary") or goal:
            res = requests.post(
                f"{API_URL}/projects/{rid}/prioritize",
                json={"goal": goal, "use_diverse": diverse},
                timeout=15,
            ).json()

            col_first, col_later = st.columns(2)
            with col_first:
                st.markdown("#### Read First")
                for idx, item in enumerate(res.get("read_first", []), 1):
                    st.markdown(f"""
                    <div class="rki-card">
                        <h4 style="margin:0 0 0.25rem 0;">{item['title']}</h4>
                        <div style="font-size:13.5px; color:#667085; margin-bottom:0.55rem;">{item.get('page_count', 1)} pages • {item['cluster_name']}</div>
                        <span class="badge-sage">High Priority - Read First (#{idx})</span>
                        <p style="color:#17243A; margin:0.65rem 0 0 0;"><strong>Reason for Prioritizing:</strong> {item['reason']}</p>
                    </div>
                    """, unsafe_allow_html=True)

            with col_later:
                st.markdown("#### Explore Later")
                for item in res.get("explore_later", []):
                    st.markdown(f"""
                    <div class="rki-card">
                        <h4 style="margin:0 0 0.25rem 0;">{item['title']}</h4>
                        <div style="font-size:13.5px; color:#667085; margin-bottom:0.55rem;">{item.get('page_count', 1)} pages • {item['cluster_name']}</div>
                        <span class="badge-sand">Secondary Priority</span>
                        <p style="color:#667085; margin:0.65rem 0 0 0;">{item['reason']}</p>
                    </div>
                    """, unsafe_allow_html=True)

    # -------------------------------------------------------------------------
    # 5. RESEARCH INSIGHTS
    # -------------------------------------------------------------------------
    elif ws_nav == "Research Insights":
        st.subheader("Research Insights")
        st.markdown("<p style='color:#667085; margin-top:-0.5rem;'>Synthesized findings, methodologies, limitations, agreements, and potential gaps across your uploaded collection.</p>", unsafe_allow_html=True)

        if not papers:
            st.info("Upload papers in Overview to generate Research Insights.")
            return

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### Key Findings")
            for p in papers[:6]:
                pg = (p["card"].get("evidence_pages") or {}).get("result", 1)
                st.markdown(f'<div class="rki-card"><strong>{p["title"]}</strong> <span class="cite-pill">p. {pg}</span><p style="color:#667085; margin:0.4rem 0 0 0;">{p["card"].get("result", "N/A")}</p></div>', unsafe_allow_html=True)

            st.markdown("#### Methodologies Used")
            for p in papers[:6]:
                pg = (p["card"].get("evidence_pages") or {}).get("method", 1)
                st.markdown(f'<div class="rki-card"><strong>{p["title"]}</strong> <span class="cite-pill">p. {pg}</span><p style="color:#667085; margin:0.4rem 0 0 0;">{p["card"].get("method", "N/A")}</p></div>', unsafe_allow_html=True)

        with c2:
            st.markdown("#### Reported Limitations")
            for p in papers:
                if p["card"].get("limitation"):
                    pg = (p["card"].get("evidence_pages") or {}).get("limitation", 1)
                    st.markdown(f'<div class="rki-card"><strong>{p["title"]}</strong> <span class="cite-pill">p. {pg}</span><p style="color:#667085; margin:0.4rem 0 0 0;">{p["card"]["limitation"]}</p></div>', unsafe_allow_html=True)

            st.markdown("#### Areas of Agreement & Disagreement")
            builds = [e for e in edges if e["relation"] == "builds_on"]
            contra = [e for e in edges if e["relation"] == "contradicts"]
            st.markdown(f'<div class="rki-card"><span class="badge-sage">Agreement</span><p style="margin:0.45rem 0 0 0; color:#667085;">{len(builds)} connection(s) show studies extending shared foundational methods.</p></div>', unsafe_allow_html=True)
            for ce in contra:
                st.markdown(f'<div class="rki-card"><span class="badge-sand">Potential Disagreement</span><p style="margin:0.45rem 0 0 0; color:#667085;">{ce.get("evidence", "")}</p></div>', unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("#### Potential Research Gaps (Within Uploaded Collection)")
        st.caption("Disclaimer: Potential gaps listed below reflect limitations and open questions within your uploaded papers, not proven gaps across all published literature.")
        for cl in clusters:
            cl_lims = [p for p in papers if p["cluster_id"] == cl["id"] and p["card"].get("limitation")]
            if cl_lims:
                with st.expander(f"Theme: {cl['name']} — {len(cl_lims)} paper(s) note unresolved limitations"):
                    for p in cl_lims:
                        pg = (p["card"].get("evidence_pages") or {}).get("limitation", 1)
                        st.markdown(f"- **{p['title']} (p. {pg}):** {p['card']['limitation']}")

    # -------------------------------------------------------------------------
    # 6. ASK QUESTIONS
    # -------------------------------------------------------------------------
    elif ws_nav == "Ask Questions":
        st.subheader("Research Assistant")
        st.markdown("<p style='color:#667085; margin-top:-0.5rem;'>Answers are retrieved strictly from exact page passages in your uploaded PDFs.</p>", unsafe_allow_html=True)

        if not papers:
            st.info("Upload papers in Overview before asking questions.")
            return

        prompts = [
            "What are the main findings across these papers?",
            "Compare the methodologies used.",
            "Which papers disagree and why?",
            "What limitations are mentioned?",
        ]
        p_cols = st.columns(len(prompts))
        selected_prompt = ""
        for idx, prm in enumerate(prompts):
            if p_cols[idx].button(prm, key=f"prm_{idx}", use_container_width=True):
                selected_prompt = prm

        q_text = st.text_input("Ask anything about your uploaded research papers...", value=selected_prompt)

        if st.button("Ask Assistant", type="primary") or selected_prompt:
            if q_text.strip():
                with st.spinner("Searching exact PDF page passages and verifying citations..."):
                    resp = requests.post(f"{API_URL}/projects/{rid}/ask", json={"question": q_text}, timeout=60)
                    if resp.status_code != 200:
                        try:
                          error_data = resp.json()
                          error_message = error_data.get("detail", resp.text) if isinstance(error_data, dict) else resp.text
                        except ValueError:
                          error_message = resp.text[:1000] or "The backend returned an empty response."

                          st.error(f"Research request failed (HTTP {resp.status_code}): {error_message}")
                    else:
                        ans = resp.json()
                        st.markdown('<div class="rki-card"><h4 style="margin-top:0;">Synthesized Answer</h4>', unsafe_allow_html=True)
                        st.write(ans.get("answer_summary", ""))

                        quotes = ans.get("supporting_quotes", [])
                        if quotes:
                            pills_html = " ".join(f'<span class="badge-indigo">{q["paper"][:34]}, {q["page"]}</span>' for q in quotes)
                            st.markdown(f"<div style='margin:0.65rem 0;'>{pills_html}</div>", unsafe_allow_html=True)
                        st.markdown("</div>", unsafe_allow_html=True)

                        if ans.get("comparison_rows"):
                            st.markdown("#### Cross-Paper Comparison Table")
                            st.dataframe(pd.DataFrame(ans["comparison_rows"]), use_container_width=True)

                        if quotes:
                            with st.expander("Inspect Verbatim Source Quotes from Your PDFs"):
                                for sq in quotes:
                                    st.markdown(f"> “{sq.get('quote')}”  \n> — **{sq.get('paper')}** ({sq.get('page')})")

                        st.caption(f"**Notes & Uncertainties:** {ans.get('missing_evidence', '')}")

        if ws.get("queries"):
            with st.expander("Saved Question History for This Project"):
                for item in ws["queries"][:6]:
                    st.markdown(f"**Q ({item['created_at']}):** {item['question']}")
                    st.write(item["answer"].get("answer_summary", ""))
                    st.markdown("---")

    # -------------------------------------------------------------------------
    # 7. TEST UNDERSTANDING (REAL PROJECT-SPECIFIC QUIZ + EVIDENCE VALIDATION)
    # -------------------------------------------------------------------------
    elif ws_nav == "Test Understanding":
        st.subheader("Test Understanding")
        st.markdown("<p style='color:#667085; margin-top:-0.5rem;'>Multiple-choice comprehension quiz generated strictly from the analysed PDFs in this research project.</p>", unsafe_allow_html=True)

        analysed_papers = [p for p in papers if p["processing_status"] == "Analysed"]
        if not analysed_papers:
            st.warning("Not enough analysed research content to generate a reliable quiz. Upload and process more papers first.")
            return

        sess_state_key = f"active_quiz_session_{rid}"
        if sess_state_key not in st.session_state and latest_quiz:
            st.session_state[sess_state_key] = latest_quiz

        active_quiz = st.session_state.get(sess_state_key)
        current_paper_ids = {p["id"] for p in analysed_papers}

        # Alert if new papers were uploaded since this quiz was generated
        if active_quiz:
            quiz_paper_ids = set(active_quiz.get("source_paper_ids", []))
            if current_paper_ids != quiz_paper_ids:
                st.info(
                    f"Your research collection now has **{len(current_paper_ids)}** analysed paper(s) "
                    f"(this quiz was generated from **{len(quiz_paper_ids)}** paper(s)). Click **Regenerate Quiz** to include newly added papers."
                )

        c_btn1, c_btn2 = st.columns([1.6, 3])
        btn_label = "Regenerate Quiz" if active_quiz else "Generate Quiz"
        if c_btn1.button(btn_label, type="primary", use_container_width=True):
            with st.spinner(f"Generating & validating questions from {len(analysed_papers)} analysed paper(s)..."):
                resp = requests.post(f"{API_URL}/projects/{rid}/quiz", timeout=60)
                if resp.status_code != 200:
                    st.error(f"Quiz generation error: {resp.json().get('detail', resp.text)}")
                else:
                    st.session_state[sess_state_key] = resp.json()
                    st.session_state[f"quiz_answers_{rid}"] = {}
                    st.session_state[f"quiz_submitted_{rid}"] = False
                    st.rerun()

        if active_quiz:
            questions = active_quiz.get("questions", [])
            src_count = active_quiz.get("source_paper_count", len(active_quiz.get("source_paper_ids", [])))
            verified_count = sum(1 for q in questions if q.get("verified"))

            c_btn2.markdown(
                f"<div style='padding-top:0.45rem;'><span class='badge-indigo'>Generated from {src_count} source paper(s)</span> &nbsp; "
                f"<span class='badge-sage'>{verified_count}/{len(questions)} quotes verified in PDF</span></div>",
                unsafe_allow_html=True,
            )

            st.session_state.setdefault(f"quiz_answers_{rid}", {})
            st.session_state.setdefault(f"quiz_submitted_{rid}", False)

            for idx, q in enumerate(questions, 1):
                ver_badge = (
                    '<span class="badge-sage">Verified in Source PDF</span>'
                    if q.get("verified")
                    else '<span class="badge-sand">Needs Review (Paraphrased Evidence)</span>'
                )
                cited_str = ", ".join(q.get("supporting_papers", []))
                pg_num = q.get("page_number", 1)

                st.markdown(f"""
                <div class="rki-card" style="margin-bottom:0.4rem;">
                    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem; margin-bottom:0.55rem;">
                        <span class="badge-indigo">Question {idx} of {len(questions)} • {q.get('category', 'Research Findings')}</span>
                        {ver_badge}
                    </div>
                    <h4 style="margin:0 0 0.4rem 0;">{q.get('question')}</h4>
                    <div style="font-size:13.5px; color:#667085;">
                        Source: <strong>{cited_str}</strong> &nbsp;•&nbsp; Page {pg_num}
                    </div>
                </div>
                """, unsafe_allow_html=True)

                options = q.get("options", [])
                choice = st.radio(
                    f"Select answer for Question {idx}:",
                    options,
                    index=None,
                    key=f"q_opt_{active_quiz['id']}_{idx}",
                    label_visibility="collapsed",
                )
                if choice is not None:
                    st.session_state[f"quiz_answers_{rid}"][idx] = choice

                if st.session_state[f"quiz_submitted_{rid}"]:
                    user_ans = st.session_state[f"quiz_answers_{rid}"].get(idx)
                    correct_ans = q.get("correct_answer")
                    if user_ans == correct_ans:
                        st.success(f"**Correct!** {q.get('explanation')}")
                    else:
                        st.error(f"**Incorrect.** Your answer: *{user_ans or 'No answer selected'}* — **Verified Correct Answer:** *{correct_ans}*")
                        st.info(f"**Explanation:** {q.get('explanation')}")

                    with st.expander(f"Inspect Supporting Evidence ({cited_str}, p. {pg_num})"):
                        st.markdown(f"> “{q.get('source_quote', 'No verbatim quote captured.')}”  \n> — **{cited_str}** (Page {pg_num})")

                st.write("")

            if st.button("Check My Answers", type="primary", key=f"check_quiz_{active_quiz['id']}"):
                st.session_state[f"quiz_submitted_{rid}"] = True
                st.rerun()

            if st.session_state[f"quiz_submitted_{rid}"]:
                correct_total = sum(
                    1 for idx, q in enumerate(questions, 1)
                    if st.session_state[f"quiz_answers_{rid}"].get(idx) == q.get("correct_answer")
                )
                pct = int(round(100 * correct_total / max(len(questions), 1)))
                st.markdown(f"""
                <div class="rki-card">
                    <span class="badge-sage">Quiz Completed</span>
                    <h3 style="margin:0.45rem 0;">Score: {correct_total} / {len(questions)} ({pct}%)</h3>
                    <p style="color:#667085; margin:0;">Assessed against {src_count} analysed paper(s) in <strong>{proj['research_name']}</strong>.</p>
                </div>
                """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
