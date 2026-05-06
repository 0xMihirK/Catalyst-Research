"""
🔬 Catalyst Research Engine — Streamlit Frontend
Premium dark-themed UI with search, consensus meter, paper cards, and single-document chat.
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import asyncio
import json
import logging

import streamlit as st
import plotly.graph_objects as go
from langchain_core.prompts import ChatPromptTemplate
from app.models.llm_factory import get_llm

logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="Catalyst Research — Scientific Research Engine",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    /* ── Import Google Fonts ────────────────────────────────────────── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&family=Source+Serif+4:opsz,wght@8..60,400;8..60,500;8..60,600&display=swap');

    /* ── Global ───────────────────────────────────────────────────────── */
    .stApp {
        font-family: 'Inter', sans-serif;
    }

    /* ── Hero Header ──────────────────────────────────────────────────── */
    .hero-header {
        text-align: center;
        padding: 2rem 1rem 1rem;
        margin-bottom: 1rem;
    }
    .hero-header h1 {
        font-size: 2.8rem;
        font-weight: 700;
        background: linear-gradient(135deg,
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 0.5rem;
    }
    .hero-header p {
        font-size: 1.1rem;
        color:
        font-weight: 300;
    }

    /* ── Paper Card (Results List) ────────────────────────────────────── */
    .paper-card {
        background: linear-gradient(145deg, rgba(30,34,45,0.9), rgba(25,28,38,0.95));
        border: 1px solid rgba(102,126,234,0.15);
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        margin-bottom: 1rem;
        transition: all 0.3s ease;
        backdrop-filter: blur(10px);
    }
    .paper-card:hover {
        border-color: rgba(102,126,234,0.4);
        box-shadow: 0 4px 20px rgba(102,126,234,0.1);
        transform: translateY(-2px);
    }
    .paper-title {
        font-size: 1.05rem;
        font-weight: 600;
        color:
        margin-bottom: 0.4rem;
        line-height: 1.4;
    }
    .paper-meta {
        font-size: 0.82rem;
        color:
        margin-bottom: 0.5rem;
    }
    .paper-abstract {
        font-size: 0.88rem;
        color:
        line-height: 1.6;
    }

    /* ── Badges ───────────────────────────────────────────────────────── */
    .badge {
        display: inline-block;
        padding: 0.15rem 0.6rem;
        border-radius: 20px;
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-right: 0.4rem;
    }
    .badge-year {
        background: rgba(102,126,234,0.15);
        color:
        border: 1px solid rgba(102,126,234,0.3);
    }
    .badge-citations {
        background: rgba(72,187,120,0.15);
        color:
        border: 1px solid rgba(72,187,120,0.3);
    }
    .badge-type {
        background: rgba(237,137,54,0.15);
        color:
        border: 1px solid rgba(237,137,54,0.3);
    }

    /* ── Report Sheet Container (Dark-Themed) ──────────────────────── */
    .report-sheet {
        max-width: 850px;
        margin: 2rem auto;
        background: rgba(20, 23, 32, 0.95);
        color: #e0e0e0;
        padding: 3rem 3.5rem;
        border-radius: 8px;
        box-shadow: 0 4px 24px rgba(0,0,0,0.4);
        border: 1px solid rgba(255,255,255,0.06);
        font-family: 'Source Serif 4', serif;
        line-height: 1.8;
        font-size: 1.05rem;
    }

    @media (max-width: 768px) {
        .report-sheet {
            padding: 2rem;
            margin: 1rem auto;
        }
    }

    /* ── Report Typography ──────────────────────────────────────────── */
    .report-sheet h1, .report-sheet h2, .report-sheet h3 {
        font-family: 'Inter', sans-serif;
        color: #f0f0f0;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .report-sheet h1 { font-size: 1.6rem; }
    .report-sheet h2 { font-size: 1.3rem; color: #a0aec0; }
    .report-sheet h3 { font-size: 1.15rem; color: #a0aec0; }
    .report-sheet strong { color: #f0f0f0; }
    .report-sheet a {
        color: #667eea;
        text-decoration: none;
    }
    .report-sheet a:hover { text-decoration: underline; }
    .report-sheet blockquote {
        border-left: 4px solid rgba(102,126,234,0.4);
        padding-left: 1.5rem;
        font-style: italic;
        color: #a0aec0;
        margin: 2rem 0;
    }

    /* ── Citation Pill ────────────────────────────────────────────── */
    .cite-pill {
        display: inline-block;
        background: rgba(102,126,234,0.15);
        color: #667eea;
        border: 1px solid rgba(102,126,234,0.3);
        border-radius: 12px;
        padding: 0.05rem 0.5rem;
        font-size: 0.78rem;
        font-family: 'Inter', sans-serif;
        font-weight: 600;
        vertical-align: middle;
        margin: 0 0.1rem;
    }

    /* ── Stat Card ────────────────────────────────────────────────────── */
    .stat-card {
        background: linear-gradient(145deg, rgba(30,34,45,0.8), rgba(25,28,38,0.9));
        border: 1px solid rgba(255,255,255,0.06);
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
    }
    .stat-value {
        font-size: 2rem;
        font-weight: 700;
        background: linear-gradient(135deg,
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .stat-label {
        font-size: 0.8rem;
        color:
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-top: 0.3rem;
    }

    /* ── Sidebar Styling ──────────────────────────────────────────────── */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, rgba(15,17,23,0.98), rgba(20,23,32,0.98));
    }

    /* ── Divider ──────────────────────────────────────────────────────── */
    .gradient-divider {
        height: 2px;
        background: linear-gradient(90deg, transparent, rgba(102,126,234,0.4), transparent);
        margin: 1.5rem 0;
        border: none;
    }
</style>
""", unsafe_allow_html=True)

import re

@st.dialog("Supporting Evidence")
def show_evidence_modal(paper_id: str, top_papers: list):
    """Displays source data for a specific citation."""
    paper = next((p for p in top_papers if p.get('paper_id') == paper_id), None)
    
    if not paper:
        st.error(f"Could not find source data for citation: {paper_id}")
        return

    st.markdown(f"### {paper.get('title', 'Untitled')}")
    st.markdown(f"**Authors:** {paper.get('authors', 'Unknown')} | **Year:** {paper.get('publication_year', 'N/A')}")
    
    st.markdown("---")
    st.markdown("**Cited Evidence:**")
    st.info(paper.get('chunk_text', 'No evidence chunk found.'))
    
    col1, col2 = st.columns(2)
    if paper.get('source_url'):
        col1.link_button("🔗 View Original Paper", paper['source_url'])
    
    if col2.button("💬 Chat with this Paper"):
        st.session_state["chat_target"] = paper_id
        st.rerun()

def _shorten_citation(cid: str) -> str:
    """Convert full OpenAlex URL to short label."""
    if 'openalex.org/' in cid:
        return cid.split('/')[-1]
    return cid

def _format_citations_in_text(text: str, valid_ids: set) -> str:
    """Replace [https://openalex.org/W1234] with styled citation pills."""
    def replacer(match):
        cid = match.group(1)
        if cid in valid_ids:
            short = _shorten_citation(cid)
            return f'<span class="cite-pill" title="{cid}">{short}</span>'
        return match.group(0)
    return re.sub(r'\[([^\]]+)\]', replacer, text)

def render_interactive_report(text: str, top_papers: list):
    """Renders the synthesis inside a dark-themed report sheet with citation pills."""
    valid_ids = {p.get('paper_id') for p in top_papers}

    formatted_text = _format_citations_in_text(text, valid_ids)

    st.markdown('<div class="report-sheet">\n\n' + formatted_text + '\n\n</div>', unsafe_allow_html=True)

    all_brackets = re.findall(r'\[([^\]]+)\]', text)
    citations = sorted(list(set(cid for cid in all_brackets if cid in valid_ids)))

    if citations:
        st.markdown("### 🔍 Interactive Sources")
        st.caption("Click a source to view the underlying evidence chunk.")
        
        cols_per_row = 4
        for i in range(0, len(citations), cols_per_row):
            batch = citations[i : i + cols_per_row]
            cols = st.columns(cols_per_row)
            for j, cid in enumerate(batch):
                label = _shorten_citation(cid)
                if cols[j].button(f"📄 {label}", key=f"src_{cid}", use_container_width=True):
                    show_evidence_modal(cid, top_papers)

def render_truth_meter(consensus_data: dict) -> go.Figure:
    """Create a premium donut chart for truth visualization."""
    if not consensus_data or all(v == 0 for v in consensus_data.values()):
        return None

    labels = []
    values = []
    colors = []

    color_map = {
        "yes": "#48bb78",
        "no": "#f56565",
        "possibly": "#ed8936",
        "mixed": "#667eea",
    }

    label_map = {
        "yes": "Yes (Supports)",
        "no": "No (Contradicts)",
        "possibly": "Possibly (Inconclusive)",
        "mixed": "Mixed Findings",
    }

    for key in ["yes", "no", "possibly", "mixed"]:
        val = consensus_data.get(key, 0)
        if val > 0:
            labels.append(label_map.get(key, key))
            values.append(val)
            colors.append(color_map.get(key, "#667eea"))

    fig = go.Figure(data=[go.Pie(
        labels=labels,
        values=values,
        hole=0.55,
        marker=dict(
            colors=colors,
            line=dict(color="rgba(0,0,0,0.3)", width=2),
        ),
        textinfo="label+percent",
        textfont=dict(size=13, family="Inter", color="white"),
        hovertemplate="<b>%{label}</b><br>%{percent}<extra></extra>",
    )])

    fig.update_layout(
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.15,
            xanchor="center",
            x=0.5,
            font=dict(color="white", size=12, family="Inter"),
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=20, b=40, l=20, r=20),
        height=320,
        annotations=[dict(
            text="<b>Truth Meter</b>",
            x=0.5, y=0.5,
            font_size=16,
            font_color="white",
            font_family="Inter",
            showarrow=False,
        )],
    )

    return fig

def _extract_abstract_preview(paper: dict, max_len: int = 300) -> str:
    """Extract a meaningful abstract preview, avoiding raw reference dumps."""
    text = paper.get("chunk_text", paper.get("abstract_snippet", ""))
    if not text:
        return "No abstract available."
    lines = text.split('\n')
    meaningful = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if any(stripped.startswith(p) for p in ['doi:', 'DOI:', 'http', '10.', 'References', 'REFERENCES']):
            continue
        if len(stripped) < 30 and stripped.endswith('.'):
            continue
        meaningful.append(stripped)
        if sum(len(l) for l in meaningful) >= max_len:
            break
    preview = ' '.join(meaningful)[:max_len]
    if len(preview) < len(' '.join(meaningful)):
        preview += '…'
    return preview

def render_paper_card_native(paper: dict, index: int):
    """Render a single paper using native Streamlit components for reliable display."""
    title = paper.get("title", "Untitled")
    authors = paper.get("authors", "Unknown")
    year = paper.get("publication_year", "N/A")
    citations = paper.get("citation_count", 0)
    study_type = paper.get("study_type", "article").replace("_", " ").title()
    source_url = paper.get("source_url", "")
    preview = _extract_abstract_preview(paper)

    with st.container(border=True):
        link_md = f"  [🔗 View Paper]({source_url})" if source_url else ""
        st.markdown(f"**{index}. {title}**{link_md}")
        st.caption(f"{authors}")

        c1, c2, c3 = st.columns(3)
        c1.markdown(f"📅 **{year}**")
        c2.markdown(f"📊 **{citations}** citations")
        c3.markdown(f"📋 {study_type}")

        st.markdown(f"<p style='font-size: 0.88rem; color: #a0aec0; line-height: 1.6;'>{preview}</p>", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### ⚙️ Search Filters")
    st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)

    year_from = st.slider("📅 Publication Year (From)", 2000, 2026, 2015)
    max_results = st.slider("📄 Papers to Search/Retrieve", 10, 100, 20, step=10)

    study_types = st.multiselect(
        "📋 Study Types",
        options=[
            "meta_analysis", "systematic_review", "clinical_trial",
            "observational", "review", "article", "case_report",
        ],
        default=[],
        format_func=lambda x: x.replace("_", " ").title(),
    )

    field_of_study = st.text_input("🔬 Field of Study", placeholder="e.g., Medicine, Biology")

    st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)
    st.markdown("### 🎛️ LLM & Tuning Settings")
    llm_temperature = st.slider("🌡️ LLM Temperature", 0.0, 1.0, 0.2, step=0.1)
    hybrid_alpha = st.slider("⚖️ Hybrid Search Alpha (0=Keyword, 1=Semantic)", 0.0, 1.0, 0.6, step=0.1)
    chunk_size = st.slider("✂️ Chunk Size (Fulltext Parsing)", 256, 2048, 768, step=128)
    
    os.environ["CHUNK_SIZE"] = str(chunk_size)
    
    st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)
    st.markdown("### 📊 Database Info")

    try:
        from app.retrieval.vectorstore import get_collection_stats
        stats = get_collection_stats()
        st.metric("Text Chunks Indexed", stats.get("document_count", 0))
    except Exception:
        st.metric("Text Chunks Indexed", "—")

    st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)

st.markdown("""
<div class="hero-header">
    <h1>🔬 Catalyst Research</h1>
    <p>AI-Powered Scientific Research Engine — Search 450M+ papers with hallucination-free synthesis</p>
</div>
""", unsafe_allow_html=True)

query = st.text_input(
    "Research Query",
    placeholder="e.g., Does intermittent fasting improve cardiovascular health?",
    label_visibility="collapsed",
    key="search_query",
)

col_search, col_clear = st.columns([5, 1])
with col_search:
    search_clicked = st.button("🔍 Search & Synthesize", use_container_width=True, type="primary")
with col_clear:
    if st.button("🗑️ Clear", use_container_width=True):
        if "results" in st.session_state:
            del st.session_state["results"]
        if "chat_history" in st.session_state:
            del st.session_state["chat_history"]
            
        with st.spinner("Wiping entire database..."):
            from app.retrieval.vectorstore import clear_collection
            clear_collection()
            
        st.rerun()

st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)

if search_clicked and query:
    with st.status("🔬 Running research pipeline...", expanded=True) as status:
        st.write("📡 Searching OpenAlex & ChromaDB...")

        filters = {
            "year_from": year_from, 
            "max_results": max_results,
            "llm_temperature": llm_temperature,
            "hybrid_alpha": hybrid_alpha
        }
        if study_types:
            filters["study_type"] = study_types
        if field_of_study:
            filters["field_of_study"] = field_of_study

        try:
            from app.graph.graph import run_research_pipeline_sync

            st.write("🔄 Retrieving and re-ranking papers...")
            final_state = run_research_pipeline_sync(query=query, metadata_filters=filters)

            st.write("✅ Pipeline complete!")
            status.update(label="✅ Research complete!", state="complete")

            st.session_state["results"] = final_state
            st.session_state["query"] = query

        except Exception as e:
            status.update(label="❌ Error", state="error")
            st.error(f"Pipeline error: {e}")
            logger.error(f"Pipeline error: {e}", exc_info=True)

if "results" in st.session_state:
    results = st.session_state["results"]
    query_display = st.session_state.get("query", "")

    top_papers = results.get("top_papers", [])
    consensus = results.get("consensus_data", {})

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-value">{len(top_papers)}</div>
            <div class="stat-label">Papers Analyzed</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        total_citations = sum(p.get("citation_count", 0) for p in top_papers)
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-value">{total_citations:,}</div>
            <div class="stat-label">Total Citations</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        avg_year = int(sum(p.get("publication_year", 0) for p in top_papers) / max(len(top_papers), 1))
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-value">{avg_year}</div>
            <div class="stat-label">Avg. Year</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)

    tab_synthesis, tab_papers, tab_consensus, tab_chat = st.tabs([
        "📝 Synthesis", "📄 Papers", "📊 Truth", "💬 Chat"
    ])

    with tab_synthesis:
        synthesis = results.get("raw_synthesis", "")
        top_papers = results.get("top_papers", [])

        if synthesis:
            from datetime import datetime
            current_date = datetime.now().strftime("%Y-%m-%d")
            st.markdown(
                f"""
                <div style="text-align: center; color: #7a8599; font-size: 0.85rem; margin-bottom: 1rem; letter-spacing: 1px;">
                    QUERY: {query_display.upper()} | PAPERS: {len(top_papers)} | DATE: {current_date}
                </div>
                """,
                unsafe_allow_html=True
            )
            render_interactive_report(synthesis, top_papers)

            st.markdown('<div style="margin-top: 2rem;"></div>', unsafe_allow_html=True)
            if st.button("📋 Copy Report to Clipboard", use_container_width=True):
                st.code(synthesis, language="markdown")
                st.toast("Report ready for copying!")
        else:
            st.info("No synthesis was generated. Try refining your query.")

    with tab_papers:
        if top_papers:
            st.markdown(f"**{len(top_papers)} papers** ranked by highest citation count")
            for i, paper in enumerate(top_papers, 1):
                render_paper_card_native(paper, i)
        else:
            st.info("No papers found. Try broadening your search.")

    with tab_consensus:
        if consensus and any(v > 0 for v in consensus.values()):
            st.markdown("### 📊 Truth Meter")
            st.markdown("*Based on adversarial stance detection across analyzed papers*")

            fig = render_truth_meter(consensus)
            if fig:
                st.plotly_chart(fig, use_container_width=True)

            st.markdown("#### Detailed Breakdown")
            stance_map = results.get("paper_stance_map", {})
            if stance_map:
                for pid, stance_info in stance_map.items():
                    stance = stance_info.get("stance", "mixed") if isinstance(stance_info, dict) else str(stance_info)
                    confidence = stance_info.get("confidence", 0) if isinstance(stance_info, dict) else 0
                    rationale = stance_info.get("rationale", "") if isinstance(stance_info, dict) else ""

                    title = pid
                    for p in top_papers:
                        if p.get("paper_id") == pid:
                            title = p.get("title", pid)[:80]
                            break

                    emoji = {"yes": "✅", "no": "❌", "possibly": "🟡", "mixed": "🔵"}.get(stance, "⬜")
                    st.markdown(f"{emoji} **{stance.upper()}** (conf: {confidence:.0%}) — {title}")
                    if rationale:
                        st.caption(f"  _{rationale}_")
        else:
            st.info("Truth analysis is only available for binary/yes-no research questions.")

    with tab_chat:
        st.markdown("### 💬 Chat with a Paper")
        st.markdown("*Select a paper and ask detailed questions about its content*")

        if top_papers:
            paper_options = {
                f"{p.get('title', 'Untitled')[:70]} ({p.get('publication_year', '?')})": p
                for p in top_papers
            }
            
            default_index = 0
            if "chat_target" in st.session_state:
                target_id = st.session_state["chat_target"]
                for i, p in enumerate(top_papers):
                    if p.get("paper_id") == target_id:
                        default_index = i
                        break
            
            paper_titles = list(paper_options.keys())
            selected_title = st.selectbox("Select a paper:", paper_titles, index=default_index)
            selected_paper = paper_options[selected_title]

            if "chat_history" not in st.session_state:
                st.session_state["chat_history"] = []

            for msg in st.session_state["chat_history"]:
                with st.chat_message(msg["role"]):
                    st.write(msg["content"])

            user_question = st.chat_input("Ask about this paper...")
            if user_question:
                st.session_state["chat_history"].append({"role": "user", "content": user_question})
                with st.chat_message("user"):
                    st.write(user_question)

                with st.chat_message("assistant"):
                    with st.spinner("Thinking..."):
                        try:
                            from app.api.chat import ChatRequest

                            paper_id = selected_paper.get("paper_id", "")
                            all_chunks = [
                                p.get("chunk_text", "")
                                for p in results.get("top_papers", [])
                                if p.get("paper_id") == paper_id and p.get("chunk_text")
                            ]
                            context = selected_paper.get("chunk_text", "")
                            if not context and all_chunks:
                                context = "\n\n".join(all_chunks)
                            
                            context = context[:60000]

                            chat_prompt = ChatPromptTemplate.from_messages([
                                ("system", "You answer questions about a scientific paper. Use ONLY the provided content. Never fabricate information."),
                                ("human", f"Paper: {selected_paper.get('title', '')}\n\nContent:\n{context}\n\nQuestion: {user_question}")
                            ])

                            from app.graph.graph import AsyncRunner
                            llm = get_llm(temperature=0.1)
                            chain = chat_prompt | llm
                            result = AsyncRunner.run(chain.ainvoke({}))
                            answer = result.content if hasattr(result, "content") else str(result)

                            st.write(answer)
                            st.session_state["chat_history"].append({"role": "assistant", "content": answer})

                        except Exception as e:
                            st.error(f"Chat error: {e}")
        else:
            st.info("Run a search first to see papers you can chat with.")

