import os
os.environ["STREAMLIT_SERVER_FILE_WATCHER_TYPE"] = "none"  # still good to keep

# --- Torch watcher workaround ---
try:
    import torch

    class _DummyPath:
        _path = []
    # If torch.classes exists, replace __path__ to stop Streamlit's watcher from touching it
    if hasattr(torch, "classes"):
        torch.classes.__path__ = _DummyPath()
except Exception:
    pass
# --------------------------------

import sys
import streamlit as st
import pandas as pd
import plotly.express as px
from dotenv import load_dotenv

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "."))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from core.agent_pipeline import AnnualReportPipeline

ENV_PATH = os.path.join(PROJECT_ROOT, "api_key.env")
if os.path.exists(ENV_PATH):
    load_dotenv(ENV_PATH)

st.set_page_config(
    page_title="Annual Report Analyzer - FinGPT",
    layout="wide",
)

st.title("Annual Report Analyzer - FinGPT")
st.markdown(
    """
End‑to‑end financial report analysis with:
- **Groq (llama‑3.1‑8b‑instant)** for fast cloud reasoning.
- **FinGPT (HF model)** for finance‑specialized tasks.
- **Hugging Face local endpoint** if you host your own model.
"""
)

# -------------------------
# Sidebar configuration
# -------------------------

with st.sidebar:
    st.header("Configuration")

    llm_provider_ui = st.radio(
        "Select LLM Provider:",
        ["Groq (Cloud, Fast)", "Hugging Face (Local Endpoint)", "FinGPT (HF Model)"],
        index=0,
    )

    if "Groq" in llm_provider_ui:
        selected_provider = "groq"
    elif "FinGPT" in llm_provider_ui:
        selected_provider = "fingpt"
    else:
        selected_provider = "huggingface"

    enable_ai = st.checkbox("Enable AI Enhancements (LLM)", value=True)
    debug_mode = st.checkbox("Debug Mode", value=False)

    st.markdown("---")
    st.markdown(
        "1. Upload an annual report PDF.\n"
        "2. Click **Process Document**.\n"
        "3. Explore summary, KPIs, Q&A, and dashboards."
    )

if "pipeline" not in st.session_state:
    st.session_state.pipeline = None
if "last_filename" not in st.session_state:
    st.session_state.last_filename = None

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    [
        "Upload & Process",
        "Summary & KPIs",
        "Ask Question",
        "Visualizations",
        "Static Dashboard",
        "Dynamic Dashboard",
    ]
)

# -------------------------
# TAB 1: Upload & Process
# -------------------------

with tab1:
    st.header("Upload & Process Document")

    uploaded_file = st.file_uploader("Upload PDF file", type="pdf")
    process_btn = st.button("Process Document", type="primary")

    if uploaded_file and process_btn:
        with st.spinner("Processing PDF..."):
            try:
                tmp_dir = os.path.join(PROJECT_ROOT, "tmp")
                os.makedirs(tmp_dir, exist_ok=True)
                pdf_path = os.path.join(tmp_dir, uploaded_file.name)
                with open(pdf_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())

                pipeline = AnnualReportPipeline(
                    pdf_path=pdf_path,
                    use_llm=enable_ai,
                    llm_provider=selected_provider,
                )
                pipeline.ingest()
                st.session_state.pipeline = pipeline
                st.session_state.last_filename = uploaded_file.name

                st.success("Processing complete.")
            except Exception as e:
                st.error(f"Processing failed: {e}")
                if debug_mode:
                    st.exception(e)

    if st.session_state.pipeline:
        st.info(
            f"Current document: **{st.session_state.last_filename}**. "
            "Use other tabs to explore analysis."
        )
    else:
        st.warning("Upload a PDF and click **Process Document** to start.")

# -------------------------
# TAB 2: Summary & KPIs
# -------------------------

with tab2:
    st.header("Summary & Key Performance Indicators")

    pipeline = st.session_state.pipeline
    if not pipeline:
        st.warning("No processed report. Please process a PDF first.")
    else:
        kpis = pipeline.get_kpis()
        if kpis:
            kpi_df = pd.DataFrame(
                [{"Metric": k, "Value": v} for k, v in kpis.items()]
            )
            st.subheader("Extracted KPIs")
            st.dataframe(kpi_df, use_container_width=True)

        if enable_ai:
            st.subheader("Executive Summary")
            summary = pipeline.get_summary()
            if summary:
                st.markdown(summary)

            commentary = pipeline.get_performance_commentary()
            if commentary:
                st.subheader("Performance Interpretation")
                st.markdown(commentary)
        else:
            st.info("Enable AI Enhancements to view the LLM summary.")

# -------------------------
# TAB 3: Q&A
# -------------------------

with tab3:
    st.header("Ask Questions About the Report")

    pipeline = st.session_state.pipeline
    if not pipeline:
        st.warning("No processed report. Please process a PDF first.")
    else:
        with st.form("qa_form"):
            question = st.text_input("Enter your question")
            submitted = st.form_submit_button("Get Answer")

        if submitted and question:
            q = question.strip()
            # Treat headings like "BOARD'S REPORT" specially
            if q.isupper() or len(q.split()) <= 4:
                question_for_rag = (
                    f"Summarize the section titled '{q}' in this annual report. "
                    "Focus on key points and numeric performance."
                )
            else:
                question_for_rag = q

            with st.spinner("Generating answer..."):
                try:
                    answer = pipeline.answer_query(question_for_rag)
                    st.success(answer)
                except Exception as e:
                    st.error(f"Failed to answer question: {e}")
                    if debug_mode:
                        st.exception(e)

# -------------------------
# TAB 4: Visualizations
# -------------------------

with tab4:
    st.header("Visualizations")

    pipeline = st.session_state.pipeline
    if not pipeline:
        st.warning("No processed report. Please process a PDF first.")
    else:
        kpis = pipeline.get_kpis()
        vis_dict = pipeline.build_visualizations(kpis)

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Key Metrics")
            if vis_dict["revenue_net"]:
                st.plotly_chart(vis_dict["revenue_net"], use_container_width=True)
        with col2:
            st.subheader("Profitability")
            if vis_dict["profit_margin"]:
                st.plotly_chart(vis_dict["profit_margin"], use_container_width=True)

        if vis_dict["segment_revenue"]:
            st.subheader("Segment Revenue")
            st.plotly_chart(vis_dict["segment_revenue"], use_container_width=True)

        if vis_dict["segment_margin"]:
            st.subheader("Segment Margin")
            st.plotly_chart(vis_dict["segment_margin"], use_container_width=True)

        if vis_dict["geo_revenue"]:
            st.subheader("Revenue by Geography")
            st.plotly_chart(vis_dict["geo_revenue"], use_container_width=True)

        if vis_dict["income_stmt"]:
            st.subheader("Income Statement (YoY)")
            st.plotly_chart(vis_dict["income_stmt"], use_container_width=True)

# -------------------------
# TAB 5: Static Dashboard
# -------------------------

with tab5:
    st.header("Static Dashboard")

    pipeline = st.session_state.pipeline
    if not pipeline:
        st.warning("No processed report. Please process a PDF first.")
    else:
        data = pipeline.get_dashboard_data()
        static_info = pipeline.build_static_dashboard()

        c1, c2, c3 = st.columns(3)
        c1.metric(
            "Revenue",
            f"{data.get('Revenue'):,}" if data.get("Revenue") else "N/A",
        )
        c2.metric(
            "Net Income",
            f"{data.get('NetIncome'):,}" if data.get("NetIncome") else "N/A",
        )
        c3.metric(
            "Profit Margin",
            f"{data.get('ProfitMargin') * 100:.2f} %"
            if isinstance(data.get("ProfitMargin"), (int, float))
            else "N/A",
        )

        c4, c5, c6 = st.columns(3)
        c4.metric(
            "Total Assets",
            f"{data.get('Assets'):,}" if data.get("Assets") else "N/A",
        )
        c5.metric(
            "Total Liabilities",
            f"{data.get('Liabilities'):,}" if data.get("Liabilities") else "N/A",
        )
        c6.metric(
            "Equity",
            f"{data.get('Equity'):,}" if data.get("Equity") else "N/A",
        )

        c7, c8 = st.columns(2)
        c7.metric(
            "ROE",
            f"{data.get('ROE') * 100:.2f} %"
            if isinstance(data.get("ROE"), (int, float))
            else "N/A",
        )
        c8.metric(
            "ROA",
            f"{data.get('ROA') * 100:.2f} %"
            if isinstance(data.get("ROA"), (int, float))
            else "N/A",
        )

        flags = static_info.get("flags", [])
        if flags:
            st.subheader("Report Highlights")
            for f in flags:
                st.markdown(f"- {f}")

        st.caption(
            f"Text length: {static_info.get('text_length', 'N/A')} characters | "
            f"Occurrences of the word 'revenue': {static_info.get('sections_detected', 0)}"
        )

# -------------------------
# TAB 6: Dynamic Dashboard
# -------------------------

with tab6:
    st.header("Dynamic Dashboard")

    pipeline = st.session_state.pipeline
    if not pipeline:
        st.warning("No processed report. Please process a PDF first.")
    else:
        processed = {
            "kpis": pipeline.get_kpis(),
            "text": pipeline.get_text(),
            "fin_tables": pipeline.fin_tables,  # NEW: pass tables for segment/geo charts
        }
        pipeline.build_dynamic_dashboard(processed)
