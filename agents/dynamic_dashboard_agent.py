import streamlit as st
import pandas as pd
import plotly.express as px
import re
from collections import Counter

from agents.visualization_agent import VisualizationAgent

STOPWORDS = {
    "the", "and", "of", "to", "a", "in", "for", "on", "with", "is", "as", "by",
    "an", "or", "at", "this", "that", "are", "from", "be", "it", "its", "which",
}


def generate_dynamic_dashboard(processed_data):
    """
    Render dynamic dashboard in Streamlit:
    - If KPIs & fin_tables available: show multiple interactive charts.
    - Else: fallback numeric & word frequency charts.
    processed_data expected keys:
      - 'kpis': dict
      - 'text': str
      - 'fin_tables': dict (optional)
    """
    kpis = processed_data.get("kpis", {})
    text = processed_data.get("text", "")
    fin_tables = processed_data.get("fin_tables", {}) or {}

    vis = VisualizationAgent()

    if kpis:
        st.subheader("Interactive Metric Explorer")

        df_kpi = pd.DataFrame(
            [{"Metric": k, "Value": v} for k, v in kpis.items() if isinstance(v, (int, float))]
        )
        if not df_kpi.empty:
            metrics = df_kpi["Metric"].tolist()
            selected = st.multiselect(
                "Select metrics to visualize",
                metrics,
                default=metrics[: min(5, len(metrics))],
            )
            filtered = df_kpi[df_kpi["Metric"].isin(selected)]

            if not filtered.empty:
                fig = px.bar(
                    filtered,
                    x="Metric",
                    y="Value",
                    text="Value",
                    title="Selected KPIs",
                )
                fig.update_traces(textposition="outside")
                st.plotly_chart(fig, use_container_width=True, key="dynamic_kpi_bar")
                st.dataframe(filtered, use_container_width=True)

        st.markdown("---")

        seg_rev_fig = vis.segment_revenue_chart(fin_tables)
        seg_margin_fig = vis.segment_margin_chart(fin_tables)
        geo_fig = vis.geography_revenue_chart(fin_tables)
        inc_fig = vis.income_statement_yoy_chart(fin_tables)

        if any([seg_rev_fig, seg_margin_fig, geo_fig, inc_fig]):
            st.subheader("Segment & Geography Analysis")
            cols = st.columns(2)
            if seg_rev_fig:
                with cols[0]:
                    st.plotly_chart(seg_rev_fig, use_container_width=True, key="dynamic_segment_rev")
            if seg_margin_fig:
                with cols[1]:
                    st.plotly_chart(seg_margin_fig, use_container_width=True, key="dynamic_segment_margin")

            cols2 = st.columns(2)
            if geo_fig:
                with cols2[0]:
                    st.plotly_chart(geo_fig, use_container_width=True, key="dynamic_geo_rev")
            if inc_fig:
                with cols2[1]:
                    st.plotly_chart(inc_fig, use_container_width=True, key="dynamic_income_stmt")

        else:
            st.info("No segment or geography tables detected in this report.")
    else:
        st.warning("No KPIs found. Using fallback charts.")

    st.markdown("---")
    st.subheader("Fallback Numeric & Text Analysis")

    numbers = [int(n.replace(",", "")) for n in re.findall(r"\b\d[\d,]*\b", text)]
    if numbers:
        df_nums = pd.DataFrame({"Values": numbers, "Index": range(1, len(numbers) + 1)})
        fig_bar = px.bar(
            df_nums,
            x="Index",
            y="Values",
            text="Values",
            title="Numeric Values (Fallback)",
        )
        fig_bar.update_traces(textposition="outside")
        st.plotly_chart(fig_bar, use_container_width=True, key="dynamic_fallback_bar")

    words = [w.lower() for w in re.findall(r"\b\w+\b", text) if w.lower() not in STOPWORDS]
    if words:
        word_counts = Counter(words).most_common(10)
        df_words = pd.DataFrame(word_counts, columns=["Word", "Count"])
        fig_words = px.bar(
            df_words,
            x="Word",
            y="Count",
            text="Count",
            title="Top Words (Fallback)",
        )
        fig_words.update_traces(textposition="outside")
        st.plotly_chart(fig_words, use_container_width=True, key="dynamic_fallback_words")

    return True
