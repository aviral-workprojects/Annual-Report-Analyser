import pandas as pd
import plotly.express as px
import re


class VisualizationAgent:
    def __init__(self):
        self.name = "Visualization Agent"

    # 1. KPI-based charts (old behavior preserved)
    def revenue_net_chart(self, kpis: dict):
        data = {k: v for k, v in kpis.items() if isinstance(v, (int, float))}
        if not data:
            return self._fallback_numeric_chart(
                title="Revenue / Profit / Loss Overview (Fallback)",
                text_blob=" ".join(map(str, kpis.values())),
            )

        df = pd.DataFrame(list(data.items()), columns=["Metric", "Value"])
        fig = px.bar(
            df,
            x="Metric",
            y="Value",
            text="Value",
            title="Key Financial Metrics",
            color="Value",
            color_continuous_scale=px.colors.sequential.Viridis,
        )
        fig.update_traces(textposition="outside")
        return fig

    def profit_margin_chart(self, kpis: dict):
        margin_data = {
            k: v
            for k, v in kpis.items()
            if ("margin" in k.lower() or "profit" in k.lower()) and isinstance(v, (int, float))
        }
        if not margin_data:
            return self._fallback_numeric_chart(
                title="Profitability Indicators (Fallback)",
                text_blob=" ".join(map(str, kpis.values())),
            )

        df = pd.DataFrame(list(margin_data.items()), columns=["Metric", "Value"])
        fig = px.pie(
            df,
            names="Metric",
            values="Value",
            title="Profitability Distribution",
        )
        return fig

    # 2. New charts: Segment & Geography
    def segment_revenue_chart(self, fin_tables: dict):
        seg = fin_tables.get("segment_breakdown") or []
        if not seg:
            return None
        df = pd.DataFrame(seg)
        if not {"metric", "value", "period"}.issubset(df.columns):
            return None

        if "type" in df.columns:
            df_rev = df[df["type"].str.lower() == "revenue"]
        else:
            df_rev = df
        if df_rev.empty:
            df_rev = df

        fig = px.bar(
            df_rev,
            x="metric",
            y="value",
            color="period",
            barmode="group",
            text="value",
            title="Segment Revenue by Year",
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(xaxis_title="Segment", yaxis_title="Revenue")
        return fig

    def segment_margin_chart(self, fin_tables: dict):
        seg = fin_tables.get("segment_breakdown") or []
        if not seg:
            return None
        df = pd.DataFrame(seg)
        if not {"metric", "value", "period"}.issubset(df.columns):
            return None
        if "type" in df.columns:
            df_m = df[df["type"].str.lower().isin(["margin", "operating_margin", "margin_%"])]
        else:
            df_m = df[(df["value"] >= 0) & (df["value"] <= 100)]

        if df_m.empty:
            return None

        fig = px.bar(
            df_m,
            x="metric",
            y="value",
            color="period",
            barmode="group",
            text="value",
            title="Segment Operating Margin (%)",
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(xaxis_title="Segment", yaxis_title="Margin (%)")
        return fig

    def geography_revenue_chart(self, fin_tables: dict):
        geo = fin_tables.get("geography_breakdown") or []
        if not geo:
            return None
        df = pd.DataFrame(geo)
        if not {"category", "value", "period"}.issubset(df.columns):
            return None

        fig = px.bar(
            df,
            x="category",
            y="value",
            color="period",
            barmode="group",
            text="value",
            title="Revenue by Geography",
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(xaxis_title="Region", yaxis_title="Revenue")
        return fig

    def income_statement_yoy_chart(self, fin_tables: dict):
        inc = fin_tables.get("income_statement") or []
        if not inc:
            return None
        df = pd.DataFrame(inc)
        if not {"metric", "value", "period"}.issubset(df.columns):
            return None

        keep = ["Total Income", "Total Expenditure", "Profit before tax", "Profit after tax", "EPS"]
        df_key = df[df["metric"].isin(keep)]
        if df_key.empty:
            df_key = df

        fig = px.bar(
            df_key,
            x="metric",
            y="value",
            color="period",
            barmode="group",
            text="value",
            title="Key Income Statement Items by Year",
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(xaxis_title="Item", yaxis_title="Value")
        return fig

    # 3. Fallback numeric chart
    def _fallback_numeric_chart(self, title: str, text_blob: str):
        numbers = [int(n.replace(",", "")) for n in re.findall(r"\b\d[\d,]*\b", text_blob)]
        if not numbers:
            return px.bar(
                x=["No Data"],
                y=[0],
                title="No Numeric Financial Data Found",
            )
        df = pd.DataFrame({"Index": range(1, len(numbers) + 1), "Value": numbers})
        fig = px.bar(
            df,
            x="Index",
            y="Value",
            text="Value",
            title=title,
        )
        fig.update_traces(textposition="outside")
        return fig
