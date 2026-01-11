import logging
from typing import Dict, Any

from .tools import (
    extract_text_from_pdf,
    clean_text,
    smart_chunk_text,
    extract_financial_kpis,
    RAGIndex,
)
from .llm_utils import get_fingpt_analyzer

from agents.pdf_ingestion_agent import PDFIngestionAgent
from agents.text_cleaning_agent import TextCleaningAgent
from agents.financial_analysis_agent import FinancialAnalysisAgent
from agents.summarization_agent import summarize_report
from agents.rag_qa_agent import RAGQAAgent
from agents.static_dashboard_agent import StaticDashboardAgent
from agents.dynamic_dashboard_agent import generate_dynamic_dashboard
from agents.visualization_agent import VisualizationAgent

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


class AnnualReportPipeline:
    def __init__(self, pdf_path: str, use_llm: bool = True, llm_provider: str = "groq"):
        self.pdf_path = pdf_path
        self.use_llm = use_llm
        self.llm_provider = llm_provider.lower()

        self.pdf_agent = PDFIngestionAgent()
        self.clean_agent = TextCleaningAgent()
        self.fin_agent = FinancialAnalysisAgent(use_llm=use_llm, llm_provider=self.llm_provider)
        self.rag_agent = RAGQAAgent()
        self.static_dash_agent = StaticDashboardAgent()
        self.vis_agent = VisualizationAgent()

        self.fingpt = get_fingpt_analyzer(self.llm_provider) if use_llm else None

        self.raw_text: str = ""
        self.cleaned_text: str = ""
        self.sections: Dict[str, str] = {}
        self.regex_kpis: Dict[str, Any] = {}
        self.agent_kpis: Dict[str, Any] = {}
        self.llm_kpis: Dict[str, Any] = {}
        self.fin_tables: Dict[str, Any] = {}
        self.summary: str = ""
        self.performance_commentary: str = ""
        self.rag_index = RAGIndex()

    def ingest(self) -> None:
        # 1. PDF ingestion
        try:
            self.raw_text = self.pdf_agent.run(self.pdf_path)
        except Exception:
            logger.warning("PDFIngestionAgent failed, using core.tools.extract_text_from_pdf")
            self.raw_text = extract_text_from_pdf(self.pdf_path)

        # 2. Cleaning + sections
        try:
            cleaned, sections = self.clean_agent.run(self.raw_text)
            self.cleaned_text = clean_text(cleaned)
            self.sections = {h: f"{h}\n\n{t}" for h, t in sections.items()}
        except Exception:
            logger.warning("TextCleaningAgent failed, using simple cleaning + chunking")
            self.cleaned_text = clean_text(self.raw_text)
            chunks = smart_chunk_text(self.cleaned_text)
            self.sections = {f"Section {i+1}": c for i, c in enumerate(chunks)}

        # 3. Regex KPIs
        self.regex_kpis = extract_financial_kpis(self.cleaned_text)

        # 4. FinancialAnalysisAgent KPIs
        try:
            agent_kpis, _insights = self.fin_agent.run(self.cleaned_text, sections=self.sections)
        except Exception as e:
            logger.warning(f"FinancialAnalysisAgent failed: {e}")
            agent_kpis = {}
        self.agent_kpis = agent_kpis

        # 5. LLM-based summary, KPIs, tables, interpretation
        self.llm_kpis = {}
        self.fin_tables = {}
        self.summary = ""
        self.performance_commentary = ""

        if self.use_llm and self.fingpt:
            self.summary = self.fingpt.generate_summary(self.cleaned_text)
            self.llm_kpis = self.fingpt.extract_financial_metrics(self.cleaned_text)
            self.fin_tables = self.fingpt.extract_financial_tables(self.cleaned_text)

            ratios = self._compute_ratios_from_tables()
            self.llm_kpis.update(ratios)

            combined = self.get_kpis()
            self.performance_commentary = self.fingpt.interpret_performance(combined)

        # 6. Build RAG index over sections (heading + text)
        section_texts = list(self.sections.values())
        if not section_texts:
            section_texts = smart_chunk_text(self.cleaned_text)
        self.rag_index.build(section_texts)

    def _compute_ratios_from_tables(self) -> Dict[str, Any]:
        if not self.fin_tables:
            return {}
        income = self.fin_tables.get("income_statement") or []
        balance = self.fin_tables.get("balance_sheet") or []
        if not income or not balance:
            return {}
        try:
            latest_inc = sorted(income, key=lambda x: x.get("period", ""))[-1]
            latest_bal = sorted(balance, key=lambda x: x.get("period", ""))[-1]
        except Exception:
            return {}
        rev = latest_inc.get("Total Income") or latest_inc.get("Revenue")
        pat = latest_inc.get("Profit after tax") or latest_inc.get("Net Profit")
        assets = latest_bal.get("Total Assets")
        equity = latest_bal.get("Equity")
        ratios: Dict[str, Any] = {}
        try:
            if rev and pat:
                ratios["ProfitMargin"] = float(pat) / float(rev)
            if assets and pat:
                ratios["ROA"] = float(pat) / float(assets)
            if equity and pat:
                ratios["ROE"] = float(pat) / float(equity)
        except Exception:
            pass
        return ratios

    def answer_query(self, query: str) -> str:
        if self.rag_index.index is None:
            raise RuntimeError("Pipeline not ingested. Call ingest() first.")
        llm = self.fingpt.llm if (self.fingpt and self.use_llm) else None
        return self.rag_agent.answer(
            query=query,
            index=self.rag_index.index,
            documents=self.rag_index.documents,
            llm=llm,
        )

    def get_kpis(self) -> Dict[str, Any]:
        merged: Dict[str, Any] = {}
        merged.update(self.regex_kpis)
        merged.update(self.agent_kpis)
        merged.update(self.llm_kpis)
        return merged

    def get_summary(self) -> str:
        if self.summary:
            return self.summary
        try:
            summary_obj = summarize_report(self.sections, self.get_kpis(), llm_provider=self.llm_provider)
            return summary_obj.get("summary", "")
        except Exception:
            return ""

    def get_performance_commentary(self) -> str:
        return self.performance_commentary

    def get_text(self) -> str:
        return self.cleaned_text or self.raw_text

    def get_dashboard_data(self) -> Dict[str, Any]:
        kpis = self.get_kpis()
        return {
            "Revenue": kpis.get("Revenue"),
            "NetIncome": kpis.get("NetIncome") or kpis.get("Profit"),
            "Assets": kpis.get("TotalAssets") or kpis.get("Assets"),
            "Liabilities": kpis.get("TotalLiabilities") or kpis.get("Liabilities"),
            "Equity": kpis.get("Equity"),
            "ROE": kpis.get("ROE"),
            "ROA": kpis.get("ROA"),
            "ProfitMargin": kpis.get("ProfitMargin"),
        }

    def build_static_dashboard(self):
        flags = []
        text = self.get_text().lower()
        if "corporate governance report" in text:
            flags.append("Includes Corporate Governance Report")
        if "integrated annual report" in text:
            flags.append("Includes Integrated Report")
        if "esg" in text or "sustainability" in text:
            flags.append("Includes ESG/Sustainability disclosures")
        base = self.static_dash_agent.generate(self.cleaned_text)
        base["flags"] = flags
        return base

    def build_visualizations(self, kpis: Dict[str, Any]):
        return {
            "revenue_net": self.vis_agent.revenue_net_chart(kpis),
            "profit_margin": self.vis_agent.profit_margin_chart(kpis),
            "segment_revenue": self.vis_agent.segment_revenue_chart(self.fin_tables),
            "segment_margin": self.vis_agent.segment_margin_chart(self.fin_tables),
            "geo_revenue": self.vis_agent.geography_revenue_chart(self.fin_tables),
            "income_stmt": self.vis_agent.income_statement_yoy_chart(self.fin_tables),
        }

    def build_dynamic_dashboard(self, processed_data: Dict[str, Any]):
        return generate_dynamic_dashboard(processed_data)
