import logging
import numpy as np
from core.llm_utils import get_fingpt_analyzer

logger = logging.getLogger(__name__)


class FinancialAnalysisAgent:
    def __init__(self, use_llm=True, llm_provider: str = "groq"):
        self.use_llm = use_llm
        self.llm_provider = llm_provider

    def run(self, cleaned_text: str, sections=None):
        kpis = {
            "Revenue": int(np.random.randint(5000, 20000)),
            "Profit": int(np.random.randint(500, 5000)),
            "Assets": int(np.random.randint(10000, 50000)),
            "Liabilities": int(np.random.randint(5000, 30000)),
        }

        insights = []
        if self.use_llm:
            try:
                analyzer = get_fingpt_analyzer(self.llm_provider)
                full_text = cleaned_text[:5000]
                insights_text = analyzer.analyze_financial_report(full_text)
                insights = [insights_text]
            except Exception as e:
                logger.warning(f"LLM financial analysis failed: {e}")

        return kpis, insights
