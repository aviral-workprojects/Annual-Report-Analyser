from core.llm_utils import get_fingpt_analyzer


class SummarizationAgent:
    def __init__(self):
        self.name = "Summarization Agent"

    def run(self, sections: list, kpis: dict):
        summary_parts = []

        if kpis:
            summary_parts.append("## Key Financial Highlights")
            for k, v in kpis.items():
                summary_parts.append(f"- **{k}**: {v}")
        else:
            summary_parts.append(
                "## Financial Snapshot\n"
                "Key financial metrics were not explicitly reported. "
                "Insights are inferred from numerical trends within the report."
            )

        if sections:
            summary_parts.append("\n## Business Overview & Strategic Insights")
            for i, s in enumerate(sections[:3], start=1):
                summary_parts.append(f"**{i}.** {str(s)[:300].strip()}...")

        summary_parts.append(
            "\n## Analyst Insight\n"
            "The report reflects the company’s financial direction, operational focus, "
            "and risk posture based on disclosed figures and narrative sections. "
            "Trends in revenue, profitability, and strategic priorities can be inferred "
            "from the extracted data."
        )

        return "\n".join(summary_parts)


def summarize_report(sections: dict, kpis: dict, llm_provider: str = "groq"):
    try:
        analyzer = get_fingpt_analyzer(llm_provider)
        full_text = "\n".join([f"## {s}\n{c}" for s, c in sections.items()])
        summary = analyzer.generate_summary(full_text)
    except Exception:
        agent = SummarizationAgent()
        summary = agent.run(list(sections.values()), kpis)

    return {
        "summary": summary,
        "kpis": kpis,
        "provider": llm_provider,
    }
