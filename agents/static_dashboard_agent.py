class StaticDashboardAgent:
    """
    Lightweight static dashboard info provider.
    The real layout and charts are built in streamlit_app.py using
    pipeline.get_dashboard_data() and the flags returned here.
    """

    def generate(self, text: str):
        return {
            "text_length": len(text),
            "sections_detected": text.lower().count("revenue"),
            "note": "Static dashboard generated",
        }
