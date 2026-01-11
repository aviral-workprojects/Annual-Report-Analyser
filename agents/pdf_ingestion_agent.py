import tempfile
from core.tools import extract_text_from_pdf


class PDFIngestionAgent:
    def __init__(self):
        self.name = "PDF Ingestion Agent"

    def run(self, pdf_input):
        pdf_path = self._resolve_pdf_path(pdf_input)
        text = extract_text_from_pdf(pdf_path)
        return text

    def _resolve_pdf_path(self, pdf_input):
        if hasattr(pdf_input, "read") and not isinstance(pdf_input, str):
            return self._save_temp_pdf(pdf_input.read())
        if isinstance(pdf_input, str):
            return pdf_input
        raise TypeError("Unsupported PDF input type")

    def _save_temp_pdf(self, binary_data):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(binary_data)
            return tmp.name
