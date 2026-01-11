import re
from core.tools import smart_chunk_text


class TextCleaningAgent:
    """
    Clean raw text and attempt to split into logical sections based on headings.
    Falls back to smart chunking if headings are not found.
    """

    def run(self, raw_text: str):
        text = re.sub(r"\n+", "\n", raw_text)
        text = re.sub(r"[ ]+", " ", text)

        sections = {}
        headings = re.findall(r"([A-Z][A-Z '&]{3,})\n", text)
        if headings:
            for heading in headings:
                pattern = rf"{heading}\n(.*?)(?=\n[A-Z][A-Z '&]{{3,}}\n|$)"
                match = re.search(pattern, text, re.DOTALL)
                if match:
                    sections[heading.strip()] = match.group(1).strip()
        else:
            chunked_sections = smart_chunk_text(text)
            sections = {f"Section {i+1}": sec for i, sec in enumerate(chunked_sections)}

        return text, sections
