"""Helper functions for the AI Cognitive Partner V2 Streamlit app."""

import re
import logging

logger = logging.getLogger(__name__)


def create_interactive_citations(response_text: str, sources_used: list) -> str:
    citation_map = {}
    for source in sources_used:
        ref = source.get("reference", "")
        if ref:
            match = re.search(r"\[(\d+)\]", ref)
            if match:
                num = match.group(1)
                citation_map[num] = source

    def replace_citation(match):
        full_match = match.group(0)
        num = match.group(1)
        if num in citation_map:
            source = citation_map[num]
            chunk_content = source.get("content") or source.get("excerpt") or "Content not available"
            source_info = f"Source: {source.get('source_file', 'Unknown')}"
            location = source.get("location")
            if location:
                source_info += f" | {location}"
            elif source.get("page_number"):
                source_info += f", Page: {source['page_number']}"
            if source.get("timestamp") and not location:
                source_info += f", Time: {source['timestamp']}"

            chunk_content_escaped = (
                chunk_content.replace("<", "&lt;").replace(">", "&gt;")
                .replace("\n", "<br>").replace('"', "&quot;")
            )
            source_info_escaped = (
                source_info.replace("<", "&lt;").replace(">", "&gt;")
                .replace('"', "&quot;")
            )
            return f'''<span class="citation-number">{num}<div class="citation-tooltip"><div class="tooltip-source">{source_info_escaped}</div><div class="tooltip-content">{chunk_content_escaped}</div></div></span>'''
        return full_match

    return re.sub(r"\[(\d+)\]", replace_citation, response_text)