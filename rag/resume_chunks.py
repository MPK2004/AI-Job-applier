"""
Resume chunking and context extraction.

Parses the LaTeX resume template and extracts meaningful sections
that can be used for embedding and RAG context retrieval.
"""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from utils.logger import get_logger

logger = get_logger(__name__)

RESUME_TEMPLATE = Path(__file__).parent.parent / "resume_templates" / "base_template.tex"


@dataclass
class ResumeChunk:
    """A meaningful section extracted from the resume."""

    section: str  # e.g., "summary", "experience", "projects", "skills"
    title: str  # human-readable title
    content: str  # cleaned text content
    raw_latex: str  # original LaTeX source


class ResumeChunker:
    """
    Extracts and chunks resume content for embedding and RAG.

    The chunker reads the LaTeX template, strips LaTeX commands,
    and produces clean text chunks for each resume section.
    """

    def __init__(self, template_path: Optional[Path] = None):
        self.template_path = template_path or RESUME_TEMPLATE
        self._chunks: Optional[List[ResumeChunk]] = None

    def _strip_latex(self, text: str) -> str:
        """Remove LaTeX commands and formatting, leaving plain text."""
        # Remove common LaTeX commands
        text = re.sub(r"\\textbf\{([^}]*)\}", r"\1", text)
        text = re.sub(r"\\textit\{([^}]*)\}", r"\1", text)
        text = re.sub(r"\\href\{[^}]*\}\{([^}]*)\}", r"\1", text)
        text = re.sub(r"\\small\s*", "", text)
        text = re.sub(r"\\vspace\{[^}]*\}", "", text)
        text = re.sub(r"\\hfill", " ", text)
        text = re.sub(r"\\item\s*", "- ", text)
        text = re.sub(r"\\resumeSubheading\{([^}]*)\}\{([^}]*)\}", r"\1 \2", text)

        # Remove LaTeX environments
        text = re.sub(r"\\begin\{[^}]*\}(\[[^\]]*\])?", "", text)
        text = re.sub(r"\\end\{[^}]*\}", "", text)

        # Remove remaining single commands
        text = re.sub(r"\\[a-zA-Z]+\*?\{([^}]*)\}", r"\1", text)
        text = re.sub(r"\\[a-zA-Z]+\*?", "", text)

        # Remove LaTeX special characters
        text = text.replace("\\&", "&")
        text = text.replace("\\%", "%")
        text = text.replace("\\$", "$")
        text = text.replace("~", " ")
        text = text.replace("--", "-")

        # Clean up whitespace
        text = re.sub(r"\s+", " ", text)
        text = "\n".join(line.strip() for line in text.split("\n") if line.strip())

        return text.strip()

    def _extract_section(self, latex: str, section_name: str) -> Optional[str]:
        """Extract a section from LaTeX source by section name."""
        # Match \section{Name} ... until next \section or \end{document}
        pattern = rf"\\section\{{{section_name}\}}(.*?)(?=\\section\{{|\\end\{{document\}})"
        match = re.search(pattern, latex, re.DOTALL | re.IGNORECASE)
        if match:
            return match.group(1).strip()
        return None

    def load_and_chunk(self) -> List[ResumeChunk]:
        """
        Load the resume template and extract chunks.

        Returns cached chunks on subsequent calls.
        """
        if self._chunks is not None:
            return self._chunks

        if not self.template_path.exists():
            logger.warning("Resume template not found: %s", self.template_path)
            return []

        with open(self.template_path, "r") as f:
            latex = f.read()

        chunks = []

        # Extract heading/contact info
        heading_match = re.search(
            r"\\begin\{tabular\*\}.*?\\end\{tabular\*\}", latex, re.DOTALL
        )
        if heading_match:
            clean = self._strip_latex(heading_match.group())
            chunks.append(
                ResumeChunk(
                    section="contact",
                    title="Contact Information",
                    content=clean,
                    raw_latex=heading_match.group(),
                )
            )

        # Extract named sections
        section_map = {
            "Summary": "summary",
            "Education": "education",
            "Experience": "experience",
            "Projects": "projects",
            "Technical Skills": "skills",
        }

        for section_title, section_key in section_map.items():
            raw = self._extract_section(latex, section_title)
            if raw:
                clean = self._strip_latex(raw)
                chunks.append(
                    ResumeChunk(
                        section=section_key,
                        title=section_title,
                        content=clean,
                        raw_latex=raw,
                    )
                )

        self._chunks = chunks
        logger.info("Extracted %d resume chunks", len(chunks))
        return chunks

    def get_full_text(self) -> str:
        """Get the entire resume as clean plain text."""
        chunks = self.load_and_chunk()
        return "\n\n".join(f"[{c.title}]\n{c.content}" for c in chunks)

    def get_section(self, section: str) -> Optional[str]:
        """Get a specific section's clean text."""
        chunks = self.load_and_chunk()
        for chunk in chunks:
            if chunk.section == section:
                return chunk.content
        return None

    def get_experience_context(self) -> str:
        """
        Get combined experience + projects + skills for RAG context.

        This is the most useful context for job compatibility scoring
        and cover letter generation.
        """
        chunks = self.load_and_chunk()
        relevant = [c for c in chunks if c.section in ("experience", "projects", "skills", "summary")]
        return "\n\n".join(f"[{c.title}]\n{c.content}" for c in relevant)
