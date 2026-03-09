"""
Resume Generator -- Creates tailored LaTeX resumes for each job.

Strategy:
    1. Read the base LaTeX template
    2. Use the compatibility scorer's matched/missing skills
    3. Ask Ollama to rewrite the Summary section to emphasize relevant skills
    4. If Ollama is unavailable, use keyword-based template modification
    5. Compile to PDF (if pdflatex is available)
    6. Check Qdrant for similar resumes to reuse (skip regeneration)
"""

import hashlib
import re
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple

from ai.ollama_client import OllamaClient
from ai.compatibility_scorer import CompatibilityResult
from rag.embeddings import EmbeddingEngine
from rag.resume_chunks import ResumeChunker
from rag.vector_store import VectorStore
from utils.logger import get_logger

logger = get_logger(__name__)

TEMPLATE_DIR = Path(__file__).parent.parent / "resume_templates"
STORAGE_DIR = Path(__file__).parent.parent / "storage" / "resumes"
BASE_TEMPLATE = TEMPLATE_DIR / "base_template.tex"

# Qdrant collection for resume embeddings (for reuse)
RESUME_COLLECTION = "resume_embeddings"


class ResumeGenerator:
    """
    Generates tailored resumes by modifying the base LaTeX template.

    The Summary section is rewritten using Ollama to emphasize
    skills that match the target job. If Ollama is unavailable,
    a keyword-based approach is used instead.
    """

    def __init__(self):
        self._ollama = OllamaClient()
        self._embedding_engine = EmbeddingEngine()
        self._chunker = ResumeChunker()
        self._reuse_store = None
        STORAGE_DIR.mkdir(parents=True, exist_ok=True)

    def _get_reuse_store(self) -> VectorStore:
        """Lazy-load the resume reuse vector store."""
        if self._reuse_store is None:
            self._reuse_store = VectorStore(collection_name=RESUME_COLLECTION)
        return self._reuse_store

    def _generate_filename(self, company: str, title: str) -> str:
        """Generate a descriptive filename for the resume."""
        clean_company = re.sub(r"[^a-zA-Z0-9]", "_", company.lower())[:20]
        clean_title = re.sub(r"[^a-zA-Z0-9]", "_", title.lower())[:30]
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"resume_{clean_company}_{clean_title}_{timestamp}"

    async def _check_reuse(
        self, job_title: str, job_description: str, threshold: float = 0.92
    ) -> Optional[str]:
        """
        Check if a similar resume already exists via embedding search.

        If a resume was generated for a very similar job (cosine > threshold),
        reuse it instead of generating a new one.

        Returns the path to the existing resume, or None.
        """
        try:
            store = self._get_reuse_store()
            if store.size == 0:
                return None

            job_text = f"{job_title}. {job_description[:1000]}"
            query_emb = self._embedding_engine.embed_text(job_text)
            results = store.search(query_emb, top_k=1)

            if results and results[0][1] >= threshold:
                existing_path = results[0][0].get("resume_path")
                if existing_path and Path(existing_path).exists():
                    logger.info(
                        "Reusing existing resume (similarity: %.3f): %s",
                        results[0][1],
                        existing_path,
                    )
                    return existing_path

        except Exception as e:
            logger.warning("Resume reuse check failed: %s", e)

        return None

    def _modify_summary_keywords(
        self, latex: str, matched_skills: list, job_title: str
    ) -> str:
        """
        Fallback: Modify the resume summary using keyword injection.

        Used when Ollama is not available.
        """
        # Find the Summary section
        summary_pattern = r"(\\section\{Summary\}\s*\n)(.*?)(\n\s*\\vspace)"
        match = re.search(summary_pattern, latex, re.DOTALL)

        if not match:
            logger.warning("Could not find Summary section in template")
            return latex

        original_summary = match.group(2)

        # Bold the matched skills in the summary if they appear
        modified_summary = original_summary
        for skill in matched_skills:
            # Case-insensitive replacement, add bold if not already bold
            pattern = re.compile(re.escape(skill), re.IGNORECASE)
            if pattern.search(modified_summary):
                # Already mentioned -- make sure it's bold
                modified_summary = pattern.sub(
                    f"\\\\textbf{{{skill}}}", modified_summary
                )

        return latex.replace(original_summary, modified_summary)

    async def _modify_summary_llm(
        self, latex: str, job_title: str, company: str,
        matched_skills: list, missing_skills: list,
    ) -> str:
        """
        Modify the resume summary using Ollama LLM.

        The LLM rewrites ONLY the summary paragraph to emphasize
        skills relevant to the target job.
        """
        # Extract current summary
        summary_pattern = r"\\section\{Summary\}\s*\n(.*?)(?=\n\s*\\vspace)"
        match = re.search(summary_pattern, latex, re.DOTALL)
        if not match:
            return latex

        current_summary = match.group(1).strip()

        system_prompt = (
            "You are a resume optimization expert. You modify resume summaries "
            "to better match specific job postings. Rules:\n"
            "1. Keep the same LaTeX formatting (\\textbf{} for bold)\n"
            "2. Keep it to 2-3 sentences maximum\n"
            "3. Emphasize the matched skills naturally\n"
            "4. Do NOT invent skills or experience the candidate doesn't have\n"
            "5. Do NOT include any explanation -- output ONLY the summary text\n"
            "6. Maintain a professional, concise tone"
        )

        prompt = (
            f"Target job: {job_title} at {company}\n\n"
            f"Matched skills (candidate has these): {', '.join(matched_skills)}\n"
            f"Missing skills (candidate lacks): {', '.join(missing_skills)}\n\n"
            f"Current resume summary (LaTeX):\n{current_summary}\n\n"
            f"Rewrite the summary to emphasize the matched skills for this "
            f"specific role. Keep LaTeX formatting. Output ONLY the new summary:"
        )

        new_summary = await self._ollama.generate(
            prompt=prompt,
            system=system_prompt,
            temperature=0.5,
            max_tokens=300,
        )

        if not new_summary:
            return latex

        # Clean any markdown artifacts the LLM might add
        new_summary = new_summary.strip().strip("`").strip()
        if new_summary.startswith("```"):
            new_summary = re.sub(r"```\w*\n?", "", new_summary).strip()

        # Replace the summary in the LaTeX template
        return re.sub(
            r"(\\section\{Summary\}\s*\n).*?(?=\n\s*\\vspace)",
            f"\\1{new_summary}",
            latex,
            flags=re.DOTALL,
        )

    def _compile_to_pdf(self, tex_path: Path) -> Optional[Path]:
        """
        Compile LaTeX to PDF using pdflatex.

        Returns the PDF path, or None if compilation fails.
        """
        if not shutil.which("pdflatex"):
            logger.info("pdflatex not found -- skipping PDF compilation")
            return None

        try:
            result = subprocess.run(
                [
                    "pdflatex",
                    "-interaction=nonstopmode",
                    "-output-directory",
                    str(tex_path.parent),
                    str(tex_path),
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            pdf_path = tex_path.with_suffix(".pdf")
            if pdf_path.exists():
                logger.info("Compiled PDF: %s", pdf_path)
                return pdf_path
            else:
                logger.warning("pdflatex ran but no PDF produced")
                logger.debug("pdflatex stderr: %s", result.stderr[:500])
                return None
        except subprocess.TimeoutExpired:
            logger.warning("pdflatex timed out (30s)")
            return None
        except Exception as e:
            logger.warning("PDF compilation failed: %s", e)
            return None

    async def generate(
        self,
        company: str,
        title: str,
        description: str,
        score_result: Optional[CompatibilityResult] = None,
    ) -> Tuple[str, Optional[str]]:
        """
        Generate a tailored resume for a specific job.

        Args:
            company: Company name.
            title: Job title.
            description: Job description.
            score_result: Optional pre-computed compatibility result.

        Returns:
            Tuple of (tex_path, pdf_path). pdf_path may be None.
        """
        # Check for resume reuse first
        existing = await self._check_reuse(title, description)
        if existing:
            pdf = Path(existing).with_suffix(".pdf")
            return existing, str(pdf) if pdf.exists() else None

        # Read the base template
        if not BASE_TEMPLATE.exists():
            logger.error("Base template not found: %s", BASE_TEMPLATE)
            return "", None

        with open(BASE_TEMPLATE, "r") as f:
            latex = f.read()

        # Get matched/missing skills
        matched = score_result.matched_skills if score_result else []
        missing = score_result.missing_skills if score_result else []

        # Modify the summary section
        if await self._ollama.is_available():
            logger.info("Using LLM to tailor resume for: %s at %s", title, company)
            latex = await self._modify_summary_llm(
                latex, title, company, matched, missing
            )
        else:
            logger.info("Ollama unavailable, using keyword-based tailoring")
            latex = self._modify_summary_keywords(latex, matched, title)

        # Save the tailored LaTeX file
        filename = self._generate_filename(company, title)
        tex_path = STORAGE_DIR / f"{filename}.tex"
        with open(tex_path, "w") as f:
            f.write(latex)

        logger.info("Generated tailored resume: %s", tex_path)

        # Compile to PDF
        pdf_path = self._compile_to_pdf(tex_path)

        # Store in Qdrant for future reuse
        try:
            job_text = f"{title}. {description[:1000]}"
            emb = self._embedding_engine.embed_text(job_text)
            store = self._get_reuse_store()
            store.add(
                emb.reshape(1, -1),
                [{"resume_path": str(tex_path), "company": company, "title": title}],
            )
        except Exception as e:
            logger.warning("Failed to store resume embedding for reuse: %s", e)

        return str(tex_path), str(pdf_path) if pdf_path else None
