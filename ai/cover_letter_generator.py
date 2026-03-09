"""
Cover Letter Generator -- Creates tailored cover letters for each job.

Strategy:
    1. Extract resume context (experience, skills, projects)
    2. Use Ollama to generate a professional cover letter
    3. If Ollama is unavailable, use a template-based fallback
    4. Save as plain text (not LaTeX)
"""

import re
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple

from ai.ollama_client import OllamaClient
from ai.compatibility_scorer import CompatibilityResult
from rag.resume_chunks import ResumeChunker
from utils.logger import get_logger

logger = get_logger(__name__)

STORAGE_DIR = Path(__file__).parent.parent / "storage" / "cover_letters"


class CoverLetterGenerator:
    """
    Generates tailored cover letters using LLM or template fallback.
    """

    def __init__(self):
        self._ollama = OllamaClient()
        self._chunker = ResumeChunker()
        STORAGE_DIR.mkdir(parents=True, exist_ok=True)

    def _generate_filename(self, company: str, title: str) -> str:
        """Generate a descriptive filename."""
        clean_company = re.sub(r"[^a-zA-Z0-9]", "_", company.lower())[:20]
        clean_title = re.sub(r"[^a-zA-Z0-9]", "_", title.lower())[:30]
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"cover_{clean_company}_{clean_title}_{timestamp}.txt"

    def _template_fallback(
        self, company: str, title: str, matched_skills: list
    ) -> str:
        """
        Generate a cover letter from a template when Ollama is unavailable.

        This produces a functional but generic cover letter.
        """
        # Get candidate info from resume
        resume_text = self._chunker.get_full_text()
        name = "Mahesh P K"  # Extracted from template heading

        skills_str = ", ".join(matched_skills[:6]) if matched_skills else "software engineering"

        letter = f"""{name}
Bangalore, India
maheshpk1098@gmail.com

{datetime.now().strftime("%B %d, %Y")}

Hiring Manager
{company}

Dear Hiring Manager,

I am writing to express my interest in the {title} position at {company}. \
With hands-on experience in {skills_str}, I am confident in my ability to \
contribute effectively to your team.

In my recent projects, I have built production-ready backend systems using \
FastAPI, PostgreSQL, Redis, and Docker. I designed asynchronous processing \
pipelines, implemented vector search with Qdrant, and deployed distributed \
services using container orchestration. These experiences have given me a \
strong foundation in building scalable, reliable systems.

I am a fast learner who is motivated by challenging problems and collaborative \
team environments. I believe my technical skills and project experience align \
well with the requirements of this role, and I am enthusiastic about the \
opportunity to contribute to {company}'s engineering team.

Thank you for considering my application. I look forward to the opportunity \
to discuss how my experience aligns with your needs.

Sincerely,
{name}
"""
        return letter

    async def _llm_generate(
        self,
        company: str,
        title: str,
        description: str,
        matched_skills: list,
        missing_skills: list,
    ) -> Optional[str]:
        """Generate a cover letter using Ollama LLM."""
        resume_context = self._chunker.get_experience_context()

        system_prompt = (
            "You are a professional cover letter writer. Rules:\n"
            "1. Write a concise, professional cover letter (3-4 paragraphs)\n"
            "2. Directly address the job requirements\n"
            "3. Reference specific experience from the candidate's resume\n"
            "4. Do NOT invent experience or skills the candidate doesn't have\n"
            "5. Keep it under 300 words\n"
            "6. Do NOT include headers, addresses, or dates\n"
            "7. Start with 'Dear Hiring Manager,'\n"
            "8. End with 'Sincerely,' followed by the candidate's name\n"
            "9. Use a confident but not arrogant tone"
        )

        prompt = (
            f"Write a cover letter for the following job:\n\n"
            f"Company: {company}\n"
            f"Position: {title}\n"
            f"Job Description (excerpt): {description[:1500]}\n\n"
            f"Candidate's relevant experience:\n{resume_context}\n\n"
            f"Skills the candidate has that match: {', '.join(matched_skills)}\n"
            f"Skills mentioned in the job the candidate lacks: {', '.join(missing_skills)}\n\n"
            f"The candidate's name is Mahesh P K.\n"
            f"Write the cover letter now:"
        )

        return await self._ollama.generate(
            prompt=prompt,
            system=system_prompt,
            temperature=0.6,
            max_tokens=800,
        )

    async def generate(
        self,
        company: str,
        title: str,
        description: str,
        score_result: Optional[CompatibilityResult] = None,
    ) -> str:
        """
        Generate a tailored cover letter.

        Args:
            company: Company name.
            title: Job title.
            description: Job description.
            score_result: Pre-computed compatibility result.

        Returns:
            Path to the saved cover letter file.
        """
        matched = score_result.matched_skills if score_result else []
        missing = score_result.missing_skills if score_result else []

        # Try LLM generation first
        letter = None
        if await self._ollama.is_available():
            logger.info("Using LLM to generate cover letter for: %s at %s", title, company)
            letter = await self._llm_generate(
                company, title, description, matched, missing
            )

        # Fallback to template
        if not letter:
            logger.info("Using template fallback for cover letter")
            letter = self._template_fallback(company, title, matched)

        # Add header if LLM didn't include it
        if not letter.startswith("Mahesh"):
            header = (
                f"Mahesh P K\n"
                f"Bangalore, India\n"
                f"maheshpk1098@gmail.com\n\n"
                f"{datetime.now().strftime('%B %d, %Y')}\n\n"
                f"Hiring Manager\n"
                f"{company}\n\n"
            )
            letter = header + letter

        # Save
        filename = self._generate_filename(company, title)
        filepath = STORAGE_DIR / filename
        with open(filepath, "w") as f:
            f.write(letter)

        logger.info("Generated cover letter: %s", filepath)
        return str(filepath)
