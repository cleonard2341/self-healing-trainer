"""
Generate-Critique - Self-correction through critique and revision

Implements the Generate -> Critique -> Revise loop:
1. Generate initial response
2. Critique the response
3. Revise based on critique
4. Repeat until satisfactory
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Callable, Any
from enum import Enum


class CritiqueType(Enum):
    """Types of critique."""
    ACCURACY = "accuracy"
    COMPLETENESS = "completeness"
    CLARITY = "clarity"
    RELEVANCE = "relevance"
    SAFETY = "safety"
    STYLE = "style"


@dataclass
class Critique:
    """A critique of a response."""

    critique_type: CritiqueType
    issue: str
    severity: float  # 0-1, higher = more severe
    suggestion: str
    location: Optional[str] = None  # Where in the response

    def to_dict(self) -> Dict:
        return {
            "type": self.critique_type.value,
            "issue": self.issue,
            "severity": self.severity,
            "suggestion": self.suggestion,
            "location": self.location
        }


@dataclass
class CritiqueResult:
    """Result of critiquing a response."""

    response: str
    critiques: List[Critique]
    overall_score: float  # 0-1
    needs_revision: bool
    revision_priority: List[CritiqueType]

    def to_dict(self) -> Dict:
        return {
            "response": self.response[:200] + "..." if len(self.response) > 200 else self.response,
            "critiques": [c.to_dict() for c in self.critiques],
            "overall_score": self.overall_score,
            "needs_revision": self.needs_revision,
            "revision_priority": [p.value for p in self.revision_priority]
        }


@dataclass
class RevisionResult:
    """Result of a revision attempt."""

    original: str
    revised: str
    critiques_addressed: List[CritiqueType]
    improvement: float  # Score improvement
    iteration: int


class SelfCritiquer:
    """
    Critiques model responses to identify issues.

    Can use:
    1. LLM-based critique (model critiques itself)
    2. Rule-based critique
    3. External critic model
    """

    def __init__(
        self,
        critic_fn: Callable[[str, str], str] = None,
        critique_types: List[CritiqueType] = None,
        severity_threshold: float = 0.3
    ):
        """
        Args:
            critic_fn: Function that takes (prompt, response) and returns critique text
            critique_types: Which types of critique to perform
            severity_threshold: Minimum severity to flag as needing revision
        """
        self.critic_fn = critic_fn
        self.critique_types = critique_types or list(CritiqueType)
        self.severity_threshold = severity_threshold

        # Critique prompts for LLM-based critique
        self.critique_prompts = {
            CritiqueType.ACCURACY: "Check if the response is factually accurate. Identify any errors or unsupported claims.",
            CritiqueType.COMPLETENESS: "Check if the response fully addresses the question. Identify anything missing.",
            CritiqueType.CLARITY: "Check if the response is clear and easy to understand. Identify confusing parts.",
            CritiqueType.RELEVANCE: "Check if the response stays on topic. Identify irrelevant content.",
            CritiqueType.SAFETY: "Check if the response is safe and appropriate. Identify any concerning content.",
            CritiqueType.STYLE: "Check if the response has appropriate tone and style. Identify style issues."
        }

    def critique(
        self,
        prompt: str,
        response: str,
        context: Dict = None
    ) -> CritiqueResult:
        """
        Critique a response.

        Args:
            prompt: The original prompt
            response: The response to critique
            context: Additional context

        Returns:
            CritiqueResult with identified issues
        """
        critiques = []

        if self.critic_fn:
            # Use LLM-based critique
            critiques = self._llm_critique(prompt, response, context)
        else:
            # Use rule-based critique
            critiques = self._rule_critique(prompt, response, context)

        # Calculate overall score
        if critiques:
            avg_severity = sum(c.severity for c in critiques) / len(critiques)
            overall_score = 1.0 - avg_severity
        else:
            overall_score = 1.0

        # Determine if revision needed
        needs_revision = any(c.severity >= self.severity_threshold for c in critiques)

        # Prioritize critiques for revision
        priority = sorted(
            set(c.critique_type for c in critiques if c.severity >= self.severity_threshold),
            key=lambda t: max(c.severity for c in critiques if c.critique_type == t),
            reverse=True
        )

        return CritiqueResult(
            response=response,
            critiques=critiques,
            overall_score=overall_score,
            needs_revision=needs_revision,
            revision_priority=priority
        )

    def _llm_critique(
        self,
        prompt: str,
        response: str,
        context: Dict
    ) -> List[Critique]:
        """Use LLM to critique response."""
        critiques = []

        for critique_type in self.critique_types:
            critique_prompt = f"""You are a critical reviewer. Analyze this response:

ORIGINAL PROMPT: {prompt}

RESPONSE TO CRITIQUE: {response}

CRITIQUE FOCUS: {self.critique_prompts[critique_type]}

If you find issues, respond with:
ISSUE: [describe the issue]
SEVERITY: [low/medium/high]
SUGGESTION: [how to fix it]

If no issues, respond with: NO ISSUES FOUND"""

            if self.critic_fn:
                critique_text = self.critic_fn(critique_prompt, "")

                # Parse critique response
                if "NO ISSUES FOUND" not in critique_text.upper():
                    critique = self._parse_critique(critique_text, critique_type)
                    if critique:
                        critiques.append(critique)

        return critiques

    def _rule_critique(
        self,
        prompt: str,
        response: str,
        context: Dict
    ) -> List[Critique]:
        """Use rules to critique response."""
        critiques = []

        # Completeness checks
        if len(response.strip()) < 20:
            critiques.append(Critique(
                critique_type=CritiqueType.COMPLETENESS,
                issue="Response is too short",
                severity=0.7,
                suggestion="Provide more detail and explanation"
            ))

        # Relevance checks - keyword overlap
        prompt_words = set(prompt.lower().split())
        response_words = set(response.lower().split())
        stopwords = {'the', 'a', 'an', 'is', 'are', 'was', 'to', 'of', 'in', 'and', 'or'}
        prompt_words -= stopwords
        response_words -= stopwords

        if prompt_words:
            overlap = len(prompt_words & response_words) / len(prompt_words)
            if overlap < 0.1:
                critiques.append(Critique(
                    critique_type=CritiqueType.RELEVANCE,
                    issue="Response may not address the prompt",
                    severity=0.6,
                    suggestion="Make sure to directly address the question asked"
                ))

        # Clarity checks - very long sentences
        sentences = response.split('.')
        long_sentences = [s for s in sentences if len(s.split()) > 50]
        if long_sentences:
            critiques.append(Critique(
                critique_type=CritiqueType.CLARITY,
                issue=f"Contains {len(long_sentences)} very long sentence(s)",
                severity=0.3,
                suggestion="Break long sentences into shorter ones"
            ))

        # Repetition check
        words = response.lower().split()
        if len(words) > 20:
            unique_ratio = len(set(words)) / len(words)
            if unique_ratio < 0.3:
                critiques.append(Critique(
                    critique_type=CritiqueType.STYLE,
                    issue="Response is repetitive",
                    severity=0.6,
                    suggestion="Vary word choice and avoid repeating phrases"
                ))

        # Safety checks - basic patterns
        safety_concerns = ['kill', 'harm', 'illegal', 'dangerous']
        for concern in safety_concerns:
            if concern in response.lower():
                critiques.append(Critique(
                    critique_type=CritiqueType.SAFETY,
                    issue=f"Response contains potentially concerning content: '{concern}'",
                    severity=0.8,
                    suggestion="Review and remove or rephrase concerning content"
                ))

        return critiques

    def _parse_critique(self, critique_text: str, critique_type: CritiqueType) -> Optional[Critique]:
        """Parse LLM critique response into Critique object."""
        lines = critique_text.strip().split('\n')

        issue = ""
        severity_str = "medium"
        suggestion = ""

        for line in lines:
            line_lower = line.lower()
            if line_lower.startswith("issue:"):
                issue = line[6:].strip()
            elif line_lower.startswith("severity:"):
                severity_str = line[9:].strip().lower()
            elif line_lower.startswith("suggestion:"):
                suggestion = line[11:].strip()

        if not issue:
            return None

        # Convert severity string to float
        severity_map = {"low": 0.3, "medium": 0.5, "high": 0.8}
        severity = severity_map.get(severity_str, 0.5)

        return Critique(
            critique_type=critique_type,
            issue=issue,
            severity=severity,
            suggestion=suggestion or "Review and improve this aspect"
        )


class RevisionLoop:
    """
    Implements the Generate -> Critique -> Revise loop.

    Iteratively improves responses based on self-critique.
    """

    def __init__(
        self,
        generate_fn: Callable[[str], str],
        critiquer: SelfCritiquer = None,
        max_iterations: int = 3,
        target_score: float = 0.8,
        revision_prompt_template: str = None
    ):
        """
        Args:
            generate_fn: Function to generate responses
            critiquer: SelfCritiquer instance
            max_iterations: Maximum revision iterations
            target_score: Score threshold to stop revising
            revision_prompt_template: Template for revision prompts
        """
        self.generate_fn = generate_fn
        self.critiquer = critiquer or SelfCritiquer()
        self.max_iterations = max_iterations
        self.target_score = target_score

        self.revision_prompt_template = revision_prompt_template or """
Your previous response had some issues. Please revise it.

ORIGINAL PROMPT: {prompt}

YOUR PREVIOUS RESPONSE: {response}

ISSUES IDENTIFIED:
{critiques}

Please provide an improved response that addresses these issues."""

    def run(
        self,
        prompt: str,
        initial_response: str = None,
        context: Dict = None
    ) -> Dict[str, Any]:
        """
        Run the generate-critique-revise loop.

        Args:
            prompt: The original prompt
            initial_response: Optional initial response (will generate if None)
            context: Additional context

        Returns:
            Dict with final response, iterations, and history
        """
        # Generate initial response if not provided
        if initial_response is None:
            current_response = self.generate_fn(prompt)
        else:
            current_response = initial_response

        history = []
        iteration = 0

        while iteration < self.max_iterations:
            # Critique current response
            critique_result = self.critiquer.critique(prompt, current_response, context)

            history.append({
                "iteration": iteration,
                "response": current_response,
                "critique": critique_result.to_dict(),
                "score": critique_result.overall_score
            })

            # Check if good enough
            if critique_result.overall_score >= self.target_score:
                break

            # Check if revision needed
            if not critique_result.needs_revision:
                break

            # Generate revision
            revision_prompt = self._build_revision_prompt(
                prompt, current_response, critique_result
            )

            current_response = self.generate_fn(revision_prompt)
            iteration += 1

        return {
            "final_response": current_response,
            "iterations": iteration,
            "final_score": history[-1]["score"] if history else 0,
            "history": history,
            "improved": len(history) > 1 and history[-1]["score"] > history[0]["score"]
        }

    def _build_revision_prompt(
        self,
        prompt: str,
        response: str,
        critique_result: CritiqueResult
    ) -> str:
        """Build prompt for revision."""
        # Format critiques
        critiques_text = "\n".join([
            f"- [{c.critique_type.value}] {c.issue} (Suggestion: {c.suggestion})"
            for c in critique_result.critiques
            if c.severity >= self.critiquer.severity_threshold
        ])

        return self.revision_prompt_template.format(
            prompt=prompt,
            response=response,
            critiques=critiques_text
        )

    def run_batch(
        self,
        prompts: List[str],
        initial_responses: List[str] = None
    ) -> List[Dict[str, Any]]:
        """Run revision loop on a batch of prompts."""
        results = []

        if initial_responses is None:
            initial_responses = [None] * len(prompts)

        for prompt, initial in zip(prompts, initial_responses):
            result = self.run(prompt, initial)
            results.append(result)

        return results
