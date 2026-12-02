"""Compatibility imports; implementation lives in generative_ai."""
from generative_ai.generation.service import Generator
from generative_ai.generation.constraints import TokenTrie
from generative_ai.guardrails.grounding import validate_citations, validate_grounding
from generative_ai.prompts.support import SYSTEM

__all__ = ['Generator', 'TokenTrie', 'validate_citations', 'validate_grounding', 'SYSTEM']
