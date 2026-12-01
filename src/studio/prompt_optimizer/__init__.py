"""Standalone prompt optimization tool.

A pre-generation utility: it never enters ``TaskSpec``, provider builders, or
the submission chain. Only the explicit "Apply to Prompt" action writes the
optimized text back to the owning generation model.
"""
