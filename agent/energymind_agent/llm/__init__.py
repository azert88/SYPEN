"""LLM layer: a fail-safe Groq client, a data-minimised packet, a candidate-only planner, a checked explainer.

The LLM never decides authority, never produces a confidence, never writes an action, and never eliminates a
hypothesis. It chooses among checks the rules already consider useful and it words an explanation that is published
only if every number and identifier in it is verified against the evidence (plan rules 1-4 and 8).
"""
