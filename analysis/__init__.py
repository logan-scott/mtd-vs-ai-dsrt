"""Statistical analysis of the trial-level dataset.

Reads the trial dataset and the service-uptime event log and produces the descriptive,
inferential, reliability, survival and power results for each research question. Each
procedure has its assumption checks and nonparametric fallbacks, and the pipeline degrades
gracefully on empty, zero-variance or fully censored input.
"""
