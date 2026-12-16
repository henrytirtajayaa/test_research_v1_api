"""Multi-agent graph planner: Preprocessor -> Classifier -> Synthesizer -> Validator (with retry).

Entry point: `from app.multi_agent.pipeline import run_multi_agent_graph_planner`.
(Kept free of imports so the prompt modules can import `app.multi_agent.models` without a cycle.)
"""
