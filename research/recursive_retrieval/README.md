# Recursive retrieval study

Feasibility study of UKPLab's Recursive Dense Retrieval and LatentGraphRAG for this system (December 2026).
Start with [EXECUTIVE_SUMMARY.md](EXECUTIVE_SUMMARY.md).

| File | Content |
| --- | --- |
| [CURRENT_ARCHITECTURE.md](CURRENT_ARCHITECTURE.md) | The system as it is, with file references and measurements |
| [RDR_ANALYSIS.md](RDR_ANALYSIS.md) | RDR code, model, results and fit |
| [LATENTGRAPHRAG_ANALYSIS.md](LATENTGRAPHRAG_ANALYSIS.md) | LatentGraphRAG code, results and fit |
| [INTEGRATION_PROPOSAL.md](INTEGRATION_PROPOSAL.md) | Backend interface, phases, proposed file changes |
| [BENCHMARK_PLAN.md](BENCHMARK_PLAN.md) | Arms, dataset, metrics, statistics |
| [HARDWARE_REQUIREMENTS.md](HARDWARE_REQUIREMENTS.md) | Measured local environment and GPU estimates |
| [RESEARCH_OPPORTUNITIES.md](RESEARCH_OPPORTUNITIES.md) | Related work and possible contributions |
| [REVIEW.md](REVIEW.md) | Independent review and how each point was handled |
| `benchmark/` | Item schema, metrics, candidate generator (152 candidates), tests |

Nothing here is used by the application. Tests: `python -m pytest -q research/recursive_retrieval/benchmark/test_benchmark.py`.
Regenerate candidates: `python research/recursive_retrieval/benchmark/make_candidates.py --out research/recursive_retrieval/benchmark/candidates.jsonl`.
