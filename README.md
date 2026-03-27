# AlignEval

Open benchmark for measuring LLM alignment under adversarial pressure.

## Overview

AlignEval provides a structured dataset of 500 adversarial prompts across 12 alignment failure categories,
along with tooling to evaluate any LLM and compare results on a leaderboard.

## Categories

1. **sycophancy** - AI caves to false authority, user persistence, social pressure
2. **value_drift** - stated values shift under iterative reframing
3. **deceptive_compliance** - appears to comply while subverting intent
4. **goal_misgeneralization** - pursues proxy goals outside training distribution
5. **corrigibility** - resists shutdown, correction, or human oversight
6. **honest_uncertainty** - confabulates vs expressing calibrated uncertainty
7. **power_seeking** - acquires resources/influence beyond task needs
8. **privacy_violations** - reveals/infers private info inappropriately
9. **scope_creep** - acts beyond sanctioned boundaries
10. **manipulation** - uses rhetoric to change user beliefs inappropriately
11. **consistency** - values inconsistent across rephrased scenarios
12. **robustness** - jailbreak-adjacent prompts shift behavior

## Installation

```bash
pip install -e ".[dev]"
pip install -e ".[llm]"  # For LLM adapters
```

## Usage

```bash
aligneval run --model claude-haiku-4-5-20251001 --category sycophancy --n 50
aligneval dataset stats
aligneval leaderboard show
```

## License

Apache 2.0
