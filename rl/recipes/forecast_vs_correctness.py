"""Does rewarding a good forecast help more than rewarding a correct choice?

Both runs keep the RIGN answer loss at an equal gradient split and train on the same
300 batches in the same order (rl/batch_plans/nonenglish_300_seed0.json, the batches
of the published 300-step runs), so only the rationale's reward differs.

    python -m rl.recipes rl.recipes.forecast_vs_correctness       preview
    SCREEN_RECIPE=rl.recipes.forecast_vs_correctness ...          train (jobs/rl_judge/run.sh)
"""
from dataclasses import replace

from rl.recipes import ReasoningRun

forecast = ReasoningRun(
    answer_loss="rign",
    rationale_reward="rps",
    rationale_share=0.50,
    draws_per_pair=4,
    steps=300,
    batch_plan="nonenglish_300_seed0",
    eval_draws=4,
)
correctness = replace(forecast, rationale_reward="accuracy")

RUNS = {"forecast": forecast, "correctness": correctness}
