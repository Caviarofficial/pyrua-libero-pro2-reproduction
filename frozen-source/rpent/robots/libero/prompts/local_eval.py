# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Local-memory variant of the single-attempt LIBERO evaluation prompt."""

from __future__ import annotations

from robots.libero.prompts import system as base
from rpent.prompt.utils import Numbered, PromptNode

WORKFLOW_STEPS = tuple(step for step in base.WORKFLOW_STEPS if step)


def system_prompt() -> PromptNode:
    """Assemble the single-episode prompt without a cross-episode corpus."""
    return {
        "ROLE AND EVALUATION": base.ROLE_AND_EVALUATION,
        "PROVEN LEVERS": base.PROVEN_LEVERS,
        "RUNTIME": base.RUNTIME,
        "YOUR GOAL": base.GOAL,
        "RULES (NON-NEGOTIABLE)": base.RULES,
        "LOCALIZATION": base.LOCALIZATION,
        "FIRST-STEP ALGORITHM": base.PERCEPTION_ALGORITHM,
        "WORKFLOW": Numbered(WORKFLOW_STEPS),
        "KEY HYPERPARAMETERS": base.KEY_HYPERPARAMETERS,
        "OUTPUT DISCIPLINE": base.OUTPUT_DISCIPLINE,
    }


__all__ = ["system_prompt", "WORKFLOW_STEPS"]
