"""Apply reviewed Appendix-E prompt removals to an isolated source checkout."""
import argparse
import ast
import difflib
import hashlib
import json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--source', type=Path, required=True)
p.add_argument('--target', type=Path, required=True)
p.add_argument('--evidence', type=Path, required=True)
a = p.parse_args()
a.evidence.mkdir(parents=True, exist_ok=True)
changes = []
clauses = []

def save(rel, text, reason):
    old = (a.source / rel).read_text()
    (a.target / rel).write_text(text)
    diff = ''.join(difflib.unified_diff(old.splitlines(True), text.splitlines(True), fromfile='upstream/' + rel, tofile='formal/' + rel))
    (a.evidence / (Path(rel).name + '.diff')).write_text(diff)
    changes.append({'path': rel, 'reason': reason, 'upstream_sha256': hashlib.sha256(old.encode()).hexdigest(), 'formal_sha256': hashlib.sha256(text.encode()).hexdigest()})
    # Record readable clauses, not Python repr formatting changes.
    pairs = [(rel, old, text)]
    if rel.endswith('system.py'):
        def literals(source):
            return {n.targets[0].id: ast.literal_eval(n.value) for n in ast.parse(source).body if isinstance(n, ast.Assign)}
        before, after = literals(old), literals(text)
        pairs = [(k, str(before[k]), str(after[k])) for k in before]
    for section, before, after in pairs:
        left, right = before.splitlines(), after.splitlines()
        for operation, i, j, x, y in difflib.SequenceMatcher(a=left, b=right, autojunk=False).get_opcodes():
            if operation != 'equal':
                clauses.append({'path': rel, 'section': section, 'operation': operation, 'original': '\n'.join(left[i:j]), 'final': '\n'.join(right[x:y]), 'reason': reason})

def once(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)

rel = 'robots/libero/prompts/system.py'
src = (a.source / rel).read_text()
vals = {n.targets[0].id: ast.literal_eval(n.value) for n in ast.parse(src).body if isinstance(n, ast.Assign)}
vals['ROLE_AND_EVALUATION'] = once(vals['ROLE_AND_EVALUATION'], '**STOP instead and write the audit** (success or honest\n> `terminated:false`).', '**STOP instead and call `finish`** (success or honest failure).')
v = vals['PROVEN_LEVERS']
v = v[v.index('CRITICAL MECHANICS'):v.index('\nPER-TASK RECIPES')]
start = v.index('- **SWAP-PERTURBED')
end = v.index('  IDENTIFY-then-GRASP:', start)
v = v[:start] + '- **SWAP-PERTURBED scenes (suite `*_swap`)**: re-localize object positions.\n' + v[end:]
v = once(v, "prompt grounding is ALSO unreliable on brand nouns (s0's first grab took a milk\n  carton instead),", 'prompt grounding is ALSO unreliable on brand nouns,')
vals['PROVEN_LEVERS'] = v.rstrip()
vals['RULES'] = once(vals['RULES'], 'the relevant memory/guides', 'the relevant guides')
vals['RULES'] = once(vals['RULES'], 'STOP and write the audit\n   (success or honest `terminated:false`), then call `finish`.', 'STOP and call `finish` with an honest success or failure status.')
vals['LOCALIZATION'] = once(vals['LOCALIZATION'], 'ALWAYS apply the manipulation offsets from memory to the PERCEIVED position', 'ALWAYS apply the manipulation offsets to the PERCEIVED position')
vals['PERCEPTION_ALGORITHM'] = once(vals['PERCEPTION_ALGORITHM'], 'This is the default perception algorithm for EVERY cell (from the 80-task\nlocalization sweep: `agentview_identity_wrist_geometry_except_basket`).', 'This is the default perception algorithm for EVERY cell.')
steps = list(vals['WORKFLOW_STEPS'])
steps[7] = once(steps[7], 'write an honest\nstuck-audit (`terminated:false`) and call `finish`.', 'call `finish` with an honest failure status.')
steps[8] = 'WHEN top-level `terminated == true` in the latest tool result, call `finish`.\nIf your single attempt is exhausted, call `finish` with an honest failure status.\nNO reset, NO second attempt.'
steps[0] = steps[2] = ''
vals['WORKFLOW_STEPS'] = tuple(steps)
vals['OUTPUT_DISCIPLINE'] = once(vals['OUTPUT_DISCIPLINE'], '- Save the audit BEFORE calling `finish`.\n- Stop immediately after writing the audit and calling `finish`. Do not chat further.', '- Stop immediately after calling `finish`. Do not chat further.')
# Retain source header, render literal constants without altering tool modules.
header = src[:src.index('ROLE_AND_EVALUATION =')]
def readable_literal(value):
    if isinstance(value, str):
        return '"""' + value.replace('\\', '\\\\').replace('"""', '\\"\\"\\"') + '"""'
    return '(\n' + ''.join('    ' + readable_literal(item) + ',\n' for item in value) + ')'
new = header + '\n\n'.join(k + ' = ' + readable_literal(v) for k, v in vals.items()) + '\n'
save(rel, new, 'Remove historical memory, seed-specific recipes and audit writing; preserve generic mechanics and perception constraints.')
rel = 'robots/libero/prompts/local_eval.py'
src = (a.source / rel).read_text()
header = src[:src.index('(\n    _,')]
new = header + '''WORKFLOW_STEPS = tuple(step for step in base.WORKFLOW_STEPS if step)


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
'''
save(rel, new, 'Disable local task/suite/global memory prompt injection; retain identical general sections.')
rel = 'robots/libero/prompts/user.py'
v = (a.source / rel).read_text()
v = once(v, '\n- audit:      {{output_dir}}/{{recipe_tag}}.json\n- recipe:     {{output_dir}}/{{recipe_tag}}_recipe.jsonl', '')
v = once(v, 'Read MEMORY.md and the guides, then call', 'Read the guides, then call')
save(rel, v, 'Remove output audit/recipe requests and memory pre-read.')
# Apply the same clean base to the default profile; local profile is used formally.
rel = 'robots/libero/prompt_bundle.py'
v = (a.source / rel).read_text().replace('PROVEN LEVERS & LESSONS — libero_10_task seed-0 sweep solved 9/10 (READ THIS)', 'PROVEN LEVERS & LESSONS')
save(rel, v, 'Remove historical seed-sweep heading.')
rel = 'robots/libero/guides/strict_hybrid_guide.md'
v = (a.source / rel).read_text()
v = v[:v.index('## Reference cases')]
for begin, end in [('## Before you start: READ THE AUTO-MEMORY', '## Rule 1 —'), ('## Verifying strict compliance', '## Iteration heuristics')]:
    i, j = v.index(begin), v.index(end)
    v = v[:i] + v[j:]
# These geometry/perception clauses share a memory section but are not memory.
v = v.replace('## Rule 1 —', '(The grasp is oracle-free too: there is no GT-lift oracle — you judge the grasp\nfrom gripper width + the wrist cam, see Rule 1 / 1b.)\n\nBowl-eef y-offset: 4.5 cm; place at `eef_y = plate_y + 0.045`, not `plate_y`.\n\n## Rule 1 —', 1)
v = once(v, '| audit `regime` | `strict` | `strict_perception` |\n', '')
v = once(v, '`terminated:false` audit — never warp.', 'an honest failure status — never warp.')
v = once(v, '**STOP instead and write the audit**\n(success or an honest `terminated:false`), then call `finish`.', '**STOP instead and call `finish`** with an honest status.')
v = once(v, 'qualifier** for elevated picks (stove, cabinet-top, drawer). See\n`feedback_pi0_pick_full_prompt.md` and the prompt-ladder note in MEMORY.', 'qualifier** for elevated picks (stove, cabinet-top, drawer).')
v = once(v, ' This is the lesson of\n  `feedback_failure_forensics.md` — applies even more strongly here.', '')
v = once(v, '- The expected audit `regime` is `strict_perception`.\n', '')
save(rel, v, 'Remove auto-memory, audit persistence/compliance requests and seed reference cases; preserve generic manipulation workflow.')
rel = 'robots/libero/guides/pro_hybrid_guide.md'
v = (a.source / rel).read_text()
i, j = v.index('Audit + recipe land'), v.index('### 4.2.')
v = v[:i] + v[j:]
i, j = v.index('### 4.4. Audit JSON'), v.index('## 5.')
v = v[:i] + v[j:]
tail = v[v.index('## 8. Quick reference for a brand-new session'):]
tail = once(tail, '# 2. Read the auto-memory: memory/libero/MEMORY.md\n\n', '')
audit_start = tail.index('5. `write_text_file` the audit')
audit_end = tail.index('\nWhen in doubt', audit_start)
tail = tail[:audit_start] + '5. Call `finish` with an honest status.\n' + tail[audit_end:]
v = v[:v.index('## 6. Existing corpus')] + tail
v = once(v, 'and the `strict_perception`\n  audit format.', 'and the perception constraints.')
v = once(v, 'recover in place or write an honest failure audit and `finish`.', 'recover in place or call `finish` with an honest failure status.')
v = once(v, '| audit `regime` | `strict` | `strict_perception` |\n', '')
v = once(v, 'accordingly (per-item\nOBJECT-frame altitudes are in\n`memory/libero/global/project_libero_object_pro_done.md`).', 'accordingly.')
v = once(v, 'relocated to, and there are no coordinates in the returned `state`. See\n`memory/libero/global/feedback_swap_perturbs_fixtures.md`.', 'relocated to, and there are no coordinates in the returned `state`.')
v = once(v, 'otherwise write an honest stuck/failure audit and\n  `finish`. `_swap` typically needs an in-episode retry — document it.', 'otherwise call\n  `finish` with an honest failure status. `_swap` may need an in-episode retry.')
save(rel, v, 'Remove corpus, seed-reference evaluation agenda, audit schema/writing and memory links; preserve PRO perception and physics constraints.')
rel = 'robots/libero/guides/env_calibration.md'
v = (a.source / rel).read_text()
v = once(v, 'table specific to `libero_object`; its per-item pick/place altitudes are in\n`memory/libero/global/project_libero_object_pro_done.md`.)', 'table specific to `libero_object`.)')
v = once(v, ' (last resort; unreliable for objects <6 cm — see\n   `memory/libero/global/feedback_scripted_pick_limits.md`).', ' (last resort; unreliable for objects <6 cm).')
save(rel, v, 'Remove memory-file referrals; preserve measured frame/workspace calibration.')
(a.evidence / 'manifest.json').write_text(json.dumps(changes, indent=2) + '\n')
(a.evidence / 'clause-ledger.json').write_text(json.dumps(clauses, ensure_ascii=False, indent=2) + '\n')
print(json.dumps({'changed_files': len(changes), 'evidence': str(a.evidence)}))
