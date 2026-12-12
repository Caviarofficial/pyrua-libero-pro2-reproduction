"""Write a scoped reproduction card from audited artifacts, not target claims."""
import collections
import datetime
import json
import os
import re
import subprocess
from pathlib import Path

here = Path(__file__).resolve().parent
root = Path(os.environ['PYRUA_STUDY_ROOT'])
report = json.loads((root / 'development-analysis.json').read_text())
manifest = json.loads((root / 'source_manifest.json').read_text())
freeze = json.loads((root / 'development-freeze.json').read_text())
allocation = json.loads((here / 'allocation.json').read_text())
smoke = json.loads((root / 'smoke-paired-summary.json').read_text())
test_log = (root / 'software-tests/upstream-319-pass.log').read_text()
test_result = re.search(r'319 passed, 2 skipped in [\d.]+s', test_log)
if not test_result:
    raise ValueError('Expected upstream software test evidence is missing')
heads = {}
for repository, expected in [('pyrua', manifest['pyrua_sha']), ('rpent', manifest['rpent_sha'])]:
    head = subprocess.check_output(['git', '-C', str(root / repository), 'rev-parse', 'HEAD'], text=True).strip()
    if head != expected:
        raise ValueError(f'Pinned source changed: {repository}')
    heads[repository] = head
tasks = {(r['suite'], r['task']) for r in allocation['rows'] if r['split'] == 'development'}
covered = {(p['suite'], p['task']) for p in report['pairs']}
lines = ['# PyRUA-Lean 复现卡（开发中）', '',
         f"更新：{datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds')}", '',
         '**范围：公开代码近似复现；阶段一至三尚未全部完成。**', '',
         '| 项目 | 当前证据 |', '|---|---|',
         f"| PyRUA-Lean 基础提交 | `{heads['pyrua']}` |",
         f"| RPent 基础提交 | `{heads['rpent']}`；另有隔离的 SAM3 CPU 兼容补丁 |",
         f"| 模型 | 请求名 `{manifest['model_probe']['model']}`；实际后端身份尚未独立核实 |",
         f"| Codex | {manifest['codex_version']}；SDK 版本见冻结表 |",
         '| 服务 | π0.5 使用 GPU，同权重 SAM3 使用 CPU；串行执行 |',
         f"| 软件测试 | {test_result.group(0)}；独立软件测试环境，原日志已保存 |",
         f"| 冒烟 | A 环境成功={smoke['A']['official_success']}，B={smoke['B']['official_success']}；双视角初态一致={all(smoke['initial_cameras'].values())}；单任务单种子 |",
         f"| 开发覆盖 | {report['completed_rows']}/{report['planned_rows']} 回合，{report['completed_pairs']}/24 配对，{len(covered)}/{len(tasks)} 任务形成完整配对 |",
         f"| 传输异常 | {len(report['completed_with_transport_warning'])} 个完成回合带已恢复传输警告；保留原退出码、成本与复核记录 |",
         '| 留出 | 尚未派发；原 24 实例不变，事前平衡修订为 BC/CB 各 12 对 |', '',
         '## 开发集成败与成本', '', '| 配对结局 | 数量 |', '|---|---:|']
for outcome in ['A+B+', 'A+B-', 'A-B+', 'A-B-']:
    lines.append(f"| {outcome} | {report['outcome_counts'].get(outcome, 0)} |")
lines += ['', '成本只汇总完整配对；未配对的已完成回合仍保留，不混入配对比较。', '',
          '| 集合／臂 | 回合数 | 总输入 | 缓存输入 | 未缓存输入 | 输出 | 有用量回执的响应 | planner 记录秒 |',
          '|---|---:|---:|---:|---:|---:|---:|---:|']
for scope, label in [('all_completed_pairs', '全部完成配对'), ('joint_success_pairs', '共同成功配对')]:
    for arm in ['A', 'B']:
        data = report['cost'][scope][arm]
        values = [data[key]['sum'] for key in ['input_tokens', 'cached_input_tokens', 'uncached_input_tokens',
                                             'output_tokens', 'usage_bearing_responses']]
        lines.append(f"| {label}/{arm} | {data['episodes']} | " + ' | '.join(f'{v:,}' for v in values)
                     + f" | {data['planner_wall_s']['sum']:.1f} |")
lines += ['', '没有逐请求账单，不将 token 换算为货币费用；有用量回执的响应数不含未返回回执的失败请求。',
          'A 的总时长与 B 的总时长启动口径不同；表中 planner 字段仍是各运行时的记录值，不作为严格计时等价的证明。B11 的服务恢复启动延迟另列。', '',
          '## 解释边界', '']
for deviation in freeze['deviations']:
    lines.append('- ' + deviation)
lines += [
    '- 原生 A 首轮没有 typed 图像输入，B 首轮带两张；同场景初态不等于首轮信息投递相同。当前比较完整工作流，不能把差异单独归因于 cells。',
    '- 同样的指南文件没有消除核心提示差异：A 的实际初始提示还包含种子 0 任务配方与杯子任务的 max_chunks<=8 提示，B 的 API 提示建议通常使用 20 chunks。不能声称无任务先验，也不能将本地比较当作对原论文控制条件的严格复刻。',
    '- 当前共享 VLA 未在开发回合间复位采样噪声。已准备重置服务，但真实模型重复性资格验证仍未完成。',
    '- 40 次原生 agent message 与 40 个 cell 的预算语义不同；响应、工具调用和物理动作分别报告。',
    '- `move_to.steps_used` 包含退出前的距离检查，不能直接求和为精确物理动作数。视频与 B 的记录帧账本另行核对。',
    '- 本次保留正常成功回合；困难状态富集实验属于其他系统，不并入本表。',
    '- 尚无补丁收益或留出泛化结论，未声称论文全量复现。', '',
    '## 机制观察与下一关', '',
    f"抓取时机分类：`{json.dumps(report['pick_timing_coverage'], ensure_ascii=False)}`。", '',
    f"图像读取审计：{report['image_delivery_audit']['png_artifact_reads']} 次 PNG 读取，"
    f"{report['image_delivery_audit']['failed_png_artifact_reads']} 次失败。事件预览截断已与完整 rollout 区分。", '',
    f"缺腕图候选覆盖 {len(report['candidate_tasks'])} 个不同任务；视觉可判读性仍需按预设门槛完成审阅。", '',
    f"按每回合至多补图一次计算，机械触发机会覆盖 {report['mechanical_opportunity_coverage']['episodes_with_first_candidate']}/{report['mechanical_opportunity_coverage']['completed_b_episodes']} 个已完成 B 回合；分母包括无抓取的接触任务。这不是已验证的可救回比例。", '',
    '剩余工作：完成开发分配、匿名案例审阅与候选决策、按条件实现和冻结小改动、真实模型采样资格验证、留出与必要对照、最终视频／代码差异验收。', '',
    f"原始产物：`{root}`。动态配对表见 `development-summary.csv`；审计见 `development-analysis.json`、`development-usage-audit.json`、`development-video-audit.json`。"]
output = '\n'.join(lines) + '\n'
(here / '复现卡.md').write_text(output)
(root / '复现卡.md').write_text(output)
print(json.dumps({'completed_rows': report['completed_rows'], 'completed_pairs': report['completed_pairs'],
                  'output': str(here / '复现卡.md'), 'scope': 'interim, not goal completion'}, ensure_ascii=False))
