# PyRUA-Lean 三阶段执行记录

## 当前执行：补齐协议后的重新验收

用户已批准《套磁复现.md》第 0 节方案。当前正式根目录为原实验目录下的 `formal-v1/`，旧 `development/` 及旧启动器全部保留为诊断记录，禁止恢复旧队列。

- `formal_environment.sh`：固定原始源码及本次隔离的 RPent 修正副本，使用 Codex 0.155.1。
- `formal_runtime.py`：每回合独立 Codex home、同账户官方服务、请求级硬限额及完整请求/响应回执。
- `request_guard.py`、`qualify_request_guard.py`：CLI/SDK 两端的 1、2、40 次请求边界测试全部通过。
- `prepare_formal_prompts.py`：清理记忆、seed 配方及审计写作要求；逐文件和逐段 diff 保存在 `formal-v1/acceptance/prompt-diffs/`。
- `qualify_seeded_vla.py`、`qualify_sam3_cpu.py`：实模型随机状态及 SAM3 文本/点提示回归均通过。
- `audit_formal_acceptance.py`：输出 `formal-v1/配置验收.md` 与 `acceptance-report.json`。必须全部通过才允许派发正式批量。
- `run_formal_batch.py`：正式 8 任务×3 种子、A/B 共 48 回合；逐回合检查配置哈希，逐配对核对初始图像，技术错误停止派发。
- `summarize_formal.py`：只汇总新批次，任务失败进入有效分母；全配对和共同成功配对成本分开。

首个验收 A 回合暴露了 SAM3 CPU 类型及 CUDA 缓存残留，已停止并单独保留。兼容路径修复后，A/B 的 31 项验收全部通过，52 项相关软件测试通过。独立后台服务交接后输出复核一致，正式 48 回合队列已启动。当前是否已允许批量，以 `formal-v1/acceptance-report.json` 为准，不能把旧软件通过或旧冒烟成功当作新配置验收通过。

## 以下为已停止的旧诊断批次历史

下文中的“当前”“正在执行”及旧进程号均属于历史记录，不能用来判断本次运行状态。


实验根目录为 `/media/caviar/CB11C1184414F5E2/agentic robot/pyrua-reproduction-20261211`。当前目标仍包括开发集、失败分析、小改动及其留出验证。

## 2026-12-11 恢复检查

恢复时通过系统进程和监听端口确认，原实验服务与派发器均已停止；已有 8/48 条开发记录完成，第 9 条未生成终局。该中断尝试及其记忆目录已保存在实验根目录的 `interrupted-attempts/20261211-resume/`，按原分配重试，不视为任务失败。共享服务和串行队列已重新启动，当前工具句柄见 `status.json` 的 `shared_services_resume`、`development_queue_resume`；是否仍存活必须实时核查，不能仅依赖此记录。

新增 `analyze_development.py`：核对已完成配对的初始图像，输出四种配对结局，以及全部完成配对／共同成功配对各自的成本。恢复时四对均共同成功。两个缺腕图边界来自同一任务，其中视觉判读仍不确定，不能据此通过补图改动门槛。

共享 VLA 的源码审计发现服务没有 `reset_session`，且低层采样使用新的随机噪声。当前开发记录不具备相同策略噪声保证；环境初态逐像素一致不能替代该保证。详见实验根目录 `policy-state-audit.json`。留出验证前需完成采样状态资格核查，任何协议调整均应在新结果产生前记录。当前不宣称阶段一至三已全部完成。

`seeded_vla_server.py` 已作为单独的评测基础设施准备，未接入当前批次。其 RPC 随机源重置通过 6 项测试，并在本机 CUDA 上验证同种子恢复相同随机抽样；这尚不证明真实模型的 HTTP 推理输出可重复，后者须在服务切换后核查。证据见 `seeded-vla-rng-tests.xml`、`seeded-vla-rng-qualification.json` 与 `prepared-rng-infrastructure.json`。

`audit_usage.py` 从本实验线程的 Codex rollout 提取唯一响应的用量回执，保存到实验根目录 `usage-audits/`；前 10 个完成回合的输入、缓存输入和输出总数均与原汇总相符。计数明确叫作“有用量回执的响应数”，不包括没有回执的失败请求，不与 cell 数混用。分析现同时列出未缓存输入，避免把总输入减少直接解释为费用减少。

最新三个机械触发点覆盖 object_swap 的 task0、task2；task2 的腕图可见夹爪两指间的瓶颈，task0 的腕图仍存在遮挡。人工诊断已经知道任务结局，不能称为盲评，亦未通过两个任务均可判读的补图条件。软件基线测试原始日志已持久保存至 `software-tests/upstream-319-pass.log`。

随后共享服务 owner 的旧工具会话以 143 退出，原因未确定，已保留原日志与 `infrastructure-events.jsonl`。服务现由独立会话 owner 承载。B11 正常退出后，核对 Linux zombie wait status=0、终局与初始双视角，再对停止中的旧派发器完成交接，没有中断该回合；详见 `detached-queue-handoff.json`。此时开发集完成 12/48 回合、六对均共同成功。之后须以 `detached-queue-owner.json`、`detached-service-owner.json` 的 PID 和实时进程为准，旧工具句柄不再代表当前任务。B11 启动时间受服务恢复影响，汇总已将 planner wall 与 startup 分列。

阶段一已完成官方固定轨迹回放，以及一对逐像素初态一致的在线冒烟回合。48 回合开发集正在串行执行。阶段二已有按真实调用账本、单元记录步数和工具返回图像建立的审计脚本，尚待开发集完成后作案例复核。阶段三的补图候选须满足至少两个不同任务的观察机会，当前已审计的两个 B 回合均没有缺腕图候选，尚未达到修改条件。

## 已验证的运行证据

| 项目 | 结果 |
|---|---|
| 软件测试 | 上游 319 通过，2 个可选 IK 测试跳过 |
| 固定回放 | `replay-t2-s0-attempt3-shared/result.json`，环境成功，10 次原语调用、334 个记录步 |
| 同初态冒烟 | `smoke-seeded-initial-comparison.json`，两个视角均逐像素一致 |
| 冒烟 A | 环境成功，1,599,567 输入 token，427 个记录步，204.2 秒 |
| 冒烟 B | 环境成功，734,480 输入 token，263 个记录步，84.6 秒 |
| 前两条开发记录 | A/B 均完成并成功，初始图像一致 |
| MCP 图像链路 | 独立客户端收到 text/image；Codex 两种模型目录设置均正确读取测试图文字 |

## 配置与结果解释

请求模型名为 `gpt-6-astra`，使用本机已有 ChatGPT/Codex 登录凭据，未另配 API Key。实际后端模型身份尚未从服务端独立核实。

本机显存下 SAM3 与 π0.5 同时上 GPU 会 OOM，因此以同一 SAM3 权重在 CPU 上提供服务，π0.5 保持 GPU。隔离 RPent 的兼容补丁保存在实验根目录的 `cpu-sam3-compatibility.patch`。

RLinf 原接口在场景构造后才设置 seed，首对诊断运行的炉灶位置因此不同。已在独立副本中对构造前的 Python 和 NumPy 随机源设种子，并固定 PYTHONHASHSEED。之后两次独立启动及当前 A/B 冒烟的双视角初始图像均完全一致。首次诊断回合保留，不并入可比结果。

两接口的 40 次预算语义不同，A 记录 agentMessage，B 记录代码单元。审计同时保存原始用量更新和接口调用数，单个成功样例仅作描述。货币费用尚无可核对账单。

## 审计修正

`audit_cells.py` 以逐 cell 步数与动作账本的步数守恒重建动作边界，再读取实际回图。Codex 日志有时把完整 MCP 内容包嵌入文本，最初只解析外层会误判腕图缺失。已修正嵌套解析，原错误输出保存为被替代记录；以 `image-audit-correction.json` 和后缀 `corrected` 的审计为准。

## 当前入口

- `write_reproduction_card.py` 从实际审计产物生成 `复现卡.md`，列明已完成覆盖、配对成败与成本，以及模型身份、初始图像投递、随机源和预算语义限制；当前为开发中复现卡，不代替最终验收。
- `analyze_development.py` 联合用量回执与完整 rollout 图像输入审计，统计抓取时机覆盖；事件预览约 1 MiB 的截断不作为丢图证据。
- `status.json` 保存进程句柄及待办。
- `allocation.json` 保存结果产生前选定的任务、种子与顺序。
- `run_development.py` 串行执行并保存每次尝试，每完成一对即核查初始图像，异常会停止派发。
- `audit_cells.py` 输出候选观察边界，人工可读性仍需案例复核。
- `summarize_smoke.py` 重建单对描述统计。

开发集完成后仍需全样本成败与成本表、双向失败案例审计、修改条件判断、对应留出验证、视频与代码差异的最终验收。
