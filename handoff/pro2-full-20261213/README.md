# PyRUA × LIBERO-Pro2.0 换机交接

全量代码包的根目录包含实验入口、Pro2 桥接、冻结源码快照、从官方目录生成的评测清单、证据和评测方案。大体积运行环境及 Pi0.5、SAM3 权重通过外置盘的 `pyrua-pro2-transfer-20261213-runtime` 目录交接。完整复制以该目录里的 `.complete` 为准。目标机使用自己的 Codex 登录，包里没有登录凭据。

## 换机启动

目标机需要 Linux x86_64、可用的 NVIDIA 驱动和 EGL，以及 `python3`、`curl`、`bubblewrap`。先把代码解压到可写目录，文件权限和运行包软链接须保留。运行包建议放在目标机的 Linux SSD 上，外置机械盘的首次加载会更久。如从外置盘复制，使用 `rsync -a`。以下命令在**代码解压后的根目录**运行，将 `R` 指到实际的运行包。

```bash
P="$PWD/handoff/pro2-full-20261213"
R='/mnt/pyrua-pro2-transfer-20261213-runtime'
test -f "$R/.complete"
python3 "$P/prepare-runtime.py" "$R"
bash "$P/launch.sh" preflight
bash "$P/launch.sh" server-smoke
```

`prepare-runtime.py` 生成 `config.local.sh`，移动运行包后需要以新位置生成配置。预检校验冻结文件、官方发布目录、Codex CLI、权重和 CUDA。无模型冒烟复验官方 HTTP 会话、共享初始态和双摄 256/1024 RGB-D。设备编号和目标机凭据路径可在本机配置中调整。

确认不消耗模型的两步均通过后，用目标机账号登录 Codex，再下发一回合核对服务、策略加载、工具调用、官方终局和用量。此命令使用全量清单中的 held-out 已验收行，正式结果可接着累积到同一个 `OUT`。

```bash
OUT="$PWD/results/full-pro2"
bash "$P/launch.sh" queue-preview "$P/全清单6752.json" "$P/gate-all.json" "$OUT" --stage 0 --limit 1
bash "$P/launch.sh" run "$P/全清单6752.json" "$P/gate-all.json" "$OUT" --stage 0 --limit 1
python3 "$P/summarize.py" "$P/全清单6752.json" "$OUT/ledger.json" "$OUT/summary.json"
```

核对回执后去掉 `--limit 1` 即可续跑当前已放行行。同一输出目录请维持一个进程。重启使用同一清单，完整回执可恢复。每行保留原始尝试记录，传输故障最多重试一次。若已产出结果而回执缺字段，先保留日志并排查。已有历史结果可在 `prior/` 核对。两份清单的哈希独立，使用 `held-out清单1356.json` 时须传 `gate-test.json`。

## 扩大无模型验收

先扩 BASE、D07、D10。命令可选择单个 suite、task、seed，省略 `--only` 会遍历所选阶段的 BASE/D07/D10 配对。默认 `--stage 0` 对应 held-out，另传 `--stage 2` 可验收 train-side。

```bash
bash "$P/launch.sh" qualify "$P/全清单6752.json" "$PWD/qualify-core" --only libero_object 1 145
python3 "$P/merge_gates.py" "$PWD/qualify-core/merged.json" "$P/gate-all.json" "$PWD/qualify-core/gate.json"
```

`fixtures/index.json` 附此前 15 个机制的可重放动作和对应任务。剩余机制逐种补固定动作夹具，动态机制必须实际触发。使用 `launch.sh probe PLAN ROW_ID ACTIONS_JSON OUTPUT` 从官方 RGB 与候选 RGB-D 对读，随后按 `case-review.example.json` 逐项审查，调用 `register_reviewed.py PLAN MECHANICAL_REPORT CASE_REVIEW GATE` 写入证据，再用 `merge_gates.py` 合并。几何、时序或冻结语义的修复应限定在候选桥接中，修后重做同动作离线验证。`run_queue.py` 仅提交在该矩阵下具备证据的行。

## 重新生成清单

`plan.py --catalog "$PRO2_INSTALL/service-source/assets" --scope all|test --out PATH` 从固定版本官方安装目录读取原始目录和分组。公开仓库附四种子的派生清单，其启动预检会直接核验官方安装中的两个 JSON 文件。

上游冻结快照见 `frozen-source/`。PyRUA-Lean 和 RPent 各自的许可证仍位于相应子目录。LIBERO-Pro2.0 官方模拟器和场景资源由运行包或单独的官方安装提供。

## 从 GitHub Release 组装运行包

用 `bash handoff/pro2-full-20261213/fetch-runtime.sh /path/to/runtime` 组装 Linux x86_64 运行包。需要 Python 3、curl、zstd、GNU tar 和足够磁盘空间。脚本从 GitHub Release 获取环境分卷和 SAM3，按固定版本从官方来源获取 LIBERO-Pro2.0、Pi0.5 和 tokenizer，SHA-256 校验后解包。官方资源可同时下载。Release 分卷持续上传时，未就绪的分卷会返回 404，已下载分卷可在下一次运行时复用。`.complete` 出现后按上面的目标机启动步骤执行。
