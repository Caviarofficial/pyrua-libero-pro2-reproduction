# TP 第三阶段 · 剩余 68 槽

本批按原排程第 65–132 槽依次运行 TP。唯一正式清单是 [stage3-plan.json](stage3-plan.json)，包含任务、seed、init、官方扰动、初态指纹和步数。每回合最多 40 次模型请求，沿用原版双摄 256 策略输入及 1024 RGB-D 几何接口。TP 使用冻结的两工具、公共前缀布局和官方终局后的自动收尾。

## 从 GitHub 开跑

在 Linux x86_64 NVIDIA 机器上安装支持 CUDA 12.8 的驱动，并确保 EGL、bubblewrap、Python 3.11+、curl、tar、xz 和 uv 可用。Ubuntu 可用包名是 bubblewrap、curl、xz-utils、libegl1、libgl1。运行目录和下载目录建议放在 SSD，并预留几十 GB。协作者使用自己有 gpt-6-astra 访问权限的 Codex 登录。

```bash
git clone --branch tp-stage3-68 https://github.com/Caviarofficial/pyrua-libero-pro2-reproduction.git
cd pyrua-libero-pro2-reproduction
kit=handoff/tp-stage3
runtime="$PWD/.runtime-tp68"
out="$PWD/outputs-tp68"
bash "$kit/launch.sh" list
bash "$kit/setup.sh" "$runtime"
```

安装脚本下载固定版官方模拟器、Pi0.5、tokenizer、Python 依赖、Node 和 Codex 0.155.1。SAM3 按官方授权下载 [facebook/sam3](https://huggingface.co/facebook/sam3) 的 `sam3.pt` 到 `$runtime/weights/sam3.pt`，或把 `TP68_SAM3` 指到已有文件。已有运行环境可以跳过重装，设置后文的覆盖项。

```bash
mkdir -p -m 700 /tmp/pyrua-execution-codex-home
CODEX_HOME=/tmp/pyrua-execution-codex-home "$runtime/node/bin/node" \
  "$runtime/codex/node_modules/@openai/codex/bin/codex.js" login

bash "$kit/launch.sh" check "$runtime" "$out"
bash "$kit/launch.sh" smoke "$runtime" "$out"
bash "$kit/launch.sh" run "$runtime" "$out"
```

`check` 校验 1,043 个冻结输入和正式清单、检查模型模块导入及 CUDA，并用官方 HTTP 服务复查首槽和目录扰动槽的初态与双分辨率。它不调用上游模型。可选的 smoke 用本地模拟模型响应核对冻结 CLI 和终局回执。正式每回合在规划器启动前另核对本槽初态和扰动计划。需要断开终端时，可用 tmux 运行上述 run 命令。

## 复用现成环境

这些都是本机路径。设定后仍使用同一 `launch.sh check|run`。

| 变量 | 用途 |
| --- | --- |
| TP68_OFFICIAL | 官方 LIBERO-Pro-evaluation 安装目录，含 service-source 和 simulator-source |
| TP68_MODEL_PYTHON | 已安装模型依赖的 Python 3.11 |
| TP68_SIM_PYTHON | 官方服务 Python 3.8 |
| TP68_PI05 / TP68_SAM3 | Pi0.5 文件夹 / SAM3 文件 |
| TP68_NODE / TP68_CODEX_ROOT | Node 24.22.0 可执行文件 / 安装 Codex 0.155.1 npm 包的目录 |
| TP68_GPU | 物理 GPU 编号，默认 0 |
| TP68_PYTHON_OVERLAY | 已有运行时所需的本机补充模块目录，常规安装无需设置 |

复用环境时还需要把固定版 `paligemma_tokenizer.model` 放入 `$runtime/openpi-data/big_vision/`。下载地址和哈希在 setup.sh 与 tokenizer.sha256。官方数据、权重及登录凭据留在各自机器。第一次运行后保持仓库、运行时、输出目录绝对路径稳定。正式回执已接收的槽位会跳过。外部中断或未知用量出现时，先保留现场并查看该槽的 requests.jsonl 和 disposition.json，再处理该尝试。禁止删除已有回执或把技术尝试改成正式失败。

## 核对和回传

```bash
PYTHONPATH="$PWD" python3 "$kit/summarize.py" "$out" "$out/paired-summary.json"
```

汇总按正式完成槽配对历史 B，报告成功翻转、实际调用、缓存后费用与执行/收尾用量。历史原版仅附同槽聚合基准，不需要搬运旧录像或模型权重。回传 paired-summary.json，加上需要复盘的回合日志及录像路径。原始模型请求的未知用量单列。
