# LIBERO-Pro2.0 上的 Pi0.5 独立短测

**优先复查相机移动后的抓取和放置。** 作者已公开的完整 PyRUA Long 评测中，相机移动让 4 个原本成功的回合耗尽步数。本次独立运行了同一方案中的底层 Pi0.5，选到的 Object 1 和 Long 2 共 4 对，在无扰动下全部成功，在相机移动后全部超时。Long 2 的两个初态都打开了炉子，剩下的放壶子目标一直没有完成。

## 本次实测

控制器为固定版 Pi0.5，直接接收官方任务指令、机械臂状态和两路 256 × 256 图像，每次输出 5 步动作。共完成 14 个独立回合、4,517 个环境步、907 次模型推理。每行采用清单中的场景种子和初态，重复使用的 BASE 在下面两种 Object 1 对照中各列一次。每个格子的两个结果按表中种子顺序排列，括号中为环境步数。

| 任务与干扰 | 种子 / 初态 | BASE | 干扰条件 | 干扰触发步 |
| --- | --- | --- | --- | --- |
| Object 1，奶油奶酪入篮，D07 相机移动 | 142/0、143/1 | 成功（128）、成功（129） | 超时（280）、超时（280） | 34、32 |
| Object 1，D18 物体掉落 | 142/0、143/1 | 成功（128）、成功（129） | 成功（164）、成功（167） | 67、66 |
| Long 2，开炉并把摩卡壶放上炉，D07 相机移动 | 144/2、145/3 | 成功（259）、成功（267） | 超时（520）、超时（520） | 44、42 |
| Long 8，把两把摩卡壶放上炉，D10 帧冻结 | 144/2、145/3 | 超时（520）、成功（418） | 成功（452）、成功（413） | 100、95 |

### 失败发生的位置

- **Object 1 的相机移动打断了抓取。** 两个初态的 BASE 和 D07 最初给出相同动作。移动触发后，第 35 步送入的两路图像首次变化，模型给出的五步动作也首次变化。当时机械臂状态输入仍相同。D07 轨迹中，每五步记录一次的奶酪中心坐标始终留在起点，两个回合均未入篮。
- **Long 2 卡在放壶。** D07 下，动作都到第 45 步才与 BASE 分开，对应的机械臂状态输入到第 50 步才分开。炉子分别在第 89、84 步打开，此后一直开着。到第 520 步，两个回合都没有满足“摩卡壶在炉上”的官方条件。BASE 在第 97、104 步开炉，随后分别在第 259、267 步完成放壶。
- **Object 1 能从本次掉落中恢复。** 两次都有官方的目标落地事件，随后模型重新完成入篮。与各自 BASE 相比，多用了 36、38 步。
- **Long 8 没有出现帧冻结导致的成功转失败。** 144/2 的 BASE 只放好了 2 号壶，冻结条件下则两把都放好了。145/3 两边都成功。每种条件只有两个初态，无法据此断言冻结能提高成功率。

## 完整 PyRUA 的已有证据

作者公开的 60 个 Long 回合覆盖 10 个任务、每个任务 2 个初态和 3 个条件。BASE 成功 9/20，D07 成功 5/20。4 个由成功转失败的回合全部到 520 步超时，没有反向翻转。D10 与 BASE 均为 9/20，其中 1 对由成功转失败，另 1 对反向变化。在两侧都成功的 8 对里，6 对在 D10 下耗步更多，配对步数差的中位数为 +36.5。作者的 Long 2 使用 142/0、143/1，本次 Long 2 另用 144/2、145/3。[作者的逐回合记录](https://github.com/Caviarofficial/pyrua-libero-pro2-reproduction/blob/f5809765f018909b24eb67e25b1f762ed44efbc9/handoff/pro2-full-20261213/prior/Long%2060%20%E5%9B%9E%E5%90%88%E6%AD%A3%E5%BC%8F%E7%BB%93%E6%9E%9C.md)

本次 14 回合单独测量 Pi0.5，运行时没有调用 PyRUA 规划器和 SAM3。完整 PyRUA 在这些新行上的正式成绩仍为 0 个回合。原机复查可先看视角变化后，规划器和分割工具能否帮助模型重新定位奶酪或把壶放上炉。[上游 issue #1](https://github.com/Caviarofficial/pyrua-libero-pro2-reproduction/issues/1)

## 核验与复现

每种干扰与同任务、同初态的 BASE 配对，初态指纹与已验收的清单一致。每回合都将 Pi0.5 随机数种子重设为该场景种子，以便比较触发前后的动作。八对比较的首次图像和动作差异都出现在扰动触发时或之后。每回合记录官方成功/截断裁决、子目标状态变化、实际触发步、五步动作、观察输入摘要。几何位置仅用于事后诊断。

独立推理使用 RTX 3090、PyTorch 2.7.0+cu128 和作者冻结的 RPent/RLinf 推理代码。权重来自固定提交，SHA-256 为 `4d9089c941793f170b625c2ed0ac7a3aa09b6f103e52dbbc82e67301529d6683`。检查了全部 812 个 checkpoint 张量的形状，并核实词嵌入与已载入的输出层共享参数。[Pi0.5 权重版本](https://huggingface.co/RLinf/RLinf-Pi05-LIBERO-130-fullshot-SFT/tree/6222623f635769bfc73c9472e29fab9b7fd8e027)

[逐回合 SHA-256 和配对复核](verified.json) · [复核脚本](audit_results.py) · [闭环执行脚本](paired_rollout.py) · [推理入口](policy_server.py)

## 复核与重跑

在本目录用 Python 3 运行 `python3 audit_results.py`，复核已提交的 14 份回执和配对结果。脚本只依赖标准库。完整 PyRUA 的短测入口见[短测说明](../短测.md)。

重跑独立对照时，使用[上级目录的运行环境](../README.md)。在模拟器环境中设置 `LIBERO_EVAL_ROOT`、`LIBERO_CONFIG_PATH`、`FROZEN_LIBERO_UTILS`，分别指向官方评测根目录、模拟器配置目录和冻结的 `rlinf/envs/libero/utils.py`。在推理环境中配置 RPent、RLinf、OpenPI 的导入路径，将 `PI05_CHECKPOINT_PATH` 指向含模型和归一化统计的目录，`OPENPI_DATA_HOME` 指向包含 `big_vision/paligemma_tokenizer.model` 的目录。通过 `CUDA_VISIBLE_DEVICES` 选择空闲显卡。

```bash
export PI05_OUTPUT="$PWD/../../../results/pi05-only"
export JAX_PLATFORMS=cpu TORCH_COMPILE_DISABLE=1 TORCHDYNAMO_DISABLE=1
bash run-sim.sh --all --policy-command "$POLICY_PYTHON" "$PWD/policy_server.py"
python3 audit_results.py
```

`POLICY_PYTHON` 为推理环境解释器的绝对路径。两台机器分工时，可将 `--policy-command` 后的命令换成 `ssh -T host /path/to/policy-launcher.sh`，由远端脚本设置推理环境并启动 `policy_server.py`。回合按行保存，重复运行会跳过已有终局。新的独立试验应使用新的输出目录。
