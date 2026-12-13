# PyRUA-Lean × LIBERO-Pro2.0 全量复现

Spatial、Object、Goal、Long 共 1,688 个官方变体，每变体 4 组 seed / init，合计 **6,752 回合**。其中 **1,356 回合**为官方 held-out 主表。原版 PyRUA-Lean B 通过独立桥接进入官方模拟器。

- [14 回合强干扰短测方案](handoff/pro2-full-20261213/短测.md) · [Pi0.5 独立实测与回执](handoff/pro2-full-20261213/pi05-only/README.md)
- [扩大化方案](handoff/pro2-full-20261213/扩大化方案.md)
- [换机和启动步骤](handoff/pro2-full-20261213/README.md)
- [全量清单](handoff/pro2-full-20261213/全清单6752.json) · [held-out 清单](handoff/pro2-full-20261213/held-out清单1356.json)

仓库包含评测代码、独立桥接、清单、已验收证据、冻结源码和核对记录。当前 39 行具备无模型证据，其余行按扰动机制补齐验收后释放。GPU 环境、权重与目标机 Codex 登录按换机说明配置。
