# les-win —— 把 LES（Layer-wise Expert Streaming）搬到 x86 / Windows

这个目录是 `w1/portability-gcc-windows` 分支的自证材料：三处补丁让上游的 LES 在非 Apple 主机上编译并运行，
一个门禁把"逐 token 输出一致"做成可执行断言，四份笔记记录每个数字是怎么来的、以及哪些结论被数据撤回。

## 三处补丁（不是三条 hack，各有根因）

| 补丁 | 修的是什么 | 症状 |
|---|---|---|
| `patches/patch_portability.py` | MinGW 下的可移植性（含 `preadv` 替代） | GCC 15 posix-seh 编译失败，MSVC/Apple 语义假设 |
| `patches/patch_cpu_alloc_only.py` | CPU 后端提供 alloc-only buft | LES 在 x86 上拒绝启动：找不到可分配专家槽的后端 |
| `patches/patch_les_norepack.py` | 流式时关掉 CPU 权重重排（8 行守卫） | 输出随 slot bank 宽度改变——正确性 bug，不是性能问题 |

## 门禁

`scripts/gate_ts.py` 是 R0/R1/R2/R3/R4 的可执行形式：

- **R0** 装置自检：`llama-cli --version` 起不来就退出码 5，不写报告（空输出曾经伪装成"完美一致"，判过假 PASS）
- **R1** 四个格子 × 全部 rep 的输出必须是同一字节串
- **R2** 单格自身重复性 `(max-min)/median ≤ 0.25`（九轮观测：7 轮 < 15%，2 轮 > 43%，25% 是那段空白区间的几何中点）
- **R3** 流式 PPL 必须等于常驻 PPL（`≤ 0.1%`），每条腿带自己的极差；`--ppl-text` 可换考卷（默认考卷是重复句，会退化）
- **R4** 同一格暖/冷一对必须同文本；`冷/暖比 < 0.35` 判为盘受限口径。可用内存 `< 1.5 × 常驻` 时比值不作判据

判决四态：`PASS`(0) / `FAIL`(2) / `UNCERTAIN`(3) / `PARTIAL`(4)，装置未就绪 `5`。
**UNCERTAIN 与 FAIL 必须分开**：前者是"这次测量不作数"，后者是"代码有问题"。

```bash
python scripts/gate_ts.py --selftest     # 12 个合成用例，不碰模型，秒级
python scripts/gate_ts.py --reps 2       # 完整测量（需要 D:\les 布局与 8.5 GiB 模型）
```

公共 runner 上没有模型与构建产物，所以 `.github/workflows/gate.yml` 只跑 `--selftest`：
它守的是"判决逻辑不许悄悄坏掉"，不是完整测量。

## 数字与它们的口径（引用前必读）

- **一致性只在同一构建产物内成立**：只重编译一次，输出就从 1089 字符变成 1106 字符。报告里记二进制 SHA256。
- **暖态 t/s 依赖 page cache**：32 GiB 内存装得下 7.64 GiB 专家集，所以暖态数字跨机不可比。**可比的只有冷/暖比**。
- **PPL 的绝对值连考卷一起报**：默认考卷是同一句重复（1.8184 / 1.0013），换中文散文是 18.1383。前者衡量"多久学会重复"，不能和外部 PPL 比。
- **端侧只能报区间**：内存受限时 0.8~3.0 t/s，比值不可判（`notes/04` 6.11）。

## 笔记

| 文件 | 内容 |
|---|---|
| `notes/01-build-and-baseline.md` | 旧机（i5-11400F + SATA HDD）构建、六步自检、repack 敏感度 |
| `notes/02-upstream-feedback.md` | 两条上游 issue 草稿 |
| `notes/03-nvme-and-repro.md` | NVMe 曲线、冷态四协议 31 次观测、容量曲线 |
| `notes/04-test-system-hardening.md` | 用《测试系统理论》加固测量：六元组、四态门禁、假绿复盘、R3 重复性/敏感度/考卷、R4 冷暖比与其前提 |

完整证据包（日志、CHECKSUMS、复现脚本）另行打包，`CHECKSUMS.txt` 可逐文件校验。
