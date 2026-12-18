# 上游反馈清单（LES / llama.cpp-omni）

基座：`tc-mb/llama.cpp-omni` @ `76819dd`，本清单基于 `w1/portability-gcc-windows` 分支的 Windows/MinGW x86 实测。
模型：`MiniCPM5-15B-A2.5B-Q4_K_M-les.gguf`（layout_version 1 / expert_major_packed / 27 个路由层 / 160 专家 / top-16）。

两条都可以独立提交，第一条是正确性问题，第二条是可观测性问题。

---

## A. 开 repack 时，贪心输出会依赖 decode cache 宽度

### 现象

同一份权重、同一组采样参数（greedy、seed 固定），只改 decode 缓存的宽度，生成文本就不同；两个版本各自完全可复现。

```
LLAMA_MOE_DECODE_WINDOW=48 LLAMA_MOE_LOOKAHEAD_PREFETCH=1 LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH=16 \
LLAMA_MOE_LOG_EVERY_STEP=1 \
llama-cli -m MiniCPM5-15B-A2.5B-Q4_K_M-les.gguf \
  -p "The sky is" -c 1024 --temp 0 --seed 42 -n 128 -t 6 -b 512 \
  --no-jinja --chat-template chatml --no-warmup --moe-slot-bank 64
```

- `DECODE_WINDOW=48`（bank 64）与 `DECODE_WINDOW=32`（bank 48）两次输出在**第 498 个字符**处分叉。
- 两个配置**各跑 3 次**，各自逐字符一致，所以不是异步 IO 抖动。
- 加 `--no-repack` 之后，cache 32/48、预取深度 0/8/16/24、窗口 32/48/64、n_ctx 512…2048 全部与常驻基线逐字符一致（128–256 token 贪心）。

### 期望

greedy + 固定 seed 下，缓存容量只应影响速度，不应影响输出。

### 根因（我们的判断）

流式专家张量走 `CPU_ALLOC_ONLY` buft，本身不被重排；但 `make_cpu_buft_list()` 的调用顺序是 `ACCEL → host → extra bufts(repack) → CPU`（`src/llama-model.cpp:854-913`），repack 排在 CPU 之前。

当预取的 slot 尚未就绪时，路径会回落到普通 `get_tensor()`，取到的是**重排后的副本**；而命中时读到的是 **slot 里由 preadv 直接填入的原始行**。同一专家的同一行因此有两种地址对齐，SIMD 归约顺序随之不同，产生 LSB 级差异。缓存宽度决定两条来源的混用比例，所以输出"依赖 cache 宽度"。

`--no-repack` 消除了这个组合，说明差异完全来自布局而不来自读写正确性。

### 建议

任选其一：

1. 流式模式（`params.moe_slot_bank > 0`）时强制关闭 CPU 权重重排。我们的补丁就是这一条，8 行，不改任何非流式路径：

```cpp
const bool les_streaming = params.moe_slot_bank > 0;
pimpl->cpu_buft_list = make_cpu_buft_list(devices,
    params.use_extra_bufts && !les_streaming, params.no_host);
```

2. 或者让 slot 未命中时的回落读强制走原始文件（不经 repack 副本），保留 repack 的速度收益。

我们倾向 1：repack 只是内存布局换速度，而被它影响的是"必须可复现"的输出，代价不对称。

### 影响面

- 任何做 A/B 缓存实验的脚本，只要默认开 repack，测出来的文本差异会被误判成缓存策略的效果。
- 组织上更麻烦的一点：这个缺陷不报错、不掉速，只有逐 token 比对才会暴露。

---

## B. `bytes / steps` 把 prefill 的批次算进 decode 步数

### 现象

```
LLAMA_MOE_DECODE_WINDOW=24 LLAMA_MOE_LOG_EVERY_STEP=1 \
llama-cli -m ...-les.gguf -p "The sky is" -c 1024 --temp 0 -n 24 --ignore-eos \
  --no-jinja --chat-template chatml --moe-slot-bank 24
```

- 日志报 `miss/layer (avg over 37 steps)`，而 `-n 24` 实际上只有 23 个 decode 步。
- 换成 `--moe-slot-bank 32`，同样的 `-n 24` 报 `avg over 23 steps`。
- 结果：bank 24 的 `bytes/steps` = 340.4 MiB/token，bank 32 = 650.9 MiB/token——**容量更小反而"更省"**，与 LRU 直觉相反。

### 期望

`steps` 只统计 decode 步；或者至少把 prefill 与 decode 的读取量分开报。

### 根因

阶段判定用的是批宽，不是调用来源：

```cpp
// llama-moe-slot.cpp:2836-2846
if (layer == pimpl->first_moe_layer) {
    if (pimpl->cur.n_layers > 0) {
        pimpl->flush_ubatch(pimpl->cur.n_tokens <= 1 ? "decode" : "prefill",
            pimpl->cur.n_tokens <= 1 ? pimpl->n_decode_step : pimpl->n_prefill_ubatch);
    }
    if (n_tokens <= 1) {
        pimpl->n_decode_step++;
        pimpl->miss_per_layer_steps++;   // 只有这条会进 "avg over N steps"
    } else {
        pimpl->n_prefill_ubatch++;
    }
```

`n_tokens <= 1` 就记一次 decode 步。只要 prefill 的 ubatch 因为 bank 偏小被拆成单 token 批次，这些批次就会被算成 decode 步，而 `total[final]` 的 `miss` / `bytes` 是全量累计——分子含 prefill、分母只按一批算，于是 `bytes/steps` 系统性偏低。

`--moe-slot-bank ≥ 32` 时 prefill 能按原批宽下发，步数回到 23，两者才重新对齐。

### 建议

- 用**调用来源**判定阶段（是否来自 decode 的 `process()` 路径），不要用 `n_tokens <= 1`——后者在批被拆小时会漂；
- 或者给 `stats` 增加 prefill / decode 两组独立计数，`log_io()` 分两行报；
- 至少要能在日志里区分"这 37 步里有几步来自 prefill"，否则外部脚本无法自行校正。

### 影响面

做容量-命中率曲线时，小 bank 档会被算成"最优"，从而把一个明显的负收益配置推荐给用户。我们在第一版矩阵里就踩了这个坑，靠"结果与直觉矛盾"才回头查日志发现。

---

## 附：另外两条已记录的小问题

- `pfhit` / `pfpred` 恒为 0，实际预取贡献只能用 `pfcached` 与总命中率间接推。
- 文档提到的 `analyze_hits.py` 在仓库里不存在。
- 配置非法时（bank 不足 + 预取 + 窗口）只打一行 `绑定失败，回退到共享 bank（窗口关闭）`，随后**全程 miss 照跑**，不报错。
