# Prefill headroom: Qwen3.8-27B on 1x H200

测量对象：mixed chunked prefill 下，每个 iteration 塞进 p 个 prefill token 对 decode ITL 的影响，
以及由此得到的 prefill headroom。数据：2026-12-21，branch `lrq/linker-smoke`，加上 `mixed_prefill_tokens`
运行时开关（见第 5 节）和 SM90 GDN prefill 的序列槽上限（见第 3 节）。

## 1. 定义

一个 decode 工作负载的形状记为 (L, B)：

- **B**：当前 decode batch size（正在 decode 的请求数）
- **L**：这 B 个请求的上下文长度之和（KV token 总数）
- **p**：这个 iteration 里与 decode 行一起前向的 prefill token 数

**ITL(L, B, p)**：一个 iteration 的耗时，也就是 decode 请求在该步看到的 inter-token latency。

- ITL(L, B, 0)：纯 decode
- **o(p) = ITL(L, B, p) − ITL(L, B, 0)**：带上 p 个 prefill token 后，这一步多出来的时间，
  也就是每个 decode 请求被多拖住的时间

一个长度为 C 的 prompt 按每步 p 个 token 切块，需要 C/p 步，给 decode 带来的总拖延为

    stall(p) = C/p · o(p)

C 是常数，所以最优步长是

    p* = argmin_p  o(p) / p        （每个 prompt token 让 decode 多等的毫秒数）

**Prefill headroom** 定义为在最优步长下、不暂停 decode 时，系统能吸收的 prefill 吞吐：

    headroom(L, B) = p* / ITL(L, B, p*)        （prefill tokens/s）

对照组是 **non-mixed**（prefill 打断 decode，`mixed_prefill_tokens <= 0`）：一个 chunk c 的 prefill 单独占一步，
decode 行整步停住，每个 prompt token 的代价是 T_prefill(c)/c。

## 2. 结果

以下数字都是在 GDN prefill 改动（第 3 节）之后测的。改动前的数据和图在 [before_headcap/](before_headcap/)。

![headroom](headroom_heatmap.png)

左：headroom，第二行是它占纯 prefill 吞吐量的百分比；中：p*，括号里是代价 o(p)/p 在最小值 10% 以内的 p 范围；
右：在 p* 下 decode ITL 变慢多少。
灰格是 B × ctx 超过 KV 容量（约 1.74M token）的形状，没有测。完整数字在 [headroom.csv](headroom.csv)。

![headroom vs L](headroom_vs_L.png)

要点：

1. **B + p\* ≈ 128。** 更准确地说，p\* 是满足 B + p ≤ 128 的最大 p（实测网格步长 16）：
   B = 1/2/4/8/16/32/64 时，p\* = 112/112/112/112/112/96/64，B + p\* = 113–128。
   一个 step 的总 token 数一旦超过 128，代价就跳一截。例如 1K × 64：p 从 64 到 80，o 从 2.9 ms 跳到 4.7 ms，
   多出的 16 个 token 每个约 0.1 ms，比 compute-bound 的约 0.068 ms/token 还高。
   B300 上对应的常数约 256。拐点多半来自 GEMM：之前的 profile 里，GEMM 增量在 n 从 129 到 160 时翻倍。
   具体是哪个 kernel 配置切换，还没有确认。
   例外：64K/128K 上下文、B ≤ 4 时 p\* = 128–144（B + p\* = 129–148），长上下文的额外开销让最优点稍往右移。
2. **Headroom 约 1.8k–5.8k prefill tok/s，随 B 和 L 增大而下降。** 小 B 时约 5.5–5.8k；B 增大时 p\* 按 128 − B 变小，
   ITL(p\*) 又变大，所以下降得很明显：1K 上下文 B=32 时 4.2k，B=64 时 2.5k；16K × 64 只有 1.8k。
3. **纯 prefill（没有 decode）约 11.9k tok/s，headroom 是它的 15–48%。** 纯 prefill 取的是 non-mixed 步：decode 全部暂停，
   单独 prefill 一个 chunk。chunk 2048 时单步 172 ms，30 个形状上都在 169–178 ms 之间，与 decode 形状无关；
   chunk 1024/512/256 时分别是 11.7k/11.1k/9.9k tok/s。这些 prompt 长 4 个 chunk，prefix 中位数约 3K；
   更长的 prompt 后半段 attention 更贵，吞吐量会再低一些。
   小 B 时，边 decode 边 prefill 能保留不到一半的 prefill 能力，同时 decode 只慢 1.3 倍左右；B=64 时只剩 15–21%。
4. **在 p\* 下 decode ITL 变慢 1.11–1.49 倍。** 小 batch 时相对变慢更多，因为纯 decode 的 ITL 本身只有约 15 ms。
5. **每个 prompt token 的代价 0.035–0.061 ms，比 non-mixed 便宜 1.4–2.4 倍。** non-mixed 的代价是
   0.083–0.087 ms/token（chunk 1024/2048）。p 太小时 mixed 反而更贵：p ≤ 16 时代价超过 0.1 ms/token，
   B=64 时 p=1 要约 1.5 ms（从 decode graph 切到 mixed 路径的固定开销）。

![cost](cost_per_token.png)

代价曲线 o(p)/p 的形状：
- 小 p 时由固定开销主导，按 1/p 下降。
- B + p ≤ 128 时，GEMM 仍处在 weight-bound，多加的 token 几乎不花钱，所以出现谷底。
- 越过 128 后转为 compute-bound，趋近 non-mixed 的约 0.085 ms/token。

128K 上下文的形状在 p ≥ 64 时比 1K 贵，B 越小差距越大，而且随 p 呈锯齿状。长上下文 decode 行在 mixed（extend）路径上的
attention 更贵，具体多贵取决于 kernel 配置。

## 3. GDN prefill 改动：SM90 的序列槽上限

**问题。** prefill CUDA graph 的每个 bucket 有 max_seqs = min(bucket token 数, 128) 个序列槽。SM90 上的 FlashInfer GDN prefill
kernel 为每个 (序列槽, head) 启动一个 CTA，空槽也要启动后退出。mixed 步里通常只有 1 个 prefill 序列，
其余 64–127 个槽全是空跑，48 层累计 0.8–1.9 ms。SM100 用的是 persistent kernel，CTA 数和槽数无关，所以 B300 上没有这个问题。

**改动。** chunked rule（FlashInfer prefill）在 SM90 上最多给 16 个序列槽，只放 prefill 序列；decode 行走 recurrent tail，
不占这 16 个槽。prefill 序列超过 16 的 batch 整步走 eager，通过 backend 的 `can_run_prefill_cuda_graph` /
`vote_prefill_cuda_graph` 判断（DP 下各 rank 一致）。kernel 微基准：1 个 prefill 序列时，8 个槽和 16 个槽的耗时相同。

**效果**（同样 30 个形状，同样的测量配置）：

| | 改动前 | 改动后 |
|---|---|---|
| 每个 prompt token 的代价 o(p\*)/p\* | 0.044–0.066 ms | 0.035–0.061 ms（中位数降 17%，最多降 23%） |
| p\* | 96–192，基本与形状无关 | 64–144，B + p\* ≈ 128 |
| headroom | 2.9k–6.3k tok/s | 1.8k–5.8k tok/s |

改动后 headroom 的下界反而降了，是因为 p\* 按 128 − B 变小了，并不是代价变高。比如 1K × 64：
每 token 代价从 0.057 降到 0.044 ms，但 p\* 从 192 变成 64，headroom 从 5.7k 变成 2.5k。
改动前 B=64 的 p\*=192，是因为那时空槽最多、padding 开销最大，把代价曲线顶歪了。

attention 那块也查过：mixed 步里 decode 行和 prefill 一起走 fa3 varlen，和拆成两次调用相比，每层差别在 ±30 µs 以内，
拆开大多更慢。所以没有改（B300 上 trtllm_mha 的情况不同）。

## 4. 拟合的 ITL 函数

全部为毫秒，L 为 token 数，c = L/B/1e5（每请求上下文，单位 100K token），n = B + p（一个 step 的总 token 数），
relu(x) = max(x, 0)：

    ITL(L, B, 0) = 14.86 + 0.1175·B + 0.889·L/1e5

    ITL(L, B, p) = ITL(L, B, 0) + o(p; B, c),   p ≥ 1
    o(p; B, c)   = 0.604 − 0.0146·B + 0.0201·relu(B − 16)                 # 切到 mixed 步的固定开销
                 + Gp(p)                                                   # 按 prefill token 计的开销
                 + Gn(B + p) − Gn(B)                                       # GEMM 拐点，按总 token 数计
                 + c·(0.0062·min(p, 128) + 0.0121·p)                       # 长上下文 decode 行在 mixed 路径上的额外开销

Gp 和 Gn 都是从 0 开始的连续分段线性函数。各段斜率（每多一个 token 的边际毫秒数）：

| Gp：p 段 | 1–16 | 16–64 | 64 以上 |
|---|---|---|---|
| ms/token | 0.091 | 0.021 | 0.035 |

| Gn：n 段 | ≤ 128 | 128–192 | 192–256 | 256–512 | 512–768 | 768 以上 |
|---|---|---|---|---|---|---|
| ms/token | 0 | 0.027 | 0.037 | 0.054 | 0.097 | 0.052 |

比如 p > 64 且 n 在 128–192 之间时，每多一个 prefill token 的边际开销是 0.035 + 0.027 = 0.062 ms。
原始系数见 [itl_fit.json](itl_fit.json)，求值代码是 [fit_itl.py](../fit_itl.py) 里的 `predict()`。
所有项对参数都是线性的，用一次加权最小二乘拟合（权重 1/ITL）。

拟合精度（30 个形状、840 个点）：ITL 相对误差中位数 1.6%，p95 6.5%，最大 14.4%；纯 decode 最大 3.1%。
o(p) 的绝对误差中位数 0.46 ms，p95 4.2 ms。误差主要在两处：
- 128K 上下文、p=192/768 附近：mixed 步的 attention kernel 配置有跳变，平滑模型拟合不了。
- p ≤ 4、B ≥ 32 时的固定开销：比如 B=64、p=1 实测约 1.5 ms，拟合只有约 0.7 ms。这一段离 p\* 很远，不影响 p\* 和 headroom。

![parity](fit_parity.png) ![decode](decode_itl.png)

**用拟合函数算出的 p\* 正好是 128 − B**（B = 1…64 时依次为 127/126/124/120/112/96/64），落在实测的 10% 范围内；
拟合给出的 headroom 与实测相差在约 10% 以内（headroom.csv 的 `p_star_fit` / `headroom_fit_tok_s` 列）。
拟合函数可以直接作为调度器里的代价模型。

## 5. 测量方法

**运行时开关。** `/set_internal_state` 新增 `mixed_prefill_tokens`（只在 `--enable-mixed-chunk` 下可用）：

- p ≥ 1：每个 mixed 步恰好塞 p 个 prefill token（上限是 chunked_prefill_size − B）
- p ≥ chunked_prefill_size：等同默认行为（chunk − B）
- p ≤ 0：关掉 mixing，prefill 单独成一步、打断 decode

```bash
curl -s localhost:30000/set_internal_state -H 'Content-Type: application/json' \
  -d '{"server_args": {"mixed_prefill_tokens": 128}}'
```

**服务配置。** 一张 H200 起一个 server，全程不重启（两张卡各跑一部分上下文）。完整命令见
[server_cmd.txt](server_cmd.txt)。相对 cookbook 的 H200 部署，改动了这些参数：`--enable-mixed-chunk`、
`--chunked-prefill-size 2048`、`--disable-radix-cache`（每个 prefill token 都真的计算）、
`--kv-cache-dtype fp8_e4m3`、`--max-running-requests 80 --max-mamba-cache-size 96`、FPM telemetry、
`SGLANG_ENABLE_GDN_PREFILL_GRAPH_EXTEND=1`（prefill CUDA graph 内跑 GDN），以及
`--sampling-backend pytorch`（只是绕开本机的 FlashInfer JIT 工具链问题）。attention 后端用默认的 fa3。

**负载形状。** 每请求上下文 ∈ {1K, 4K, 16K, 64K, 128K}，B ∈ {1, 2, 4, …, 64}，要求 B × ctx ≤ 1.1M，共 30 个形状。
对每个上下文，decode 流一直保持存活，B 从小往大逐步加请求，所以每个上下文只需要填充一次。

**每个形状上的测量**（[profile_itl.py](../profile_itl.py)）：

1. 先取 12 个纯 decode 步
2. 对每个 p，设置 `mixed_prefill_tokens=p`，发一个长 p·K、`max_new_tokens=1` 的 prompt，
   恰好产生 K 个“B 个 decode 行 + p 个 prefill token”的 mixed 步。丢掉每组前 2 步
3. 设置 `mixed_prefill_tokens=-1`，在 chunk ∈ {256, 512, 1024, 2048} 下各发一个 4 chunk 长的 prompt，
   得到 non-mixed 的 prefill 单步耗时

一共跑了两轮：

- 粗扫：p ∈ {1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048}，K=12
- 细扫（p* 所在区域）：p ∈ {48, 64, 80, …, 256, 320, 384}，K=24

两轮合计每张卡约 13 分钟（填充上下文的时间也算在内）。

**计时。** 每一步的时间取自 ForwardPassMetrics 的 `wall_time`，即这一步前向在 GPU 上的耗时（CUDA event）。
步的类型按内容判定（prefill token 数、decode 行数），不依赖阶段标签。

**基线。** 同一个 L 下，纯 decode 的 ITL 在两轮之间会漂移 1–2 ms，和小 p 时的 o(p) 一样大。
所以每个 mixed 步都和它所在 p 组前后 ±3 s 内的纯 decode 步比较（相邻两个 prompt 之间总有几个纯 decode 步），
再把两轮的 o(p) 合在一起取中位数（[itl_table.py](../itl_table.py)）。

**复现：**

```bash
# server：prefill_headroom/launch_server.sh（或 server_cmd.txt 中的命令），带上 GDN graph-extend 环境变量
python prefill_headroom/profile_itl.py --url http://127.0.0.1:30000 --run-dir <run> \
    --out <out>/g0 --ctx 131072 4096 1024
python prefill_headroom/profile_itl.py ... --p-grid 48 64 80 96 112 128 144 160 176 192 208 224 240 256 320 384 \
    --nonmixed-chunks --k 24          # 细扫
python prefill_headroom/itl_table.py --runs <out>/g0 <out>/g1 ... --out <ana>
python prefill_headroom/fit_itl.py --points <ana>/itl_points.csv --out <ana>   # 需要 numpy、matplotlib
```

## 6. 注意事项

- ITL 指 GPU 前向时间。开着 overlap scheduler 时，客户端看到的 ITL 还会多出调度的 CPU 开销，本次没有测。
- 喂入的 prompt 长 p·K，p\* 附近 prefill 自身的 prefix 最长约 3K，这部分 attention 已经包含在测到的 o(p) 里。
  更长的 prompt，后面几块还会多出 p × prefix 的 attention 开销，本次没有建模。
- 只测了 TP=1、fa3、graph-extend 开启这一种配置。p* 处在 GEMM 从 weight-bound 转向 compute-bound 的拐点，
  换 GPU 或量化方式后需要重测。
- 一个 step 里 prefill 序列超过 16 个时（比如很多短 prompt 一起 prefill），这一步会走 eager。
  本次测量每步只有 1 个 prefill 序列，没有覆盖这种情况。
