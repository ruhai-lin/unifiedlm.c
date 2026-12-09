# UnifiedLM-40M：参考模型研究日志

目标：在 TinyStories 上把一个约 40M 的 UnifiedLM 做到能打过 llama2.c 的 stories42M，包括语言建模、训练效率和推理效率；先把这个模型做到极致，再扩大规模和设计 LPU。日志按时间追加，每条都给出可复现的命令和数字。

## 参考架构

数学定义沿用冻结的 UnifiedLM（`model.py`）：ReLU² 地址（带空槽质量的归一化）、逐 cell 先验质量 w、逐 block 共享遗忘率 λ、原后验公式。

| 超参数 | 值 |
|---|---:|
| 隐藏维度 d（= key 维 = value 维） | 512 |
| 每 block 记忆格子数 M | 2048 |
| block 数 L | 10 |
| 地址前的因果深度卷积宽度 | 4 |
| 权重共享（embedding = LM head） | 是 |
| 默认上下文 | 1024 |
| 参数（32K 词表） | 40,044,062（主干 23,660,062） |

训练配方只为可复现而固定，不属于架构定义：λ 初始遗忘时长 128，每格先验初值 4，AdamW (0.9, 0.95)，权重衰减 0.1（μ 不衰减），梯度裁剪 1.0，BF16，每步 131,072 token，WSD（线性预热、恒定、最后 20% 线性降到 0）。

## 对手：llama2.c 的官方模型

数据、分词和验证方式与 llama2.c 完全相同：Llama 2 的 32K 分词，每篇故事前加 BOS，50 个 shard 共 1.025B token，shard 0（2,066 万 token）是验证集，训练时随机取对齐到 1024 的片段。

统一评测 `research/eval_full.py`：验证 shard 上 llama2.c 的 val loader 能产生的全部片段（1024 token，不重叠），FP32 不开 TF32。官方报告的是 100 个随机 batch 的均值，这里是全部片段的均值。

| 模型 | 参数 | 上下文 | 统一评测 val loss | README |
|---|---:|---:|---:|---:|
| stories15M | 15.19M | 256 | 1.0710 | 1.072 |
| stories42M | 41.69M（主干 25.31M） | 1024 | 0.8475 | 0.847 |
| stories110M | 109.53M | 1024 | 0.7608 | 0.760 |

stories42M 的训练预算（从 checkpoint 的 config 读出）：每步 131,072 token，lr 5e-4、余弦衰减到 20 万步，最佳点在 164,000 步，约 21.5B token，相当于把 TinyStories 看了约 21 遍。

## 日志

### 2026-12-09

**训练吞吐（RTX 3090 Ti，BF16，torch.compile，T=1024）。** 参考模型 91K tok/s（micro-batch 16，峰值 10.7 GiB）；llama2.c 形状的 Llama-42M 199K tok/s（micro-batch 32）。按 FLOP 算，参考模型每 token 约 420 MFLOP，Llama-42M 约 275 MFLOP；差距的大头在快速记忆：分块形式里块间状态的读和写每 token 各需 M·d 次乘加，与块长无关，和静态读取一样贵。

**训练时的稀疏结构**（`research/sparsity.py`，100M token 时的 checkpoint，8 个验证窗口）。地址密度 8.8%（每 token 平均 180 个 cell）；稠密分数 q·k 里只有 1.3% 是非零乘积；但 16 token × 64 cell 的块没有一个全零，64 个 token 内用到的 cell 占 70% 到 98%。所以训练时没有可让张量核跳过的块结构，稀疏 kernel 难以胜过稠密 GEMM。

**快速记忆的二次形式**（`research/quad_memory.py`）。fast = ((q kᵀ) ∘ D) v，D 是衰减掩码；对每 block 一个 λ 是精确的。二次形式每 token 约 T(M+d)/2 次乘加（跳过对角线以上的块），分块形式约 4Md + C(M+d)，所以 T < 4Md/(M+d)（参考形状是 1638）时二次形式更省。Triton 实现与 FP64 参考的相对误差和现有分块 kernel 相同（dr 2.1e-3、dv 3.1e-3、dg 1.0e-2、dw 1.9e-3）。

**CPU 推理**（`run.c`，i7-13700KF，`make runomp`，约 1000 个位置的逐 token 处理）。新增精确稀疏执行 `-e sparse`：每 block 只读写地址非零的 cell，快速证据 S = U − wμ 和 n 按时间戳惰性衰减，与稠密递推逐 token 一致（`test_all.py` 在 50% 和 18% 地址密度下核对）。

| 线程 | llama2.c stories42M | UnifiedLM 稠密递推 | UnifiedLM 精确稀疏 |
|---:|---:|---:|---:|
| 1 | 148 tok/s | 134 | 144 |
| 8 | 378 | 365 | 493 |
| 16 | 327 | 285 | 452 |

（UnifiedLM 用的是 100M token 时的 checkpoint，速度与权重取值无关。）剩下的稠密部分是每 block 的 key 扫描（10 个 block 共 42 MB FP32）和所有模型都有的 LM head（65.5 MB）。

**训练时间去哪了**（干净的 GPU1，B=16，`research/prof_ref.py`、`research/prof_step.py`）。快速记忆改用二次形式后，整步吞吐：

| M | 分块形式 | 二次形式 | 提升 |
|---:|---:|---:|---:|
| 2048（B=16） | 91.5K tok/s | 123.0K | 1.34 倍 |
| 4096（B=16） | 52.3K | 75.6K | 1.45 倍 |
| 8192（B=8） | 27.7K | 41.9K | 1.51 倍 |

同卡同 batch 的 Llama-42M 是 179K（B=32 时 199K）。编译后一步的 CUDA 时间（参考形状）：UnifiedLM 132.5 ms，其中 GEMM 55.5、inductor 融合的逐元素与归约 29.5、快速记忆的 apply 13.5 和 scores 6.0、统计量 18.6、优化器 3.0；Llama-42M 91.0 ms，其中 GEMM 62.0、FlashAttention 9.1、逐元素 15.6。UnifiedLM 的 GEMM 反而更少，多出来的时间主要是 (B,T,M) 大小的 fp32 中间量（地址归一化 r、统计量 q、c 及其梯度）在显存里反复读写：每个 block 每步约 3.5 GB，统计量 kernel 已经跑到约 800 GB/s 的带宽上限。下一步是把地址归一化和统计量融合，只在显存里留下 bf16 的 s、q、k，预计每步省约 20 ms。

**融合地址归一化、统计量和快速读取**（`kernel.fused_address_memory`，`model.py` 默认使用）。参考形状整步 137K tok/s（119.5 ms/步），比未融合的二次形式快 11%，比最初的分块实现共快 1.50 倍；同卡同 batch 的 Llama-42M 是 179K，差距从 2.0 倍缩到 1.3 倍。从 key 分数 s = Ku + b 一步到 (q·w, fast)：一个行 kernel 求 Z = ε + Σ relu(s)²，一个时间扫描 kernel 只写出 bf16 的 q、k、q·w 和每个块起点的 n；反向按块重算 r、k、n、c、q，最后一个行 kernel 做归一化的反向。fp32 的 r、q、c 及其梯度不再进出显存。与未融合路径在 BF16 下梯度差不超过 1.3e-3，FP64 整模型梯度测试四种组合都通过。

快速读取的二次形式已经接近张量核峰值：每 block 的 apply 约 86 GFLOP、1.35 ms（约 64 TFLOPS），scores 约 43 GFLOP、0.6 ms。剩下能省的只有 FLOP 本身。反向里 dq = dP·K、dk = dPᵀ·Q 的输出只有地址非零处（约 9%）真正被用到，但 64×64 的输出块没有全零的，参考形状下按块跳过最多省约 1.4 倍；M=16K 时 64 个 token 的并集只占约 20%，这条路才值得做。

**GPU 递推解码**（`research/infer_gpu.py`）。v1 用 `nonzero` 和花式索引，每步每 block 两次主机同步，batch 1 只有十几 tok/s。v2（`FastDecoder`）没有主机同步：每 block 一个压缩 kernel 在核内求出精确的支撑列表（不截断到 top-A），一个标量 kernel 算衰减、n、τ 和读出系数，一个行 kernel 按 (序列, d 切片) 更新和读取状态行；整步用 CUDA graph 回放。与 `forward_recurrent` 的 logits 最大差 2e-5（FP32）。并行预填充用训练 kernel 处理提示，再用一个 GEMM 求出每个 cell 的 S、n 留给解码；预填充（bf16）加解码与精确递推的相对误差 2.3e-4。对照的 Llama 解码同样做成 CUDA graph（静态 K/V cache 加长度掩码），与 eager 版逐位一致。吞吐扫描见下一条。

**学习率探针（300M token，WSD，2048 个验证窗口）。** 8e-3：1.1344；2e-3：1.1559。短预算下更大的学习率更好；正式训练用的 4e-3 在两者之间，稳定期里 8e-3 在 1500 步以后反而略差，所以长预算暂不改。

**训练时的零能不能被张量核利用：不能（参考形状）。** 在 100M token 的 checkpoint 上（16 个验证窗口留作测试，另外 48 个用来拟合 cell 的顺序），按自然顺序、按激活频率排序、按共同激活做谱聚类再排序三种方式重排 cell，16 token × 64 cell 的块全零的比例分别是 0、约 1%、0 到 3.6%（多数 block 为 0），连 16×16 的块也只有 0 到 12%。ReLU² 的精确零在 token × cell 平面上是非结构化的，块稀疏的训练 kernel 没有可跳的工作，训练继续用稠密 GEMM。

**同配方、各自调好学习率的 300M token 对比。** Llama-42M（llama2.c 形状）：1e-3 1.0800、2e-3 1.0641、4e-3 1.0576；UnifiedLM：2e-3 1.1559、4e-3 1.1414、8e-3 1.1344。最好对最好，UnifiedLM 差 0.077。

**差距在哪里**（`research/diagnose_gap.py`，256 个验证窗口逐 token 比较，UnifiedLM 8e-3 对 Llama 4e-3）。总体差 0.079，但几乎全部来自对上下文的使用：

| 类别 | 占 token | UnifiedLM 多出的 loss |
|---|---:|---:|
| 故事的前 8 个 token | 3.8% | +0.004 |
| 故事位置 8–32 | 11.2% | +0.037 |
| 故事位置 32–128 | 42.2% | +0.081 |
| 故事位置 128–512 | 30.1% | +0.104 |
| 目标 token 在本故事里第一次出现 | 50.5% | +0.085 |
| 重复，上次出现在 1–7 个 token 前 | 5.5% | +0.038 |
| 重复，8–31 前 | 25.0% | +0.055 |
| 重复，32–127 前 | 17.3% | +0.091 |
| 重复，128 个 token 以前 | 1.7% | +0.247 |

没有上下文时两者一样好，所以逐 token 的"FFN"能力不是问题；差距随故事位置增大，远距离重复最差。对应的内部量（2B 主训练在 1.31B token 时）：各 block 学到的遗忘时长只有 15 到 123 个 token，读出质量里动态记忆的份额只有 1.7% 到 12%。也就是说，现在的 UnifiedLM 主要像一个带短程联想记忆的 FFN；在 TinyStories 这种依赖人物和情节回指的数据上，注意力的精确检索占了上风。
