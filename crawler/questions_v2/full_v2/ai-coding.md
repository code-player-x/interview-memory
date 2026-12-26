# AI Infra 手撕与编程

> 题目数量：**28** ｜ 渲染时间：自动 ｜ 源：authored/ai-coding.jsonl

---

## 1. 手撕代码：使用 PyTorch 实现多头注意力机制（Multi-Head Attention, MHA）前向计算，完成 Q/K/V 线性投影、多头切分与转置、缩放点积注意力计算、多头拼接（contiguous().view）及输出投影？

> 原题 ID：`q6026`

**高频程度**：★★★★★

**考察点**：PyTorch 手撕多头注意力机制（MHA）前向计算，重点考察 Q/K/V 线性投影、维度切分与转置（B, H, L, D_k）、缩放点积注意力、Mask 处理、contiguous().view 拼接及时间/空间复杂度分析。

**回答框架**：

1) 核心结论：先概括 MHA 的四步数据流与张量形状演变 `(B, L, D) -> (B, H, L, D_k) -> Attention -> (B, L, D)`；2) 完整代码实现：写出边界完整、支持 Padding/Causal Mask 与 Dropout 的标准 PyTorch `nn.Module`；3) 关键细节拆解：解释为何除以 $\sqrt{d_k}$、为何拼接前必须 `contiguous()`；4) 时间/空间/访存复杂度分析与工程优化（QKV 融合与 SDPA）。

**参考回答**：

**回答：**

多头注意力机制（Multi-Head Attention, MHA）的核心思想是将 $d_{\text{model}}$ 维特征线性投影到 $H$ 个独立的低维子空间（每个头维度 $d_k = d_{\text{model}} / H$），并行执行缩放点积注意力以同时捕获不同位置、不同语义子空间的依赖关系，最后拼接所有头的输出并经输出线性层融合。

核心张量形状变换链路为：$(B, L, D) \xrightarrow{\text{Proj+Split}} (B, H, L, d_k) \xrightarrow{\text{SDPA}} (B, H, L, d_k) \xrightarrow{\text{Transpose+Contiguous+View}} (B, L, D)$。

**详细展开：**

**1. 完整可运行 PyTorch 实现**

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0, bias: bool = True):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # Q, K, V 与输出投影层（工程中也可合并为单个 Linear(d_model, 3 * d_model)）
        self.w_q = nn.Linear(d_model, d_model, bias=bias)
        self.w_k = nn.Linear(d_model, d_model, bias=bias)
        self.w_v = nn.Linear(d_model, d_model, bias=bias)
        self.w_o = nn.Linear(d_model, d_model, bias=bias)
        self.attn_dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: torch.Tensor | None = None,  # 约定 True/1 表示保留，False/0 表示屏蔽，可广播到 (B, H, L_q, L_k)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, L_q, _ = query.shape
        L_k = key.shape[1]

        # 1. 线性投影 + 多头切分与转置: (B, L, D) -> (B, L, H, d_k) -> (B, H, L, d_k)
        q = self.w_q(query).view(B, L_q, self.num_heads, self.d_k).transpose(1, 2)
        k = self.w_k(key).view(B, L_k, self.num_heads, self.d_k).transpose(1, 2)
        v = self.w_v(value).view(B, L_k, self.num_heads, self.d_k).transpose(1, 2)

        # 2. 缩放点积注意力: (B, H, L_q, d_k) @ (B, H, d_k, L_k) -> (B, H, L_q, L_k)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)

        if attn_mask is not None:
            scores = scores.masked_fill(attn_mask == 0, float("-inf"))

        # FP16/BF16 下建议在 FP32 做 softmax 提升数值稳定性，再转回原精度
        attn_weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
        attn_weights = self.attn_dropout(attn_weights)

        # 3. 加权求和: (B, H, L_q, L_k) @ (B, H, L_k, d_k) -> (B, H, L_q, d_k)
        context = torch.matmul(attn_weights, v)

        # 4. 多头拼接 + 输出投影: (B, H, L_q, d_k) -> (B, L_q, H, d_k) -> (B, L_q, D)
        # transpose 只修改 stride 导致内存非连续，view 前必须 contiguous()（或直接用 reshape）
        context = context.transpose(1, 2).contiguous().view(B, L_q, self.d_model)
        out = self.w_o(context)
        return out, attn_weights
```

**2. 关键实现细节**
- **为何除以 $\sqrt{d_k}$**：假设 $q, k$ 各分量独立且均值 0、方差 1，则点积 $q \cdot k$ 的方差为 $d_k$；当 $d_k$ 较大时，点积绝对值过大把 Softmax 推入梯度趋近于 0 的饱和区，除以 $\sqrt{d_k}$ 可将方差拉回 1。
- **为何需要 `contiguous().view(...)`**：`transpose(1, 2)` 是零拷贝视图操作，仅交换了张量的 `stride`，内存物理布局不再连续；`view()` 要求张量内存连续，否则抛 `RuntimeError`，因此必须先 `contiguous()` 触发真实内存重排（`reshape()` 内部会在非连续时自动拷贝）。

**3. 时间、空间与访存复杂度分析（设 $L_q = L_k = L, D = H \cdot d_k$）**
- **计算复杂度（FLOPs）**：Q/K/V/O 四个投影总计 $4 \times 2 B L D^2 = 8 B L D^2$；注意力矩阵乘 $QK^T$ 与 $PV$ 总计 $4 B L^2 D$。总时间复杂度 $O(B L D^2 + B L^2 D)$。
- **空间与 HBM 访存复杂度**：标准朴素实现需显式物化 $(B, H, L, L)$ 的 `scores` 和 `attn_weights` 矩阵，空间与 HBM 读写复杂度均为 $O(B H L^2)$，长序列下严重受限于显存容量与带宽（Memory-Bound）。

**加分项：**

生产环境中，自注意力会将 `w_q/w_k/w_v` 合并为**单次大 GEMM `nn.Linear(D, 3 * D)`** 以减少 Kernel Launch 开销并提升 Tensor Core 利用率；同时用 `F.scaled_dot_product_attention` 替代手写 Softmax，自动调度 **FlashAttention-2/3**（基于 SRAM 分块与 Online Softmax，将 HBM 访存从 $O(L^2)$ 降至 $O(L)$）。

> **⚠️ 雷区：** 常见手写错误包括：直接把 `(B, L, D)` `view` 成 `(B, H, L, d_k)` 而漏掉先拆成 `(B, L, H, d_k)` 再 `transpose(1, 2)`（这会把不同 Token 的特征彻底打乱！）；以及在全行被 Mask 的极端情况下 `softmax(-inf)` 产生 `NaN`（工程上可结合 `torch.where` 或极小负数保护）。

**常见追问**：在自回归推理（Decode 阶段）中，如果要为这段 MHA 代码加上 KV Cache 并改造成 GQA（Grouped-Query Attention），张量形状和显存访问模式会发生哪些核心变化？

**核验资料**：[小红书面经原帖1](https://www.xiaohongshu.com/explore/6a73f6e400000000050314e6)；[小红书面经原帖2](https://www.xiaohongshu.com/explore/6a40e01700000000080316f6)；[小红书面经原帖3](https://www.xiaohongshu.com/explore/6aa38afc000000000b0028ba)；[小红书面经原帖4](https://www.xiaohongshu.com/explore/6a698e85000000001002a1db)

---

## 2. 手撕 CUDA：请实现高性能 GPU 并行求和归约（Parallel Sum Reduction）算子，阐述从线程内、Warp Shuffle 到 Block 的多级归约优化，减少同步、全局访存与原子争用并避免 Bank Conflict、兼顾尾部边界与浮点精度？

> 原题 ID：`q6027`

**高频程度**：★★★★

**考察点**：CUDA 高性能并行求和归约（Parallel Sum Reduction）的多级架构设计：Grid-Stride 向量化访存、Warp Shuffle（__shfl_down_sync）、无 Bank Conflict 的 Shared Memory Block 归约、尾部边界处理与 FP32 累加精度。

**回答框架**：

1) 核心结论：Sum Reduction 是典型的 Memory-Bound 算子，性能上限由 HBM 带宽决定，核心优化路径是“向量化合并访存 + 线程内寄存累加 -> Warp Shuffle 零同步归约 -> 仅 32 元素的 Shared Memory 跨 Warp 归约 -> 极低争用原子归约/两阶段归约”；2) 完整 CUDA 代码实现：含 float4 向量化、尾部边界与多级归约；3) 关键优化原理解析（消 Bank Conflict、减 __syncthreads、保精度）；4) 复杂度与有效带宽评估。

**参考回答**：

**回答：**

GPU 并行求和归约（Sum Reduction）的算术强度极低（每读 4B 仅做 1 次浮点加，AI = 0.25 FLOP/B），属于纯粹的 **Memory-Bound（访存受限）** 算子，优化终极目标是打满 GPU HBM 带宽（通常可达理论带宽的 85%~95%）。最佳工程架构采用**四级归约流水线**：**① 线程内寄存器累加 + `float4` 128-bit 向量化 Grid-Stride Loop**（榨干访存带宽并压缩后续归约规模）-> **② Warp 内 `__shfl_down_sync` 寄存器洗牌归约**（零 Shared Memory、零 `__syncthreads`）-> **③ 跨 Warp 极小 Shared Memory（仅 32 个 float）二次 Warp 归约**（天然零 Bank Conflict，整 Block 仅需 1 次 `__syncthreads`）-> **④ Block 间低争用 `atomicAdd` 或两阶段归约**。

**详细展开：**

**1. 完整高性能 CUDA 实现（兼顾向量化、尾部边界与高精度）**

```cuda
#include <cuda_runtime.h>
#include <cstdint>

// Warp 级归约：使用寄存器 Shuffle，无需 Shared Memory 与 __syncthreads()
__device__ __forceinline__ float warp_reduce_sum(float val) {
    unsigned mask = 0xffffffffu;
    #pragma unroll
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(mask, val, offset);
    }
    return val;
}

// Block 级归约：最多支持 1024 线程（32 个 Warp），整块仅需 1 次 __syncthreads()
__device__ __forceinline__ float block_reduce_sum(float val) {
    __shared__ float warp_sums[32];  // 仅 128 Bytes，每个 Warp 的 lane 0 写各自槽位，零 Bank Conflict
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;

    val = warp_reduce_sum(val);
    if (lane == 0) warp_sums[wid] = val;
    __syncthreads();

    // 仅第 0 个 Warp 对最多 32 个 Warp 的局部和做二次归约（处理非 32 整数倍 BlockSize 的尾部）
    int num_warps = (blockDim.x + 31) >> 5;
    val = (threadIdx.x < num_warps) ? warp_sums[lane] : 0.0f;
    if (wid == 0) val = warp_reduce_sum(val);
    return val;
}

// 高性能 Grid-Stride + float4 向量化求和 Kernel
__global__ void sum_reduce_kernel(const float* __restrict__ in, float* __restrict__ out, size_t N) {
    // 1. 线程内寄存器累加（双精度 double 可进一步消除超大规模 N 下的大数吃小数误差）
    double local_sum = 0.0;
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;

    // 向量化主循环：128-bit LDG.E.128 合并访存，显著提升 DRAM 事务效率
    size_t vec_n = N >> 2;  // N / 4
    const float4* in_vec = reinterpret_cast<const float4*>(in);
    for (size_t i = tid; i < vec_n; i += stride) {
        float4 v = in_vec[i];
        local_sum += (double)v.x + (double)v.y + (double)v.z + (double)v.w;
    }

    // 尾部边界处理（N % 4 != 0 的最后 1~3 个元素，仅前几个线程处理）
    size_t tail_start = vec_n << 2;
    for (size_t i = tail_start + tid; i < N; i += stride) {
        local_sum += (double)in[i];
    }

    // 2. Warp + Block 多级归约
    float block_sum = block_reduce_sum(static_cast<float>(local_sum));

    // 3. 极低争用全局汇聚：GridSize 通常设为 SM 数的 2~4 倍（如 256~512 个 Block），仅几百次 atomicAdd
    if (threadIdx.x == 0) {
        atomicAdd(out, block_sum);
    }
}
```

**2. 核心优化原理解析**
- **彻底消除 Bank Conflict 与同步浪费**：传统树形 Shared Memory 归约需要 $\log_2(256)=8$ 次 `__syncthreads()`，且早期交错寻址存在严重 Warp Divergence 与 Bank Conflict；改为 Warp Shuffle 后，Shared Memory 仅在 32 个 Warp 汇聚时写入 32 个连续 `float`（分别落入 32 个不同 Bank），**0 Bank Conflict、整 Block 仅 1 次同步**。
- **减少全局访存与原子争用**：通过固定较小 GridSize（如 `4 * numSMs`）配合 **Grid-Stride Loop**，每个线程先在寄存器中吞吐成百上千个元素，把全局 `atomicAdd` 次数从 $N$ 次压缩到仅几百次（几乎零争用）；若追求绝对确定性（消除 `atomicAdd` 顺序导致的浮点微差），可将各 Block 结果写入中间数组再启动第 2 个小 Kernel 归约。
- **浮点精度保障**：对百万级以上 FP32/FP16 元素顺序累加易出现大数吃小数（精度损失），线程内采用 **树形并行归约天然将误差界从 $O(N\epsilon)$ 降至 $O(\log N \cdot \epsilon)$**，配合寄存器内 `double`（或 Kahan 补偿求和）可兼顾精度与带宽（因算子严重 Memory-Bound，少量寄存器 FP64 加法几乎零额外耗时）。

**3. 复杂度与性能评估**
- **时间与访存复杂度**：总工作量 $O(N)$，并行步深 $O(N / P + \log B)$；全局 HBM 访存量严格逼近理论下界 $4N$ Bytes，有效带宽 $\text{BW}_{\text{eff}} = 4N / t$。

**加分项：**

在 Hopper（H100）及更新架构中，可进一步结合 **Thread Block Cluster + Distributed Shared Memory（DSMEM）** 实现跨 SM 的硬件级 Cluster 归约，进一步降低 L2/全局内存原子操作开销；而在生产算子库中（如 CUB `DeviceReduce`），会通过 `cudaPointerGetAttributes` 或地址对齐检查 `(uintptr_t)in % 16 == 0` 保证 `float4` 非对齐地址不触发硬件异常。

> **⚠️ 雷区：** 三大高频扣分点：① 在 `warp_reduce_sum` 里忘了检查 `num_warps` 导致 `blockDim.x` 不是 1024 时读到未初始化的 `warp_sums` 脏数据；② 对未保证 16 字节对齐的指针直接强转 `float4*` 引发 `misaligned address` 崩溃；③ 启动 `N / 256` 个 Block 做 `atomicAdd` 导致数万个 Block 争抢同一地址，把归约退化成串行。

**常见追问**：如果输入指针 `in` 没有 16 字节对齐，或者需要将上述求和归约推广为支持任意行宽的 Row-wise Reduction（如 LayerNorm / Softmax 中的每行归约），Kernel 的并行映射策略应如何调整？

**核验资料**：[小红书面经原帖1](https://www.xiaohongshu.com/explore/6b2505b90000000026011cae)；[小红书面经原帖2](https://www.xiaohongshu.com/explore/6a73e6f900000000250088fb)；[小红书面经原帖3](https://www.xiaohongshu.com/explore/6aa5fb4b000000002b0103e2)

---

## 3. 手撕代码：使用 PyTorch 实现多头因果自注意力（Causal Multi-Head Attention，含 Q/K/V/O 投影及 torch.triu + masked_fill(-inf) 掩码），并说明因果遮罩为何必须加在 Softmax 之前而不能放在 Softmax 后直接乘零？

> 原题 ID：`q6028`

**高频程度**：★★★★

**考察点**：PyTorch 手撕多头因果自注意力（Causal MHA）完整实现，以及从 Softmax 概率归一化与梯度反向传播本质解释为何 Causal Mask 必须置于 Softmax 之前而非之后乘零。

**回答框架**：

1) 核心结论：先直接回答原理——Causal Mask 必须在 Softmax 前将未来位置置为 `-inf`，因为 Softmax 后乘零会破坏概率和为 1 的归一化并造成未来信息通过分母泄漏；2) 完整代码实现：给出含 Q/K/V/O 投影、`register_buffer` 缓存上三角掩码、`torch.triu(..., diagonal=1)` + `masked_fill(-inf)` 的 PyTorch 代码；3) 数学证明：对比前掩码与后乘零在前向分布与反向梯度上的本质差异；4) 复杂度与工程细节。

**参考回答**：

**回答：**

多头因果自注意力（Causal Multi-Head Attention）通过在缩放点积分数上叠加**上三角掩码（`torch.triu(..., diagonal=1)`）**并将未来位置填充为 `-inf`，确保第 $i$ 个 Token 只能关注位置 $j \le i$ 的历史信息。

**因果遮罩必须加在 Softmax 之前，绝对不能放在 Softmax 之后直接乘 0**：因为 Softmax 的分母包含所有位置的指数和 $\sum_{k=1}^L e^{s_{i,k}}$，若在 Softmax 之后乘 0，一方面未来位置的分数 $s_{i,j} (j>i)$ 已经参与了分母计算，导致**未来信息通过归一化常数泄漏**且反向传播时会向未来 $K_j$ 传递非零梯度；另一方面，把部分概率直接清零会导致当前行权重之和 $\sum_{j \le i} p_{i,j} < 1$，彻底破坏注意力加权平均的尺度稳定性。

**详细展开：**

**1. 完整可运行 PyTorch 实现**

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class CausalMultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, max_seq_len: int = 2048, dropout: float = 0.0):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # Q/K/V 融合投影 + 输出投影 O
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_dropout = nn.Dropout(dropout)

        # 预注册上三角布尔掩码 (1, 1, max_seq_len, max_seq_len)，diagonal=1 表示严格上三角（j > i 为 True）
        # register_buffer 确保随模型自动 .to(device) 且不作为可训练参数更新
        causal_mask = torch.triu(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool), diagonal=1)
        self.register_buffer("causal_mask", causal_mask.view(1, 1, max_seq_len, max_seq_len), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        assert L <= self.causal_mask.size(-1), f"Seq len {L} exceeds max_seq_len"

        # 1. QKV 投影、切分与转置: (B, L, 3D) -> 3 * (B, H, L, d_k)
        qkv = self.qkv_proj(x).view(B, L, 3, self.num_heads, self.d_k)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

        # 2. 缩放点积分数: (B, H, L, L)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)

        # 3. Softmax 前施加因果掩码：将 j > i 的未来位置置为 -inf
        mask = self.causal_mask[:, :, :L, :L]
        scores = scores.masked_fill(mask, float("-inf"))

        # 4. FP32 稳定 Softmax（e^{-inf} = 0，合法历史位置严格归一化为 1）
        attn_weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(x.dtype)
        attn_weights = self.attn_dropout(attn_weights)

        # 5. 加权聚合 + 多头拼接 + 输出投影: (B, H, L, d_k) -> (B, L, D)
        out = torch.matmul(attn_weights, v).transpose(1, 2).contiguous().view(B, L, D)
        return self.o_proj(out)
```

**2. 数学证明：为何不能在 Softmax 之后乘零？**
设第 $i$ 行未掩码的原始打分为 $s_{i,1}, \dots, s_{i,L}$：
- **正确做法（Softmax 前置 `-inf`）**：
  $$p_{i,j} = \frac{e^{s_{i,j}}}{\sum_{k=1}^{i} e^{s_{i,k}}} \quad (j \le i), \qquad p_{i,j} = 0 \quad (j > i)$$
合法历史权重严格满足 $\sum_{j=1}^i p_{i,j} = 1$，且 $\frac{\partial p_{i,m}}{\partial s_{i,j}} = 0\ (\forall m \le i, j > i)$，前向与反向都彻底切断未来信息。
- **错误做法（Softmax 后乘 0）**：
  $$\tilde{p}_{i,j} = \frac{e^{s_{i,j}}}{\sum_{k=1}^{i} e^{s_{i,k}} + \underbrace{\sum_{k=i+1}^{L} e^{s_{i,k}}}_{Z_{\text{future}}}} \quad (j \le i)$$
  1. **信息泄漏**：合法位置的权重 $\tilde{p}_{i,j}$ 显式依赖未来项 $Z_{\text{future}}$，训练时模型可通过分母大小“偷看”未来 Token 特征，造成严重的训练-推理不一致（Train-Inference Mismatch）。
  2. **概率坍塌**：第 1 个 Token 几乎被后续 $L-1$ 个未来 Token 瓜分掉分母，权重和 $\sum_{j \le i} \tilde{p}_{i,j} \ll 1$，输出幅值随位置剧烈衰减，梯度的尺度极不稳定。

**3. 复杂度分析**
- 时间复杂度 $O(B L D^2 + B L^2 D)$，空间复杂度 $O(B H L^2)$（得益于因果上三角全 0，FlashAttention 在底层跳过右上三角全部 Block 计算，实际有效 FLOPs 减半）。

**加分项：**

在现代推理与训练框架中，`masked_fill(float('-inf'))` 配合 `FP16` 不会溢出（IEEE 754 FP16 支持 `-inf`），但如果把因果掩码与 **Padding Mask** 叠加导致某一行**全为 `-inf`**，Softmax 会算出 `0/0 = NaN`；工程上除了使用 `torch.finfo(scores.dtype).min` 替代 `-inf` 外，更推荐直接用 `F.scaled_dot_product_attention(..., is_causal=True)`，无需显式物化 $L \times L$ 掩码矩阵，节省显存且直接跳过一半无效计算。

> **⚠️ 雷区：** 面试手写时最常犯的错是把 `torch.triu(..., diagonal=1)` 写成 `diagonal=0`（把对角线自身也屏蔽了，导致第 0 个 Token 全行 `-inf` 直接出 `NaN`！），或者写成 `torch.tril` 却忘了取反，结果把过去全屏蔽、只留了未来。

**常见追问**：在自回归推理的 Decode 阶段（输入 `query` 长度为 1，而 `KV Cache` 长度为 `L_past + 1`），这段 Causal Mask 逻辑还能直接切片 `[:, :, :L, :L]` 吗？应该如何修正？

**核验资料**：[小红书面经原帖1](https://www.xiaohongshu.com/explore/6b10f102000000000b03a07f)；[小红书面经原帖2](https://www.xiaohongshu.com/explore/6b016c1a000000002c00c323)；[小红书面经原帖3](https://www.xiaohongshu.com/explore/6aa38afc000000000b0028ba)

---

## 4. 手撕 CUDA：请实现通用矩阵乘法（GEMM，C = AB）算子（无需 Tensor Core），并说明基础实现思路、Shared Memory 分块（Tiling）等优化方法与性能评估指标？

> 原题 ID：`q6029`

**高频程度**：★★★★

**考察点**：CUDA 手撕通用矩阵乘法（GEMM，C = AB）的朴素版与 Shared Memory 分块（Tiling）实现，以及面向 Roofline 模型的访存合并、寄存器分块、双缓冲优化路径与 TFLOPS/算术强度评估指标。

**回答框架**：

1) 核心结论：点明朴素 GEMM 算术强度极低（受限于 HBM 带宽），通过 Shared Memory Tiling 将数据复用倍数提升 $T$ 倍（AI 从 0.25 提升到 $T/4$）；2) 完整 CUDA 实现：给出边界完整的 Shared Memory Tiling GEMM 代码；3) 高阶优化路径：线程粗化（Register Tiling 2D）、向量化 `float4`、Shared Memory 消 Bank Conflict 与异步双缓冲；4) 性能评估指标：TFLOPS、算术强度与 Roofline 利用率。

**参考回答**：

**回答：**

通用矩阵乘法 $C_{M \times N} = A_{M \times K} \times B_{K \times N}$ 的总浮点计算量为 $2MNK$ FLOPs。朴素 CUDA GEMM 让每个线程直接从 Global Memory 读整行 $A$ 和整列 $B$，每算 1 次 FMA（2 FLOPs）就要读 8 Bytes（2 个 FP32），算术强度（AI）仅 **0.25 FLOP/B**，严重受限于显存带宽（Memory-Bound）。

核心优化思路是 **Shared Memory 分块（Tiling）**：将 $C$ 划分为 $T \times T$ 子块，每个 Thread Block 沿着 $K$ 维每次协同加载 $A, B$ 的 $T \times T$ 切片到高速 Shared Memory 中复用 $T$ 次，将全局访存量直接降低为原来的 $1/T$，把算子推向算力瓶颈（Compute-Bound）。

**详细展开：**

**1. 完整可运行 CUDA Shared Memory Tiling GEMM 实现**

```cuda
#include <cuda_runtime.h>

#define TILE 32  // 32x32=1024 线程/Block，兼顾合并访存与高复用

__global__ void sgemm_tiled_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K
) {
    // Shared Memory 分块缓存（+1 padding 可在需要转置访存时消除 32-way Bank Conflict）
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int row = blockIdx.y * TILE + ty;  // 对应 C 的行索引 [0, M)
    int col = blockIdx.x * TILE + tx;  // 对应 C 的列索引 [0, N)

    float acc = 0.0f;
    int num_tiles = (K + TILE - 1) / TILE;

    // 沿 K 维滑动窗口分块累加
    for (int t = 0; t < num_tiles; ++t) {
        int a_col = t * TILE + tx;
        int b_row = t * TILE + ty;

        // 协同合并加载 A 与 B 的当前 Tile（越界补 0，支持任意 M/N/K）
        As[ty][tx] = (row < M && a_col < K) ? A[row * K + a_col] : 0.0f;
        Bs[ty][tx] = (b_row < K && col < N) ? B[b_row * N + col] : 0.0f;

        __syncthreads();  // 确保整个 Block 的 Tile 加载完成

        // 在高速片上 Shared Memory 中完成当前 Tile 的点积
        #pragma unroll
        for (int k = 0; k < TILE; ++k) {
            acc = fmaf(As[ty][k], Bs[k][tx], acc);
        }

        __syncthreads();  // 防止下一轮加载覆盖本轮尚未消费完的 Shared Memory
    }

    if (row < M && col < N) {
        C[row * N + col] = acc;
    }
}

// 启动配置示例：
// dim3 block(TILE, TILE);
// dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
// sgemm_tiled_kernel<<<grid, block>>>(A, B, C, M, N, K);
```

**2. 从 Shared Memory Tiling 走向接近 cuBLAS 的进阶优化路径**
- **2D 寄存器分块（Thread Coarsening / Register Tiling）**：上述代码中每做 1 次 FMA 仍需 2 次 Shared Memory 读（受限于 SMEM 带宽）。让每个线程计算 $8 \times 8$ 个 $C$ 的输出元素（把 $8$ 个 $A$ 与 $8$ 个 $B$ 载入寄存器做外积），16 次 SMEM 读可支撑 64 次 FMA，复用率再翻 8 倍。
- **向量化访存（`float4` LDG.128 / LDS.128）**：用 128-bit 宽指令加载 $A, B$ 到 SMEM 及从 SMEM 到寄存器，减少指令发射数；加载 $A$ 到 SMEM 时顺带转置布局（`As[k][m]`），使后续按 `float4` 读取保持连续无 Bank Conflict。
- **双缓冲软件流水（Double Buffering / `cp.async`）**：开两份 SMEM 缓冲区，在计算第 $t$ 块的同时异步预取第 $t+1$ 块，掩盖几百周期的 Global Memory 访存延迟。

**3. 核心性能评估指标与复杂度**
- **计算量与有效算力（TFLOPS）**：$\text{TFLOPS} = \frac{2 M N K}{t_{\text{sec}} \times 10^{12}}$（例如 $M=N=K=4096$ 总计 $137.4\text{ GFLOPs}$，若耗时 $5\text{ ms}$ 则为 $27.5\text{ TFLOPS}$）。
- **算术强度（Arithmetic Intensity）**：Shared Memory Tiling 下，每块做 $2 T^3$ FLOPs，读 $2 T^2 \times 4\text{ B}$，$	ext{AI} = T / 4$（$T=32$ 时 AI = 8 FLOP/B，相比朴素版提升 32 倍）。
- **Roofline 利用率与 Nsight Compute（ncu）指标**：对比 GPU 理论 FP32 峰值算力（如 A100 19.5 TFLOPS / H100 67 TFLOPS）计算 **SOL（Speed of Light）%**，并结合 `smsp__pipe_fma_cycles_active`、L2 命中率、Shared Memory Bank Conflict 次数和 Occupancy 定位瓶颈。

**加分项：**

在现代 GPU（Ampere/Hopper）上，即使不用 Tensor Core 写 FP32 SIMT GEMM，决定能否突破 85% cuBLAS 性能的往往是 **L2 Cache Swizzling（Tile 调度重排）**：按 Morton / Z-Order 重排 `blockIdx`，让同一时刻活跃的 SM 尽量共享相同的 $A$ 行块或 $B$ 列块，能把 L2 Cache 命中率从 40% 提升至 80%+。

> **⚠️ 雷区：** 面试手写最容易漏掉**循环末尾的第二次 `__syncthreads()`**——若只写第一次同步，跑得快的 Warp 会提前进入下一轮 `t+1` 把 `As/Bs` 覆写掉，导致慢 Warp 读到脏数据；第二个雷区是把 `row`/`col` 的 `blockIdx.x` 和 `blockIdx.y` 写反，导致同 Warp 内 `threadIdx.x` 沿矩阵列方向跨步访存，**合并访存（Coalescing）彻底失效**，性能暴跌数倍。

**常见追问**：如果在 Shared Memory Tiling 基础上引入 2D 寄存器分块（如每个 Block 算 128×128，每个线程算 8×8），如何估算单个 SM 上最多能驻留多少个 Active Block（Occupancy）以及如何避免寄存器溢出（Register Spilling）？

**核验资料**：[小红书面经原帖1](https://www.xiaohongshu.com/explore/6b0a6326000000002b026ed4)；[小红书面经原帖2](https://www.xiaohongshu.com/explore/6b115df2000000000202fab0)；[小红书面经原帖3](https://www.xiaohongshu.com/explore/6ad2e838000000001303cb8a)

---

## 5. 如何实现一个自定义的 CUDA 算子并在 PyTorch 中完成 C++ 绑定与调用？详细开发步骤是什么？

> 原题 ID：`q6030`

**高频程度**：★★★★

**考察点**：PyTorch 自定义 CUDA 算子与 C++ 绑定的端到端开发规范，涵盖 CUDA Kernel 编写、ATen Tensor 校验与 Dispatch、pybind11 / TORCH_LIBRARY 绑定、JIT/AOT 编译以及 Autograd 接入要点。

**回答框架**：

1) 核心结论：PyTorch 扩展自定义 CUDA 算子包含四步标准链路——CUDA Kernel（`.cu`） -> C++ ATen 胶水层与校验/分发（`.cpp`） -> 绑定注册（`pybind11` 或现代 `TORCH_LIBRARY`） -> 编译加载（`setup.py` AOT 或 `load()` JIT）；2) 完整可运行代码：展示 `.cu`、`TORCH_EXTENSION_NAME` 绑定、`setup.py` 与 Python 调用；3) 工程关键细节：Stream 获取、DeviceGuard、类型分发与 `torch.compile` 兼容；4) 反向传播（Autograd）接入。

**参考回答**：

**回答：**

- 在 PyTorch 中开发并绑定自定义 CUDA 算子，标准工程链路包含四个核心步骤：**① 编写 `.cu` 实现 CUDA Kernel 及 C++ 启动包装函数；
- ② 在 C++ 胶水层利用 ATen（`torch::Tensor`）完成设备/连续性/类型校验、获取当前 PyTorch CUDA Stream 并做数据类型分发（`AT_DISPATCH_FLOATING_TYPES`）；
- ③ 通过 `pybind11`（快速原型）或 `TORCH_LIBRARY`（生产级，兼容 `torch.compile`）将 C++ 函数暴露给 Python；
- ④ 使用 `torch.utils.cpp_extension` 进行 AOT（`setup.py`）或 JIT（`load`）编译并在 Python 侧封装为 `torch.autograd.Function` 接入自动求导**。

**详细展开：**

**1. 端到端完整开发代码（以 Vector Add 算子为例）**

**Step 1：编写 CUDA Kernel 与 C++ 启动包装（`vec_add_kernel.cu`）**
```cuda
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

template <typename scalar_t>
__global__ void vec_add_kernel(const scalar_t* __restrict__ a,
                               const scalar_t* __restrict__ b,
                               scalar_t* __restrict__ out, int64_t n) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) out[idx] = a[idx] + b[idx];
}

torch::Tensor vec_add_cuda(torch::Tensor a, torch::Tensor b) {
    // 1. 强校验：设备、连续性、形状一致（生产必备，防止野指针与静默越界）
    TORCH_CHECK(a.is_cuda() && b.is_cuda(), "Inputs must be CUDA tensors");
    TORCH_CHECK(a.sizes() == b.sizes(), "Input shapes must match");
    a = a.contiguous();
    b = b.contiguous();

    // 2. 多卡安全：切换至输入张量所在 GPU，并复用 PyTorch 当前 CUDA Stream（禁止裸用默认流 0！）
    const at::cuda::OptionalCUDAGuard device_guard(device_of(a));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    auto out = torch::empty_like(a);
    int64_t n = a.numel();
    if (n == 0) return out;

    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;

    // 3. 类型分发：同时支持 FP32 / FP64 / FP16 / BF16
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half, at::ScalarType::BFloat16, a.scalar_type(), "vec_add_cuda", [&] {
            vec_add_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
                a.data_ptr<scalar_t>(), b.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(), n);
        });
    C10_CUDA_KERNEL_LAUNCH_CHECK();  // 立即捕获非法配置或启动错误
    return out;
}
```

**Step 2：C++ 绑定与注册（`binding.cpp`，推荐 `TORCH_LIBRARY` 或 `PYBIND11_MODULE`）**
```cpp
#include <torch/extension.h>

torch::Tensor vec_add_cuda(torch::Tensor a, torch::Tensor b);

// 方式 A（快速绑定）：pybind11
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("vec_add", &vec_add_cuda, "Custom CUDA Vector Add");
}

// 方式 B（PyTorch 2.x 生产推荐）：注册到 PyTorch Dispatcher，原生支持 torch.compile / FakeTensor
TORCH_LIBRARY(my_ops, m) {
    m.def("vec_add(Tensor a, Tensor b) -> Tensor");
}
TORCH_LIBRARY_IMPL(my_ops, CUDA, m) {
    m.impl("vec_add", &vec_add_cuda);
}
```

**Step 3：编译构建（`setup.py` AOT 预编译）与 Python 调用**
```python
# setup.py
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name="my_vec_add",
    ext_modules=[
        CUDAExtension(
            name="my_vec_add",
            sources=["binding.cpp", "vec_add_kernel.cu"],
            extra_compile_args={"cxx": ["-O3"], "nvcc": ["-O3", "--use_fast_math"]},
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
# 编译安装: python setup.py install  或开发期 JIT: torch.utils.cpp_extension.load(...)
```

**2. 接入自动求导（Autograd）**
- 若算子需要参与反向传播，在 Python 侧继承 `torch.autograd.Function`（或 C++ 侧 `torch::autograd::Function` + `TORCH_LIBRARY_IMPL(..., Autograd, ...)`），分别实现 `forward`（用 `ctx.save_for_backward` 保存所需张量）与 `backward`（调用反向 CUDA Kernel 返回各输入梯度）。

**3. 复杂度与开销说明**
- 该向量加算子时间与空间复杂度均为 $O(N)$，全球访存 $3N \times \text{sizeof}(T)$ Bytes；C++ 绑定层的 PyTorch Dispatcher 调用开销约微秒级（$2\sim 5\ \mu s$），若算子极小则需融合（Kernel Fusion）或启用 CUDA Graph 消除 Launch Bound。

**加分项：**

在 PyTorch 2.x 生产实践中，单纯用 `PYBIND11_MODULE` 暴露的算子会导致 **`torch.compile` 发生图断裂（Graph Break）**；正确姿势是用 `TORCH_LIBRARY` 注册算子 Schema，并在 Python 侧用 `@torch.library.register_fake` 注册 Meta/FakeTensor 形状推导函数，即可实现全图无断裂编译与 CUDA Graph 捕获。

> **⚠️ 雷区：** 生产中最致命的三个坑：① 启动 Kernel 时忘记传入 `at::cuda::getCurrentCUDAStream()`，导致算子跑在默认流 0 上，在多流异步或 **CUDA Graph** 下引发竞态错数甚至直接报错；② 多卡 DDP/TP 训练时忘记加 `CUDAGuard`，在非 0 号卡上触发 `illegal memory access`；③ 忘记对切片/转置后的输入调 `.contiguous()`，直接拿 `data_ptr()` 线性索引读出一堆错位垃圾数据。

**常见追问**：当这个自定义 CUDA 算子需要无缝接入 `torch.compile` 和 `CUDA Graph` 时，除了 `TORCH_LIBRARY` 与 `register_fake`，在内存分配、CPU-GPU 同步和动态 Shape 处理上还有哪些必须遵守的约束？

**核验资料**：[小红书面经原帖1](https://www.xiaohongshu.com/explore/6b05439d000000002a00dce4)；[小红书面经原帖2](https://www.xiaohongshu.com/explore/6b225717000000000d0069ce)；[小红书面经原帖3](https://www.xiaohongshu.com/explore/6aae69dd000000000b0358dc)

---

## 6. 手撕 CUDA：请实现高性能矩阵转置（Matrix Transpose）Kernel，利用 Shared Memory 优化全局内存合并访存并避免 Bank Conflict？

> 原题 ID：`q6031`

**高频程度**：★★★★

**考察点**：CUDA Shared Memory 分块转置的全局内存合并访存原理与 +1 Padding 消除 32-way Bank Conflict 机制

**回答框架**：

1) 核心结论：先读后写都必须合并访存，用 Shared Memory 做中转解耦行读列写；2) 底层机制：Tile[32][33] 通过 +1 Padding 错开同列 Bank 映射，消除 32-way Bank Conflict；3) 代码实现：边界检查 + __syncthreads() + 翻转 blockIdx 坐标写回；4) 工程权衡：分析 Tile 尺寸、Occupancy 与 Swizzle 替代方案。

**参考回答**：

**回答：**

高性能 CUDA 矩阵转置的核心矛盾在于“行读连续、列写跨步”：若直接按行读再按列写回 Global Memory，会导致写入事务无法合并（Uncoalesced Store），有效带宽暴跌至理论值的 1/8 以下。标准解法是引入 Shared Memory 作为片上中转 Tile（典型为 32×32），让一个 Warp 合并读入全局内存行到共享内存，同步后再按转置后的 Block 坐标合并写回全局内存，并通过 `TILE_DIM + 1` 的列填充彻底消除 Shared Memory 的 32-way Bank Conflict。

**详细展开：**

**1. 核心 CUDA 实现（支持任意尺寸 M×N）：**
```cuda
#define TILE_DIM 32
#define BLOCK_ROWS 8

__global__ void transpose_smem(const float* __restrict__ in,
                               float* __restrict__ out, int M, int N) {
    // +1 Padding 使每行步长为 33，相邻行同列元素错开 1 个 Bank，消除列读 Bank Conflict
    __shared__ float tile[TILE_DIM][TILE_DIM + 1];

    int x = blockIdx.x * TILE_DIM + threadIdx.x;
    int y = blockIdx.y * TILE_DIM + threadIdx.y;

    // 1) 合并读 Global Memory -> 按行写 Shared Memory（无 Bank Conflict）
    #pragma unroll
    for (int j = 0; j < TILE_DIM; j += BLOCK_ROWS) {
        if (x < N && (y + j) < M) {
            tile[threadIdx.y + j][threadIdx.x] = in[(y + j) * N + x];
        }
    }
    __syncthreads();

    // 2) 翻转 Block 坐标，保持 threadIdx.x 沿输出矩阵行方向连续写
    x = blockIdx.y * TILE_DIM + threadIdx.x;
    y = blockIdx.x * TILE_DIM + threadIdx.y;

    // 3) 按列读 Shared Memory（因 +1 Padding 无冲突）-> 合并写 Global Memory
    #pragma unroll
    for (int j = 0; j < TILE_DIM; j += BLOCK_ROWS) {
        if (x < M && (y + j) < N) {
            out[(y + j) * M + x] = tile[threadIdx.x][threadIdx.y + j];
        }
    }
}
```

**2. 访存与 Bank Conflict 原理：**
- **合并访存**：读取时 `threadIdx.x` 对应输入列 `x`，写回时依然让 `threadIdx.x` 对应输出列 `x`（即输入行），保证 Warp 内 32 线程访问连续 128B 缓存行，读写均达到 100% Sector 利用率。
- **Bank Conflict 消除**：FP32 下每 Bank 宽 4B、共 32 Bank。若声明 `tile[32][32]`，写回阶段 `tile[threadIdx.x][col]` 中 32 线程访问同列不同行，地址步长 32，全部落入同一 Bank 触发 32-way Conflict；改为 `tile[32][33]` 后，第 `r` 行第 `c` 列映射到 `(33r + c) % 32 = (r + c) % 32`，32 个线程严格分散到 32 个不同 Bank。
- **复杂度分析**：时间复杂度 $O(MN / P)$，全局内存总访存量 $2MN \times 4\text{B}$（1 读 1 写），属于典型 Memory-Bound 算子，采用 `BLOCK_ROWS = 8` 让单线程处理 4 个元素可增加指令级并行（ILP）并降低 Block 调度开销。

**加分项：**

- **Swizzle（异或重排）替代 Padding**：在 CUTLASS / Hopper TMA 场景下，+1 Padding 会破坏 16B 对齐从而无法使用 `float4` / `LDG.128` 或 TMA 异步拷贝，工程上改用 `col_swizzled = col ^ row` 的 XOR Swizzle，在保持 128-bit 对齐的同时实现 0 Bank Conflict。
- **Diagonal Block Indexing（对角块映射）**：当矩阵宽为 2 的大幂次（如 4096）时，按行/列映射的相邻 Block 容易集中在同一 DRAM Partition 引发 Partition Camping，通过将 `blockIdx` 做对角映射可打散显存通道竞争。

> **⚠️ 雷区：** 切忌忘记翻转 `blockIdx.x` 和 `blockIdx.y` 而直接按 `out[x * M + y]` 写回，那样依然是跨步写 Global Memory，Shared Memory 完全白用；同时切勿在 `if (x < N && y < M)` 分支内部调用 `__syncthreads()`，否则边界 Block 会触发线程死锁。

**常见追问**：如果要把该转置 Kernel 升级为使用 float4（128-bit）向量化读写或 Hopper TMA 异步拷贝，+1 Padding 失效后应该如何设计 Shared Memory 布局？

**核验资料**：[小红书面经原帖1](https://www.xiaohongshu.com/explore/6a8aef37000000002800ac4f)；[小红书面经原帖2](https://www.xiaohongshu.com/explore/6b1e90ac000000001401a690)

---

## 7. 手撕代码：使用 PyTorch 实现数值稳定的 Softmax 算子（支持指定 dim），并解释减去最大值防溢出以及 keepdim=True 对张量广播机制的作用？

> 原题 ID：`q6032`

**高频程度**：★★★★

**考察点**：Safe Softmax 减去最大值防 exp 上溢的数学不变性及 keepdim=True 在张量广播中的维度对齐原理

**回答框架**：

1) 核心结论：Safe Softmax 通过减去沿 dim 的最大值保证指数输入 <= 0，杜绝 fp16/fp32 上溢；2) 数学推导：分子分母同乘 exp(-m) 值不变，且至少一项为 1 防止分母下溢归零；3) 代码实现：PyTorch 支持任意 dim、dtype 提升与 keepdim=True；4) 工程细节：广播错位风险与 Online Softmax 延伸。

**参考回答**：

**回答：**

数值稳定的 Safe Softmax 在计算指数前先减去沿目标维度 `dim` 的最大值 $m = \max_i x_i$，利用 $\text{softmax}(x_i) = \frac{e^{x_i - m}}{\sum_j e^{x_j - m}}$ 的平移不变性，将所有指数项限制在 $(0, 1]$ 区间内，彻底避免 `exp` 上溢产生 `inf/inf = NaN`，同时保证至少有一项为 $e^0 = 1$ 避免分母全下溢为 0。

其中 `keepdim=True` 保留被归约维度的长度为 1，确保 `x - max_val` 和 `exp_x / sum_exp` 在任意 `dim` 下都能沿正确轴完成广播。

**详细展开：**

**1. PyTorch 手撕实现（支持任意 dim 与混合精度保护）：**
```python
import torch

def safe_softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    # 混合精度下在 FP32 中做归约，防止 FP16(max~65504) 累加溢出或精度损失
    orig_dtype = x.dtype
    x_fp32 = x.float()

    # 1) 求最大值并保留维度，.values 取出张量
    x_max = torch.max(x_fp32, dim=dim, keepdim=True).values

    # 2) 平移后求指数，所有值落在 (0, 1]，杜绝 exp 上溢
    exp_x = torch.exp(x_fp32 - x_max)

    # 3) 沿同维度求和并保留维度，做归一化
    sum_exp = torch.sum(exp_x, dim=dim, keepdim=True)
    out = exp_x / sum_exp
    return out.to(orig_dtype)
```

**2. 减去最大值的数值稳定性分析：**
- **防上溢（Overflow）**：FP32 的 `exp(x)` 在 $x > 88.72$ 时即溢出为 `+inf`，FP16 更是早在 $x > 11.09$ 就溢出。减去 `x_max` 后最大值变为 0，指数最大值为 1，彻底消除上溢。
- **防分母下溢为 0（Underflow）**：若所有 $x_i$ 均为极小负数（如 -1000），直接算 `exp(x)` 会全部下溢为 0 导致 `0/0 = NaN`；减去最大值后至少有一个元素满足 $x_k - m = 0 \Rightarrow e^0 = 1$，保证分母 $\ge 1$。

**3. `keepdim=True` 对广播机制的关键作用：**
- 假设 `x` 形状为 `(B, S, V)`，沿 `dim=1` 求最大值：
  - 若 `keepdim=True`，`x_max` 形状为 `(B, 1, V)`，与 `(B, S, V)` 逐维对齐，第 1 维由 `1` 广播到 `S`，语义完全正确。
  - 若 `keepdim=False`，`x_max` 形状塌缩为 `(B, V)`；PyTorch 广播规则是从最右侧维度对齐，`(B, S, V)` 与 `(B, V)` 对齐时直接报 `RuntimeError`；更危险的是当 `S == B` 时还会发生静默错位广播（把 Batch 维错当成 Sequence 维相减）！
- **复杂度分析**：时间复杂度 $O(N)$，朴素 PyTorch 实现需对输入读写 3 趟 HBM（求 max、求 exp/sum、做除法），空间复杂度 $O(N)$。

**加分项：**

- **处理全 `-inf` Mask 行**：在 Attention 带 Padding Mask 时，若整行被掩码为 `-inf`，`(-inf) - (-inf)` 会产生 `NaN`，工程上常在减法前对全 `-inf` 行做保护或用 `torch.nan_to_num(out, nan=0.0)` 兜底。
- **Online Softmax 访存融合**：CUDA/Triton 生产算子（如 FlashAttention）采用 Online Softmax，单趟遍历同时动态维护最大值 $m$ 和缩放累加和 $d$，将 3 趟 HBM 访存压缩为 1~2 趟。

> **⚠️ 雷区：** 面试时只答“减最大值防止上溢”会丢一半分数，务必补齐“也防止全负数下溢导致分母为 0”，以及“FP16/BF16 输入必须在 FP32 中计算归约再转回原精度”。

**常见追问**：在计算交叉熵损失（CrossEntropyLoss）时，为什么生产框架更推荐直接计算 LogSoftmax（LogSumExp 技巧）而不是先算 Softmax 再取 log？

**核验资料**：[小红书面经原帖1](https://www.xiaohongshu.com/explore/6ae56c30000000001a023a30)；[小红书面经原帖2](https://www.xiaohongshu.com/explore/6aa38afc000000000b0028ba)

---

## 8. 手撕代码：使用 PyTorch 实现分组查询注意力（Grouped-Query Attention, GQA）前向计算，并说明扩展 K/V 头时 repeat_interleave 与 repeat 的区别？

> 原题 ID：`q6033`

**高频程度**：★★★★

**考察点**：GQA 分组查询注意力前向计算实现，以及 repeat_interleave 与 repeat 在多头分组映射与内存布局上的本质区别

**回答框架**：

1) 核心结论：GQA 将 Q 头按组共享更少的 KV 头以压缩 KV Cache 带宽与显存；2) 代码实现：完整写出 Q/K/V 投影、reshape、KV 组扩展与 SDPA 计算；3) 核心对比：拆解 repeat_interleave（逐元素重复）与 repeat（整块平铺）的逻辑错误差异，以及 expand+reshape 零拷贝优化；4) 工程取舍：MHA/GQA/MQA 显存与精度权衡。

**参考回答**：

**回答：**

Grouped-Query Attention（GQA）是介于 MHA 与 MQA 之间的折中架构：将 `num_q_heads` 个查询头均分为 `num_kv_heads` 组，每组内 `group_size = num_q_heads // num_kv_heads` 个 Q 头共享同一组 K/V 头，从而将 Decode 阶段的 KV Cache 显存占用和 HBM 读取带宽同比压缩为原来的 `1 / group_size`。

在扩展 KV 头时，必须让同一个 KV 头相邻重复以对齐同组 Q 头，因此应使用 `repeat_interleave`（或零拷贝 `expand + reshape`），而不能直接用 `repeat`。

**详细展开：**

**1. PyTorch 手撕 GQA 前向实现：**
```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class GroupedQueryAttention(nn.Module):
    def __init__(self, d_model: int, num_q_heads: int, num_kv_heads: int):
        super().__init__()
        assert d_model % num_q_heads == 0
        assert num_q_heads % num_kv_heads == 0
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.group_size = num_q_heads // num_kv_heads
        self.head_dim = d_model // num_q_heads

        self.q_proj = nn.Linear(d_model, num_q_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        B, S, D = x.shape
        q = self.q_proj(x).view(B, S, self.num_q_heads, self.head_dim).transpose(1, 2)   # (B, Hq, S, d)
        k = self.k_proj(x).view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)  # (B, Hkv, S, d)
        v = self.v_proj(x).view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)  # (B, Hkv, S, d)

        # 将 KV 头从 Hkv 扩展至 Hq：同组连续重复
        if self.group_size > 1:
            k = k.repeat_interleave(self.group_size, dim=1)
            v = v.repeat_interleave(self.group_size, dim=1)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if attn_mask is not None:
            scores = scores.masked_fill(attn_mask == 0, float("-inf"))
        attn = F.softmax(scores.float(), dim=-1).to(q.dtype)
        out = torch.matmul(attn, v)  # (B, Hq, S, d)
        out = out.transpose(1, 2).contiguous().view(B, S, D)
        return self.o_proj(out)
```

**2. `repeat_interleave` vs `repeat` 的本质区别：**
- 设 `num_kv_heads = 2`（记为 `[K0, K1]`），`group_size = 2`，`num_q_heads = 4`（`[Q0, Q1]` 属组 0，`[Q2, Q3]` 属组 1）：
  - **`k.repeat_interleave(2, dim=1)`**：沿 `dim=1` **逐元素连续重复**，结果为 `[K0, K0, K1, K1]`，严格保证 `(Q0, Q1)` 绑定 `K0`、`(Q2, Q3)` 绑定 `K1`，与预训练权重分组完全一致。
  - **`k.repeat(1, 2, 1, 1)`**：沿 `dim=1` **整块平铺重复**，结果为 `[K0, K1, K0, K1]`，导致 `Q1` 错配到 `K1`、`Q2` 错配到 `K0`。虽然从零随机初始化训练时网络可自行适应，但加载 Llama-3 / Qwen 等预训练权重时会导致输出完全崩坏！
- **复杂度分析**：时间复杂度 $O(B H_q S^2 d)$；KV 投影参数与 KV Cache 显存降为 MHA 的 $H_{kv} / H_q$。

**加分项：**

- **零拷贝优化（生产级写法）**：`repeat_interleave` 会真实分配显存并拷贝 KV 张量；实际生产中（如 Llama 官方代码和 FlashAttention2/3）优先采用 `q.view(B, Hkv, group_size, S, d)` 与 `k.unsqueeze(2)` 广播相乘，或用 `k[:, :, None, :, :].expand(B, Hkv, group_size, S, d)`（甚至在 CUDA Kernel 内按 `head_idx // group_size` 索引），彻底消除显存拷贝开销。
- **Tensor Parallel 切分约束**：当 TP 度大于 `num_kv_heads`（例如 Qwen2.5-7B 只有 4 个 KV 头却跑 TP=8）时，推理引擎需要在每两张卡上复制同一份 KV 头，此时单卡 KV Cache 压缩收益达到下限。

> **⚠️ 雷区：** 切忌把 `k.expand(...).reshape(...)` 当成绝对零拷贝——当 `expand` 后的非连续张量调用 `reshape` 时，PyTorch 仍会隐式触发 `contiguous()` 拷贝显存；真正的零拷贝是在计算 `matmul` 时保留 5D 视图 `q(B, Hkv, G, S, d) @ k(B, Hkv, 1, d, S)` 直接利用广播，或交由支持原生 GQA 的 `F.scaled_dot_product_attention(..., enable_gqa=True)`。

**常见追问**：在 Decode 阶段（S_q = 1），把 Q 变形为 (B, Hkv, group_size, d) 后与 K 直接做矩阵乘，为什么能把原本的 GEMV 变成小 GEMM 并显著提升 Tensor Core 利用率？

**核验资料**：[小红书面经原帖1](https://www.xiaohongshu.com/explore/6a6efa530000000028005c8c)；[小红书面经原帖2](https://www.xiaohongshu.com/explore/6aa38afc000000000b0028ba)

---

## 9. 手撕代码：使用 PyTorch 实现 GQA（Grouped-Query Attention），要求支持推理阶段的 KV Cache 增量更新（past_key_values）、Batch 与变长序列 Attention 计算？

> 原题 ID：`q6034`

**高频程度**：★★★★

**考察点**：支持 KV Cache 增量更新与变长序列（Padding Mask + 因果偏移掩码）的工业级 GQA 推理实现

**回答框架**：

1) 核心结论：推理分 Prefill 与 Decode 两阶段，通过 past_key_values 缓存历史 KV 避免重复计算，并结合 attention_mask 与因果偏置处理变长 Batch；2) 关键机制：拼接顺序、动态因果掩码构造（past_len 偏移）及零拷贝 GQA 分组；3) 代码实现：完整可运行的 PyTorch 模块；4) 工程边界：变长 Padding 浪费与 Ragged/PagedAttention 演进。

**参考回答**：

**回答：**

在自回归推理中，GQA 结合 KV Cache 的核心是将历史 Token 的 K/V 按 `(B, H_kv, S_past, head_dim)` 缓存（注意只存压缩后的 `H_kv` 份而非扩展后的 `H_q` 份），每步增量输入 `S_new` 个 Token 后先做线性投影再沿序列维与缓存拼接。

面对 Batch 内变长序列，需同时融合两类 Mask：一是基于 `past_len` 偏移构造的动态因果掩码（确保第 `i` 个新 Token 只能看到所有历史 Token 及前 `i` 个新 Token），二是输入 `attention_mask` 屏蔽 Padding 位置。

**详细展开：**

**1. PyTorch 手撕实现（支持 KV Cache + Batch 变长序列 + 5D 广播 GQA）：**
```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class GQACacheAttention(nn.Module):
    def __init__(self, d_model: int, num_q_heads: int, num_kv_heads: int):
        super().__init__()
        assert d_model % num_q_heads == 0 and num_q_heads % num_kv_heads == 0
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.group_size = num_q_heads // num_kv_heads
        self.head_dim = d_model // num_q_heads

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,                                   # (B, S_new, D)
        attention_mask: torch.Tensor | None = None,        # (B, S_total), 1=有效, 0=padding
        past_key_values: tuple[torch.Tensor, torch.Tensor] | None = None,
    ):
        B, S_new, D = x.shape
        q = self.q_proj(x).view(B, S_new, self.num_kv_heads, self.group_size, self.head_dim)
        q = q.permute(0, 2, 3, 1, 4)  # (B, H_kv, G, S_new, d)

        k_new = self.k_proj(x).view(B, S_new, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v_new = self.v_proj(x).view(B, S_new, self.num_kv_heads, self.head_dim).transpose(1, 2)

        # 1) 增量更新 KV Cache（缓存未扩展的 H_kv，节省显存）
        if past_key_values is not None:
            past_k, past_v = past_key_values
            k = torch.cat([past_k, k_new], dim=2)  # (B, H_kv, S_total, d)
            v = torch.cat([past_v, v_new], dim=2)
        else:
            k, v = k_new, v_new
        present_kv = (k, v)
        S_total = k.size(2)
        past_len = S_total - S_new

        # 2) 零拷贝广播计算 Attention Scores: (B, H_kv, G, S_new, S_total)
        scores = torch.matmul(q, k.unsqueeze(2).transpose(-2, -1)) / math.sqrt(self.head_dim)

        # 3) 动态因果掩码：当 S_new > 1（Prefill 或 Chunked Prefill / 投机解码）时生效
        if S_new > 1:
            q_pos = torch.arange(past_len, S_total, device=x.device)[:, None]
            k_pos = torch.arange(S_total, device=x.device)[None, :]
            causal_mask = k_pos <= q_pos  # (S_new, S_total)
            scores = scores.masked_fill(~causal_mask[None, None, None, :, :], float("-inf"))

        # 4) 变长序列 Padding Mask: (B, 1, 1, 1, S_total)
        if attention_mask is not None:
            pad_mask = attention_mask[:, None, None, None, :] == 0
            scores = scores.masked_fill(pad_mask, float("-inf"))

        attn = F.softmax(scores.float(), dim=-1).to(q.dtype)
        attn = torch.nan_to_num(attn, nan=0.0)  # 防止全被 mask 的 padding 行产生 NaN
        out = torch.matmul(attn, v.unsqueeze(2))  # (B, H_kv, G, S_new, d)
        out = out.permute(0, 3, 1, 2, 4).contiguous().view(B, S_new, D)
        return self.o_proj(out), present_kv
```

**2. 关键设计与复杂度分析：**
- **复杂度对比**：开启 KV Cache 后，单步 Decode 的计算复杂度从 $O(B H_q S^2 d)$ 降至 $O(B H_q S d)$，但访存成为瓶颈（每步需从 HBM 读全部 `2 * B * H_kv * S_total * d` 字节）。
- **左填充（Left Padding）约定**：批量自回归生成时，Batch 内变长 Prompt 通常做左填充，使得所有样本最新生成的 Token 对齐在最右侧，配合 `position_ids` 偏移保证 RoPE 位置编号准确。

**加分项：**

- **预分配 Static Cache 避免 `torch.cat` 碎片化**：上面手撕版用 `torch.cat` 清晰易懂，但每步重分配显存并拷贝历史 KV 会导致 $O(S^2)$ 拷贝开销且无法被 CUDA Graph 捕获；生产引擎（vLLM / TRT-LLM）全部采用预分配物理块 + Block Table（PagedAttention）或原地切片写入 `cache[:, :, pos:pos+S_new] = k_new`。
- **Ragged / Varlen 无填充计算**：工业级推理用 `flash_attn_varlen_func` 配合 `cu_seqlens` 将变长序列拼接为一维紧凑张量，彻底消除 Padding 计算与显存浪费。

> **⚠️ 雷区：** 千万不要把 `repeat_interleave` 之后的 K/V 存进 `past_key_values`，否则 GQA 的显存压缩优势荡然无存；另外 Chunked Prefill 场景下 `past_len > 0` 且 `S_new > 1`，若直接用 `torch.tril(ones(S_new, S_total))` 会漏掉 `past_len` 的列偏移导致新 Token 看不到历史缓存！

**常见追问**：在 Continuous Batching（连续批处理）中，同一个 Batch 内既有处于 Prefill 阶段的请求又有处于 Decode 阶段的请求，如何统一组织它们的 KV Cache 与 Attention 计算？

**核验资料**：[小红书面经原帖1](https://www.xiaohongshu.com/explore/6af12bb8000000003501c13e)；[小红书面经原帖2](https://www.xiaohongshu.com/explore/6abb5bc7000000001b02e684)

---

## 10. 手撕代码：实现 K-Means 聚类算法？

> 原题 ID：`q6035`

**高频程度**：★★★

**考察点**：K-Means 迭代 EM 流程、向量化欧氏距离计算、K-Means++ 初始化与空簇边界处理

**回答框架**：

1) 核心结论：K-Means 是最小化簇内平方误差（SSE）的硬聚类算法，交替执行“分配样本到最近质心”和“更新质心均值”；2) 代码实现：NumPy 全向量化实现（含 K-Means++ 初始化、空簇兜底与收敛早停）；3) 复杂度分析：时间 O(T·N·K·D)、空间 O(N·K)；4) 工程局限与变体。

**参考回答**：

**回答：**

K-Means 是一种基于欧氏距离的迭代划分聚类算法，目标是最小化所有样本到其所属簇质心的平方误差和（SSE / Inertia）：$J = \sum_{k=1}^K \sum_{x_i \in C_k} \|x_i - \mu_k\|_2^2$。本质上它是高斯混合模型（GMM）在协方差为单位阵且硬分配时的 EM 特例：E 步固定质心将每个样本分配给最近簇，M 步固定分配关系将各簇样本均值作为新质心，反复迭代直至质心位移小于阈值或达到最大迭代次数。

**详细展开：**

**1. NumPy 向量化完整实现（含 K-Means++ 初始化与空簇处理）：**
```python
import numpy as np

def kmeans_plus_plus_init(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    n_samples = X.shape[0]
    centroids = np.empty((k, X.shape[1]), dtype=X.dtype)
    centroids[0] = X[rng.integers(0, n_samples)]
    for i in range(1, k):
        # 计算每个样本到已选质心的最小平方距离
        dists_sq = np.min(np.sum((X[:, None, :] - centroids[:i][None, :, :]) ** 2, axis=2), axis=1)
        probs = dists_sq / (np.sum(dists_sq) + 1e-12)
        centroids[i] = X[rng.choice(n_samples, p=probs)]
    return centroids

def kmeans(X: np.ndarray, k: int, max_iters: int = 100, tol: float = 1e-4, seed: int = 42):
    """X: (N, D) float array; returns (centroids, labels, inertia)"""
    assert 1 <= k <= X.shape[0], "k must be in [1, N]"
    rng = np.random.default_rng(seed)
    centroids = kmeans_plus_plus_init(X, k, rng)

    for _ in range(max_iters):
        # 利用 ||x - c||^2 = ||x||^2 + ||c||^2 - 2 x·c 避免构造 (N, K, D) 3D 大张量
        x_norm2 = np.sum(X ** 2, axis=1, keepdims=True)        # (N, 1)
        c_norm2 = np.sum(centroids ** 2, axis=1)[None, :]      # (1, K)
        dists_sq = np.maximum(x_norm2 + c_norm2 - 2.0 * (X @ centroids.T), 0.0)
        labels = np.argmin(dists_sq, axis=1)

        # 更新质心，并处理空簇边界情况
        new_centroids = np.empty_like(centroids)
        for j in range(k):
            mask = (labels == j)
            if np.any(mask):
                new_centroids[j] = X[mask].mean(axis=0)
            else:
                # 空簇兜底：选取当前离质心最远的样本作为新质心
                farthest_idx = np.argmax(np.min(dists_sq, axis=1))
                new_centroids[j] = X[farthest_idx]

        # 检查质心最大移动距离是否收敛
        shift = np.linalg.norm(new_centroids - centroids, axis=1).max()
        centroids = new_centroids
        if shift < tol:
            break

    final_dists_sq = np.sum((X - centroids[labels]) ** 2, axis=1)
    return centroids, labels, float(np.sum(final_dists_sq))
```

**2. 复杂度与收敛性分析：**
- **时间复杂度**：单轮距离矩阵乘法 `X @ centroids.T` 为 $O(N K D)$，总计 $O(T N K D)$（$T$ 为迭代轮数）；矩阵乘写法可直接调用 BLAS GEMM，比 3D 广播快一个数量级且显存/内存仅 $O(NK)$。
- **收敛性保证**：E 步和 M 步均严格单调非增目标函数 $J$，且划分方案有限，因此必然在有限步内收敛，但因目标函数非凸，只能保证局部最优。

**加分项：**

- **大规模向量检索中的工程加速（FAISS IVF）**：当 $N$ 达亿级时，使用 Mini-Batch K-Means 每次采样小批量按滑动步长更新质心，或利用三角不等式（Elkan 算法）跳过大量不可能成为最近质心的距离计算。
- **K 值选择与特征预处理**：工程上需先做 `StandardScaler` 归一化避免大尺度特征主导欧氏距离；K 值常结合肘部法则（Elbow Method）与轮廓系数（Silhouette Score）确定。

> **⚠️ 雷区：** 手撕时用 `x_norm2 + c_norm2 - 2 * X @ C.T` 务必加 `np.maximum(..., 0.0)` 防止浮点精度误差导致极小负数；同时切忌漏掉“空簇（某簇没有分配到任何样本）”的处理，否则 `X[mask].mean(axis=0)` 会直接产生 `NaN` 污染后续全部迭代。

**常见追问**：K-Means 为什么对非球形分布（如环形、月牙形）和离群点（Outliers）效果很差，工程上分别有哪些替代算法？

**核验资料**：[小红书面经原帖1](https://www.xiaohongshu.com/explore/6b28903f000000002a00de52)

---

## 11. 手撕代码：使用 NumPy 实现 RoPE 旋转位置编码；当模型训练长度为 2048、推理需外推到 8192 时，使用位置插值（Position Interpolation）补全实现，并说明两种做法的差别？

> 原题 ID：`q6036`

**高频程度**：★★★

**考察点**：RoPE 复数旋转位置编码的 NumPy 实现、Position Interpolation 线性位置缩放（2048->8192）及外推与插值的频率分布差异

**回答框架**：

1) 核心结论：RoPE 通过将 Q/K 两两维度旋转 m·theta_i 使点积仅依赖相对位置 (m-n)；PI 将位置索引按训练/推理长度比线性缩小，把外推转化为插值；2) 代码实现：NumPy 实现标准 RoPE 与 scale=4 的 PI-RoPE；3) 核心差异：对比直接外推的 OOD 旋转角爆炸与 PI 的低频/高频分辨代价；4) 进阶演进：NTK-Aware 与 YaRN。

**参考回答**：

**回答：**

RoPE（Rotary Position Embedding）将特征维按两两配对视为复平面向量，对第 $m$ 个 Token 的第 $i$ 对分量施加角度为 $m \theta_i$（其中 $\theta_i = \text{base}^{-2i/d}$）的二维旋转，从而使 $q_m^\top k_n$ 自然只依赖于相对位置 $m-n$。

当训练长度 $L=2048$ 需推理到 $L'=8192$ 时，位置插值（Position Interpolation, PI）将位置索引 $m$ 线性缩放为 $m' = m \cdot \frac{L}{L'} = \frac{m}{4}$，把超出训练分布的外推问题转化为落在 $[0, 2048]$ 内的插值问题。

**详细展开：**

**1. NumPy 手撕 RoPE 与 Position Interpolation（2048 → 8192）：**
```python
import numpy as np

def precompute_rope_freqs(
    seq_len: int,
    head_dim: int,
    base: float = 10000.0,
    train_len: int = 2048,
    use_pi: bool = False,
):
    assert head_dim % 2 == 0
    # 逆频率 theta_i = base^(-2i/d), shape: (head_dim // 2,)
    inv_freq = 1.0 / (base ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))
    positions = np.arange(seq_len, dtype=np.float32)

    # Position Interpolation: 将 [0, 8192) 线性压缩回训练区间 [0, 2048)
    if use_pi and seq_len > train_len:
        scale = seq_len / train_len  # 8192 / 2048 = 4.0
        positions = positions / scale

    angles = np.outer(positions, inv_freq)  # (seq_len, head_dim // 2)
    return np.cos(angles), np.sin(angles)

def apply_rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """x: (B, H, S, D), 采用交错配对 (x_{2i}, x_{2i+1})"""
    x_even = x[..., 0::2]
    x_odd  = x[..., 1::2]
    # 广播 cos/sin 到 (1, 1, S, D//2)
    cos = cos[None, None, :, :]
    sin = sin[None, None, :, :]
    out = np.empty_like(x)
    out[..., 0::2] = x_even * cos - x_odd * sin
    out[..., 1::2] = x_even * sin + x_odd * cos
    return out

# 使用示例：推理长度 8192，训练长度 2048
cos_pi, sin_pi = precompute_rope_freqs(seq_len=8192, head_dim=128, train_len=2048, use_pi=True)
```

**2. 直接外推 vs 位置插值（PI）的核心差别：**
- **直接外推（Direct Extrapolation）**：当 $m > 2048$ 时，低频维度的旋转角 $m\theta_i$ 进入训练从未见过的 OOD 角度区间，导致 Attention Score 的内积分布剧烈振荡、困惑度（PPL）瞬间爆炸。
- **位置插值（PI）**：所有位置 $m' \in [0, 2048)$ 严格落在预训练见过的角度上界内，Attention 分布平滑得多，仅需少量长文本微调（几百步）即可恢复高精度；但缺点是**所有频率统一除以 4**，导致原本负责刻画局部近邻位置的高频维度分辨率也缩小了 4 倍，相邻 Token 变得更难区分。
- **复杂度分析**：预计算频率表时间与空间均为 $O(S \cdot D)$；应用旋转为纯逐元素操作，时间复杂度 $O(B H S D)$，不增加 Attention 矩阵复杂度。

**加分项：**

- **从 PI 到 NTK-Aware / YaRN 的演进**：为解决 PI 损伤高频局部信息的问题，NTK-Aware 通过增大 `base` 实现“高频少缩放、低频多缩放”；YaRN 进一步按波长将维度划分为高频（不插值）、中频（平滑过渡）与低频（PI 插值）三段，并引入注意力温度缩放因子 $\sqrt{1/t} = 0.1\ln s + 1$，成为 DeepSeek/Qwen/Llama3 长上下文主流方案。

> **⚠️ 雷区：** 切忌把 PI 误写成“直接把 Attention 矩阵插值”或“只在 Q 上缩放不在 K 上缩放”——PI 是对 Q 和 K 的位置索引 $m, n$ 同步缩放 $1/s$；另外不微调直接用纯 PI 扩大 4 倍虽比直接外推好，但零样本 PPL 仍会明显退化，必须配合短期长文微调或改用 Dynamic NTK / YaRN。

**常见追问**：NTK-Aware RoPE 通过调大 base（如从 10000 增大到 500000）来扩展上下文，它在数学上是如何实现对高频和低频维度差异化缩放的？

**核验资料**：[小红书面经原帖1](https://www.xiaohongshu.com/explore/6b1935900000000028023f55)

---

## 12. 在 RoPE 的代码实现中，相邻两维配对（x[..., 0::2] 交错分组）与前后半分组（half-split）两种实现方式是否数学等价？

> 原题 ID：`q6037`

**高频程度**：★★★

**考察点**：RoPE 交错分组（interleaved）与前后半分组（half-split）的正交置换数学等价性及权重加载兼容性约束

**回答框架**：

1) 核心结论：从头训练时两者完全数学等价（差一个固定置换矩阵 P），但加载已训练权重时不可混用；2) 数学证明：利用置换矩阵 P 的正交性 P^T P = I 证明内积严格不变；3) 代码验证：PyTorch 给出两种实现及置换映射验证；4) 工程原因：为何 HuggingFace 选 half-split 而原论文用交错分组。

**参考回答**：

**回答：**

**在从头训练的数学表达能力上，两种实现完全等价；但在加载已训练好的模型权重做推理时，两者绝对不能互换。** 本质上，交错分组（Llama 原版/RoFormer：`(x_0, x_1), (x_2, x_3)`）与前后半分组（HuggingFace Transformers：`(x_0, x_{d/2}), (x_1, x_{d/2+1})`）只相差一个固定维度的**置换矩阵 $P$**，由于置换矩阵是正交矩阵（$P^\top P = I$），只要投影权重 $W_Q, W_K$ 的输出行按同一置换重排，两者算出的 Attention 分数逐 bit 等价。

**详细展开：**

**1. 数学等价性严格证明：**
设 $d$ 维向量 $x$ 在交错分组下的旋转矩阵为块对角阵 $R_{\text{inter}}(m)$，置换矩阵 $P$ 将交错排列映射到前后半排列：$x_{\text{half}} = P x_{\text{inter}}$，则前后半分组对应的旋转矩阵恰好为 $R_{\text{half}}(m) = P R_{\text{inter}}(m) P^\top$。
若令新投影权重为 $W'_Q = P W_Q, W'_K = P W_K$，则：
$$(R_{\text{half}}(m) q')^\top (R_{\text{half}}(n) k') = (P R_{\text{inter}}(m) P^\top P q)^\top (P R_{\text{inter}}(n) P^\top P k) = q^\top R_{\text{inter}}(m)^\top P^\top P R_{\text{inter}}(n) k = (R_{\text{inter}}(m) q)^\top (R_{\text{inter}}(n) k)$$
因此两套实现定义的是完全同构的函数空间，优化轨迹在同等初始化置换下完全一致。

**2. 代码对比与置换等价性验证：**
```python
import torch

def rope_interleaved(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # cos, sin: (S, D//2); 配对 (0,1), (2,3)...
    x0, x1 = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x0 * cos - x1 * sin
    out[..., 1::2] = x0 * sin + x1 * cos
    return out

def rope_half_split(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # cos, sin: (S, D//2); 配对 (0, D//2), (1, D//2+1)...
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

# 验证：对 q, k 做交错 -> 前后半置换后，点积严格一致
D = 64
q = torch.randn(1, 1, 8, D)
k = torch.randn(1, 1, 8, D)
angles = torch.randn(8, D // 2)
cos, sin = angles.cos(), angles.sin()

perm = torch.cat([torch.arange(0, D, 2), torch.arange(1, D, 2)])  # 置换索引 P
s_inter = rope_interleaved(q, cos, sin) @ rope_interleaved(k, cos, sin).transpose(-1, -2)
s_half  = rope_half_split(q[..., perm], cos, sin) @ rope_half_split(k[..., perm], cos, sin).transpose(-1, -2)
assert torch.allclose(s_inter, s_half, atol=1e-5)
```
- **复杂度分析**：两者计算量均为 $O(B H S D)$，但访存模式不同。

**加分项：**

- **为什么 HuggingFace / FlashAttention 更偏好 half-split？** 交错分组的 `0::2` 与 `1::2` 跨步切片在 PyTorch 算子级会导致非连续内存读取；而 `half-split` 的前后半段各自在内存上**完全连续**，更利于向量化 SIMD/GPU `float4` 合并加载（单次连续读 64 维再做 `rotate_half`）。
- **权重转换踩坑案例**：将 Meta 原版 Llama（交错 RoPE）权重转换为 HuggingFace 格式时，转换脚本专门对 `q_proj.weight` 和 `k_proj.weight` 做了 `view(n_heads, head_dim // 2, 2, hidden).transpose(1, 2)` 的行置换，这就是为什么 HF 版 Llama 能用 `half-split` 对齐原版精度。

> **⚠️ 雷区：** 面试切忌只回答“完全等价”而漏掉**权重绑定前提**——一旦模型训练完成，每个通道学到的高频/低频频率已经固化在 `W_q / W_k` 中，若推理引擎（如自研 CUDA/Triton Kernel）写反了配对方式且没对权重做相应置换，生成结果会直接乱码。

**常见追问**：在写 CUDA/Triton 的 Fused RoPE Kernel 时，half-split 和 interleaved 两种布局下，线程如何映射寄存器读写才能同时实现 Global Memory 合并访存与零额外开销？

**核验资料**：[小红书面经原帖1](https://www.xiaohongshu.com/explore/6b1935900000000028023f55)

---

## 13. 手撕 CUDA 向量外积（Outer Product）Kernel的核心原理与实现要点是什么？

> 原题 ID：`q6038`

**高频程度**：★★★

**考察点**：CUDA 向量外积（Outer Product）的 2D 网格划分、Shared Memory 缓存复用、float4 向量化写与 Memory-Bound 访存特性

**回答框架**：

1) 核心结论：向量外积 C[i][j] = A[i] * B[j] 算术强度极低（1 FLOP / 4B = 0.25 FLOP/B），是极致 Memory-Bound 算子，核心优化目标是让 C 的写入 100% 合并且最小化 A/B 重复读取；2) 访存设计：2D Tile + Shared Memory 缓存 A_tile/B_tile + 线程粗化（1 线程算 1×4 用 float4 写）；3) 代码实现：完整 CUDA Kernel；4) 性能上限分析。

**参考回答**：

**回答：**

向量外积 $C_{M \times N} = a_M \otimes b_N$（即 $C[i][j] = a[i] \cdot b[j]$）总计算量仅 $MN$ 次乘法，而写入输出矩阵 $C$ 就需要 $4MN$ 字节（FP32），算术强度上限仅为 $0.25\text{ FLOP/Byte}$，是典型的极度 **Memory-Bound** 算子。

高性能实现的核心要点是：

- （1）采用 2D Grid/Block 映射，使 `threadIdx.x` 沿列 `j` 方向连续变化，确保 $C$ 的全局内存写入 100% 合并；
- （2）用 Shared Memory 缓存当前 Tile 对应的 `a_tile` 和 `b_tile`，消除同块内对 `a, b` 的重复全局访存；
- （3）采用线程粗化配合 `float4` 向量化读写，进一步打满 HBM 写带宽。

**详细展开：**

**1. 高性能 CUDA 外积实现（Shared Memory 缓存 + float4 向量化写）：**
```cuda
#define TILE_M 32
#define TILE_N 128  // 32 线程 * 4 float4 = 128 列

__global__ void outer_product_vec4(const float* __restrict__ a,
                                   const float* __restrict__ b,
                                   float* __restrict__ c,
                                   int M, int N) {
    // 每个 Block 计算 TILE_M x TILE_N 子块，blockDim = (32, 8)
    __shared__ float s_a[TILE_M];
    __shared__ float s_b[TILE_N];

    int row_base = blockIdx.y * TILE_M;
    int col_base = blockIdx.x * TILE_N;
    int tid = threadIdx.y * blockDim.x + threadIdx.x;  // 0..255

    // 1) 协作加载当前 Tile 所需的 a[TILE_M] 和 b[TILE_N] 到 Shared Memory
    if (tid < TILE_M && (row_base + tid) < M) {
        s_a[tid] = a[row_base + tid];
    }
    if (tid < TILE_N && (col_base + tid) < N) {
        s_b[tid] = b[col_base + tid];
    }
    __syncthreads();

    // 2) 每个线程负责 1 个 float4 (4 个连续列)，沿行循环处理 TILE_M / blockDim.y = 4 行
    int local_col = threadIdx.x * 4;
    int global_col = col_base + local_col;
    if (global_col >= N) return;

    // 边界全在 N 内且 16B 对齐时走 float4 向量化写
    bool aligned_vec4 = (global_col + 3 < N) && (((uintptr_t)(c + global_col) & 15) == 0) && ((N & 3) == 0);
    float4 b4 = aligned_vec4 ? *reinterpret_cast<float4*>(&s_b[local_col]) : make_float4(0, 0, 0, 0);

    #pragma unroll
    for (int r = threadIdx.y; r < TILE_M; r += blockDim.y) {
        int global_row = row_base + r;
        if (global_row < M) {
            float av = s_a[r];
            if (aligned_vec4) {
                float4 out = make_float4(av * b4.x, av * b4.y, av * b4.z, av * b4.w);
                *reinterpret_cast<float4*>(&c[global_row * N + global_col]) = out;
            } else {
                for (int k = 0; k < 4 && global_col + k < N; ++k) {
                    c[global_row * N + global_col + k] = av * s_b[local_col + k];
                }
            }
        }
    }
}
```

**2. 访存与复杂度分析：**
- **访存优化效果**：相比朴素实现（每元素读 2 次写 1 次全局内存），Shared Memory 缓存使 `a`、`b` 在 Block 内复用 32~128 次，且 `s_a[r]` 在同一 Warp 内触发 Shared Memory 广播（无 Bank Conflict）；外存读写比逼近理论下限 $(4M + 4N + 4MN) \approx 4MN$ 字节（几乎 100% 带宽用于有效写 $C$）。
- **时间/空间复杂度**：时间复杂度 $O(MN / P)$，Shared Memory 占用仅 $(32 + 128) \times 4 = 640\text{B}$/Block，完全不制约 Occupancy。

**加分项：**

- **在真实网络中优先算子融合**：由于外积的算术强度极低，单独落盘巨大矩阵 $C$ 会严重浪费 HBM 带宽；在反向传播（如 `dW += dx ⊗ dy`）或 LoRA/Rank-1 更新中，通常直接把外积融合进下游累加或 GEMM Epilogue，避免 $C$ 写回 HBM。
- **使用 `__ldg()` 只读缓存**：如果不用 Shared Memory，小向量 `a, b` 配合 `__ldg()` 走 Read-Only Texture/L1 缓存也能获得极高命中率，但显式 Shared Memory 缓存可确保在 $M, N$ 极大时依然具备确定性的片上复用。

> **⚠️ 雷区：** 最常见的错误是把 `threadIdx.x` 映射到行 `i`、`threadIdx.y` 映射到列 `j`，导致同一 Warp 的 32 线程跨步写 `c[i * N + j]`，全局内存写带宽瞬间暴跌；另外强转 `float4*` 时若未检查 `N % 4 == 0` 与首地址 16B 对齐，会在奇数行触发 `Misaligned Address` 硬件异常。

**常见追问**：如果外积的结果不是单独写回，而是要原地累加到已有矩阵 C += alpha * (a ⊗ b)（即 BLAS 的 GER 算子），访存流量和指令级优化策略会有什么变化？

**核验资料**：[小红书面经原帖1](https://www.xiaohongshu.com/explore/6b1e90ac000000001401a690)

---

## 14. 请使用 CUDA 手写实现一个全精度（FP32）的 LayerNorm 算子？

> 原题 ID：`q6039`

**高频程度**：★★★

**考察点**：FP32 LayerNorm CUDA Kernel 的单趟 Welford / 两趟归约、Warp Shuffle + Shared Memory 层次归约与 float4 向量化访存

**回答框架**：

1) 核心结论：LayerNorm 按行归约均值与方差，是典型 Memory-Bound 算子，高性能实现采用“1 Block 管 1 行 + float4 向量化加载 + Warp Shuffle/Shared Memory 层次归约”；2) 数值稳定：对比朴素 E[x^2]-E[x]^2 与 Welford 在线算法精度差异；3) 代码实现：给出完整 FP32 CUDA Kernel；4) 复杂度与 H 尺寸适配。

**参考回答**：

**回答：**

FP32 LayerNorm 对输入矩阵 `[N, H]` 的每一行独立计算均值 $\mu$、方差 $\sigma^2$ 并执行仿射变换 $y_i = \gamma_i \frac{x_i - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta_i$。

其核心性能瓶颈在于全局内存读写带宽与行内全局归约延迟。工业级实现通常让 **1 个 Block 负责 1 行**（或小 $H$ 时 1 个 Warp 负责 1 行）：每个线程借助 `float4` 向量化读取多个元素，先在寄存器内通过 **Welford 算法**（防大数抵消）完成局部归约，再通过 **Warp 内 `__shfl_down_sync` + Warp 间 Shared Memory** 两级归约得出整行均值和方差，最后利用 `rsqrtf` 完成归一化写回。

**详细展开：**

**1. FP32 LayerNorm CUDA Kernel 实现（Welford 归约 + Warp/Block 两级合并）：**
```cuda
#include <cuda_runtime.h>
#include <math.h>

struct WelfordData {
    float mean;
    float m2;     // sum of squared diffs
    float count;
};

__device__ __forceinline__ WelfordData welford_combine(WelfordData a, WelfordData b) {
    if (b.count == 0.0f) return a;
    if (a.count == 0.0f) return b;
    float new_count = a.count + b.count;
    float delta = b.mean - a.mean;
    float new_mean = a.mean + delta * (b.count / new_count);
    float new_m2 = a.m2 + b.m2 + delta * delta * (a.count * b.count / new_count);
    return {new_mean, new_m2, new_count};
}

__device__ __forceinline__ WelfordData warp_reduce_welford(WelfordData val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        WelfordData other;
        other.mean  = __shfl_down_sync(0xffffffff, val.mean, offset);
        other.m2    = __shfl_down_sync(0xffffffff, val.m2, offset);
        other.count = __shfl_down_sync(0xffffffff, val.count, offset);
        val = welford_combine(val, other);
    }
    return val;
}

__global__ void layernorm_fp32_kernel(const float* __restrict__ x,
                                      const float* __restrict__ gamma,
                                      const float* __restrict__ beta,
                                      float* __restrict__ y,
                                      int H, float eps) {
    int row = blockIdx.x;
    const float* row_x = x + row * H;
    float* row_y = y + row * H;

    // 1) 线程内 Welford 局部归约（步长 blockDim.x 保证合并读）
    WelfordData local = {0.0f, 0.0f, 0.0f};
    for (int col = threadIdx.x; col < H; col += blockDim.x) {
        float v = row_x[col];
        local.count += 1.0f;
        float delta = v - local.mean;
        local.mean += delta / local.count;
        local.m2 += delta * (v - local.mean);
    }

    // 2) Warp 内归约 -> Shared Memory -> Warp 0 二次归约
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    local = warp_reduce_welford(local);

    __shared__ WelfordData smem[32];  // 最多支持 1024 线程 (32 Warps)
    if (lane == 0) smem[wid] = local;
    __syncthreads();

    int num_warps = (blockDim.x + 31) >> 5;
    WelfordData block_res = (threadIdx.x < num_warps) ? smem[lane] : WelfordData{0.0f, 0.0f, 0.0f};
    if (wid == 0) {
        block_res = warp_reduce_welford(block_res);
        if (lane == 0) smem[0] = block_res;
    }
    __syncthreads();

    float mean = smem[0].mean;
    float inv_std = rsqrtf(smem[0].m2 / (float)H + eps);

    // 3) 归一化并乘加 gamma/beta 写回
    for (int col = threadIdx.x; col < H; col += blockDim.x) {
        float norm = (row_x[col] - mean) * inv_std;
        row_y[col] = norm * gamma[col] + beta[col];
    }
}
```

**2. 关键细节与复杂度分析：**
- **为什么用 Welford 而非 $E[x^2] - E[x]^2$？** 当输入均值很大、方差很小时（如 $x \approx 10^4 + \mathcal{N}(0, 1)$），$E[x^2]$ 与 $(E[x])^2$ 在 FP32 下相减会发生严重灾难性抵消（Catastrophic Cancellation）甚至算出负方差；Welford 全程基于差值递推，数值极其稳定且只需单趟读完即可拿到均值和方差。
- **访存与复杂度**：时间复杂度 $O(NH / P)$；当 $H$ 较小（如 $H \le 4096$）时，可将 `row_x` 缓存在寄存器或 Shared Memory 中，将全局内存读从 2 趟降为 1 趟（总访存仅读 $x, \gamma, \beta$ + 写 $y$）。

**加分项：**

- **向量化与多路分发（Dispatch）**：在 OneFlow / Apex / Triton 中，当 `H % 4 == 0` 时用 `float4` 向量化加载，且按 `H` 大小分为 Warp-level（$H \le 1024$，全程零 `__syncthreads()`）、Block-Smem-level（$H \le 8192$，缓存输入省 1 趟 HBM 读）和 Block-TwoPass-level（超大 $H$）三条模板路径。
- **单周期 `rsqrtf`**：用硬件特殊函数单元（SFU）指令 `rsqrtf(var + eps)` 替代 `1.0f / sqrtf(...)`，减少一次耗时极长的浮点除法。

> **⚠️ 雷区：** 面试时写两级归约最容易在第二次归约时漏掉 `if (threadIdx.x < num_warps)` 边界清零，导致未参与计算的 lane 把垃圾值混入 Welford 合并；另外 LayerNorm 的方差必须除以 `H`（有偏方差 `unbiased=False`），切勿误除以 `H - 1`。

**常见追问**：在 Transformer 训练中，LayerNorm 的反向传播（Backward）需要同时计算 dx、dgamma 和 dbeta，如何在 CUDA 中避免所有行对 dgamma/dbeta 做 atomicAdd 引发的严重原子竞争？

**核验资料**：[小红书面经原帖1](https://www.xiaohongshu.com/explore/6b115df2000000000202fab0)

---

## 15. 给定一个真实 Query，如果要用代码实现 GRPO 强化学习训练全流程，你会如何组织 Rollout、Reward、Logprob、Advantage、Loss 计算与参数 Update？

> 原题 ID：`q6040`

**高频程度**：★★★

**考察点**：GRPO（Group Relative Policy Optimization）端到端工程流水线：无 Critic 组内归一化优势、KL 散度估计与 PPO-Clip 迭代更新

**回答框架**：

1) 核心结论：GRPO 去掉 Critic 网络，对同一 Query 采样 G 条输出用组内标准化奖励计算 Advantage，显存减半；2) 六阶段数据流：Rollout -> Reward -> Old/Ref Logprob -> Group Advantage -> Clipped Surrogate + KL Loss -> Update；3) 代码实现：完整可运行的 PyTorch 训练步代码；4) 工程架构：推理/训练引擎解耦与权重同步。

**参考回答**：

**回答：**

GRPO（Group Relative Policy Optimization，DeepSeek-R1 核心算法）通过**去掉独立的 Critic 价值网络**大幅降低 RLHF 显存与训练复杂度：给定一个真实 Query $q$，用当前策略采样一组 $G$ 条完整回答 $\{o_1, \dots, o_G\}$，经规则/模型打分得到奖励 $\{r_1, \dots, r_G\}$，直接在组内做 Z-score 标准化得到优势值 $A_i = \frac{r_i - \text{mean}(r)}{\text{std}(r) + \epsilon}$，再用 PPO-Clip 策略梯度损失加无偏 KL 散度惩罚项多轮更新策略参数。

**详细展开：**

**1. GRPO 单步训练全流程代码组织（PyTorch 核心骨架）：**
```python
import torch
import torch.nn.functional as F

def compute_token_logprobs(model, input_ids: torch.Tensor, prompt_len: int) -> torch.Tensor:
    """计算生成段每个 token 的 log p(a_t | s_t), shape: (G, resp_len)"""
    logits = model(input_ids).logits[:, prompt_len - 1 : -1, :]   # 对齐 next-token 预测
    target = input_ids[:, prompt_len:]
    log_probs = F.log_softmax(logits.float(), dim=-1)
    return log_probs.gather(dim=-1, index=target.unsqueeze(-1)).squeeze(-1)

def grpo_train_step(policy_model, ref_model, optimizer, prompt_ids, reward_fn,
                    group_size: int = 8, mu_epochs: int = 2, clip_eps: float = 0.2, beta_kl: float = 0.04):
    prompt_len = prompt_ids.size(1)

    # 1) Rollout 阶段：同一 Query 复制 G 份，高温度采样 G 条完整轨迹（不构建计算图）
    policy_model.eval()
    with torch.no_grad():
        expanded_prompts = prompt_ids.repeat(group_size, 1)
        full_ids, resp_mask = policy_model.generate_with_mask(expanded_prompts)  # (G, L), (G, resp_len)

        # 2) Reward 阶段：规则校验（如数学/代码单测）或 RM 打分 -> (G,)
        rewards = reward_fn(full_ids, prompt_len).float()

        # 3) Logprob 阶段：一次性缓存采样策略 old_logp 与参考策略 ref_logp
        old_logp = compute_token_logprobs(policy_model, full_ids, prompt_len)    # (G, resp_len)
        ref_logp = compute_token_logprobs(ref_model, full_ids, prompt_len)       # (G, resp_len)

        # 4) Advantage 阶段：组内相对归一化，广播到该轨迹所有有效 token
        adv = (rewards - rewards.mean()) / (rewards.std(unbiased=False) + 1e-8)  # (G,)
        adv = adv.unsqueeze(-1)                                                  # (G, 1)

    # 5) Loss 与 Update 阶段：对同一批 Rollout 数据执行 mu 轮 PPO-Clip 更新
    policy_model.train()
    for _ in range(mu_epochs):
        new_logp = compute_token_logprobs(policy_model, full_ids, prompt_len)
        ratio = torch.exp(new_logp - old_logp)
        surr1 = ratio * adv
        surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
        pg_loss = -torch.minimum(surr1, surr2)

        # Schulman 无偏非负 KL 近似: exp(ref - new) - (ref - new) - 1 >= 0
        kl_div = torch.exp(ref_logp - new_logp) - (ref_logp - new_logp) - 1.0

        # 仅在有效生成 token（mask=1）上求均值，避免 padding 污染
        token_loss = (pg_loss + beta_kl * kl_div) * resp_mask
        loss = (token_loss.sum(dim=1) / resp_mask.sum(dim=1).clamp(min=1)).mean()

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy_model.parameters(), 1.0)
        optimizer.step()
    return float(loss.item())
```

**2. 关键工程与算法细节：**
- **KL 放在 Loss 而非 Reward 中**：与 PPO 把 KL 减在 token reward 里不同，GRPO 直接以解析项 $D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})$ 加进 Loss，梯度方差更低且严格非负。
- **长度归一化与 Mask 对齐**：必须对 Prompt 部分和 EOS 之后的 Padding 置 `resp_mask = 0`，避免模型把 Prompt 的拟合误差当成策略梯度更新。

**加分项：**

- **生产级异构解耦（veRL / OpenRLHF 架构）**：Rollout 阶段是严重 Memory-Bound 的自回归生成（占总耗时 70%+），生产中不会直接用 PyTorch `generate`，而是用 vLLM/SGLang 引擎做高速推理 Rollout，再用 FSDP/Megatron 做训练 Update，步间通过 NCCL Broadcast 做毫秒级权重同步。
- **Dr.GRPO / DAPO 长度偏置修复**：原始 GRPO 按单条回答长度各自求均值会导致“错误的长回答被惩罚更轻、正确的短回答权重更大”的长度偏置，后续 DAPO/Dr.GRPO 改为按全 Batch 有效 Token 总数统一做 Token-level Loss 平均，并引入非对称 Clip（`clip_high > clip_low`）防止熵坍缩。

> **⚠️ 雷区：** 常见错误是（1）`old_logp` 没有放在 `torch.no_grad()` 下导致第二次 `backward()` 报计算图释放错误；（2）`group_size` 内所有回答奖励完全相同时（全对或全错），`std == 0`，若不加 `1e-8` 会直接出现 `NaN`（此时 `adv=0`，该 Query 梯度自然为 0，高效框架如 DAPO 甚至会在采样阶段动态过滤掉全对/全错组）。

**常见追问**：在千卡规模的 GRPO 训练中，同一组 G 条 Rollout 回答长度差异极大（长尾效应），如何解决推理侧的 GPU 空等气泡问题？

**核验资料**：[小红书面经原帖1](https://www.xiaohongshu.com/explore/6b03a52b00000000160319d1)

---

## 16. 手撕工程题：请编码实现一个深度学习计算图离线图优化的核心算法流程（例如基于拓扑排序遍历计算图并执行图优化 Pass）？

> 原题 ID：`q6041`

**高频程度**：★★★

**考察点**：深度学习计算图 IR 建模、Kahn 拓扑排序遍历框架、PassManager 调度及常量折叠/死代码消除/算子融合落地

**回答框架**：

1) 核心结论：离线图优化采用“IR 表示 + PassManager 流水线”，通过拓扑排序保证依赖序执行前向优化 Pass，逆拓扑序执行死代码消除；2) 核心算法：Kahn 拓扑排序 + 典型 Pass（常量折叠、Conv+BN/Linear+ReLU 融合、DCE）；3) 代码实现：完整可运行 Python 图优化引擎；4) 工程保障：等价性校验与多轮不动点迭代。

**参考回答**：

**回答：**

深度学习计算图离线优化（如 TensorRT、TVM Relax、TorchInductor）的核心架构是 **SSA 风格 DAG 计算图 IR + 多 Pass 流水线（PassManager）**。执行时，前向优化 Pass（常量折叠、公共子表达式消除 CSE、模式匹配算子融合）沿**拓扑排序（Topological Sort）**从输入向输出遍历，确保处理任意节点前其所有前驱均已就绪；清理类 Pass（死代码消除 DCE）则沿**逆拓扑序**从图输出反向标记存活节点并回收孤立节点。

**详细展开：**

**1. Python 手撕离线图优化框架（拓扑排序 + 算子融合 + 死代码消除）：**
```python
from collections import deque
from dataclasses import dataclass, field

@dataclass
class Node:
    name: str
    op: str                                # e.g., "Input", "Linear", "ReLU", "LinearReLU"
    inputs: list[str] = field(default_factory=list)
    attrs: dict = field(default_factory=dict)

class Graph:
    def __init__(self):
        self.nodes: dict[str, Node] = {}
        self.outputs: list[str] = []

    def add_node(self, node: Node):
        self.nodes[node.name] = node

    def build_users(self) -> dict[str, list[str]]:
        users = {name: [] for name in self.nodes}
        for n in self.nodes.values():
            for inp in n.inputs:
                if inp in users:
                    users[inp].append(n.name)
        return users

    def topo_sort(self) -> list[str]:
        """Kahn 算法拓扑排序，同时检测非法环路"""
        users = self.build_users()
        in_deg = {name: sum(1 for inp in n.inputs if inp in self.nodes) for name, n in self.nodes.items()}
        q = deque([name for name, d in in_deg.items() if d == 0])
        order = []
        while q:
            cur = q.popleft()
            order.append(cur)
            for nxt in users[cur]:
                in_deg[nxt] -= 1
                if in_deg[nxt] == 0:
                    q.append(nxt)
        if len(order) != len(self.nodes):
            raise ValueError("Graph contains a cycle!")
        return order

def fuse_linear_relu_pass(g: Graph) -> bool:
    """模式匹配融合：单消费者的 Linear -> ReLU 融合为 LinearReLU"""
    changed = False
    users = g.build_users()
    for name in g.topo_sort():
        if name not in g.nodes:
            continue
        node = g.nodes[name]
        if node.op == "ReLU" and len(node.inputs) == 1:
            prev_name = node.inputs[0]
            prev = g.nodes.get(prev_name)
            # 安全条件：prev 必须是 Linear 且仅被当前 ReLU 消费（且本身非图输出）
            if prev and prev.op == "Linear" and len(users[prev_name]) == 1 and prev_name not in g.outputs:
                node.op = "LinearReLU"
                node.inputs = list(prev.inputs)
                node.attrs = {**prev.attrs, **node.attrs}
                changed = True
    return changed

def dce_pass(g: Graph) -> bool:
    """从 graph.outputs 反向 BFS 标记活跃节点，清除所有死节点"""
    alive = set(g.outputs)
    q = deque(g.outputs)
    while q:
        cur = q.popleft()
        for inp in g.nodes[cur].inputs:
            if inp in g.nodes and inp not in alive:
                alive.add(inp)
                q.append(inp)
    dead = [name for name in g.nodes if name not in alive]
    for name in dead:
        del g.nodes[name]
    return len(dead) > 0

def run_pass_manager(g: Graph, max_rounds: int = 5):
    for _ in range(max_rounds):
        c1 = fuse_linear_relu_pass(g)
        c2 = dce_pass(g)
        if not (c1 or c2):
            break
```

**2. 复杂度与安全约束分析：**
- **复杂度**：Kahn 拓扑排序与 DCE 均为线性复杂度 $O(|V| + |E|)$，单轮模式匹配 Pass 同样为 $O(|V| + |E|)$；外层不动点循环通常 2~3 轮即收敛。
- **融合合法性条件**：必须检查前驱节点 `len(users[prev]) == 1` 且 `prev not in g.outputs`，否则融合改写会破坏其他分支的依赖或导致图输出丢失；同时在多输出/残差分支场景下还需检查融合后是否引入环路（Cycle Check）。

**加分项：**

- **Pass 编排顺序（Phase Ordering）**：工业编译器通常先做代数化简与常量折叠（消除冗余节点、暴露更多融合机会），再做算子融合（垂直融合 + 水平融合），接着做 Layout 传播，最后做内存复用（Memory Planning）与 DCE。
- **多输出融合防成环**：当尝试将非相邻的水平节点或跨分支节点融合成一个大 Kernel 时，如果节点 A 到节点 B 存在经过外部节点 C 的路径，强行融合 A 和 B 会形成 `AB -> C -> AB` 死锁环，需借助支配树（Dominator Tree）或可达性检查规避。

> **⚠️ 雷区：** 面试手撕时最常犯两个错误：一是融合 `Linear + ReLU` 时直接删除 `Linear` 而未检查它是否还有其他消费者（例如残差连接 `Residual Add`）；二是在遍历拓扑序列的同时原地修改 `graph.nodes` 却未同步失效或更新 `users` 邻接表，导致后续节点匹配到悬空指针。

**常见追问**：在离线图优化的静态内存规划（Memory Planning）阶段，如何利用拓扑排序后每个张量的生命周期区间实现显存原地复用（Buffer Sharing）？

**核验资料**：[小红书面经原帖1](https://www.xiaohongshu.com/explore/6af9c91c00000000220394e4)

---

## 17. 手撕模型代码：请实现 LSTM（长短期记忆网络）的记忆单元及核心前向计算逻辑？

> 原题 ID：`q6042`

**高频程度**：★★★

**考察点**：LSTM 遗忘门/输入门/输出门与细胞状态加法通路缓解梯度消失的原理，及合并四门 GEMM 的工程加速实现

**回答框架**：

1) 核心结论：LSTM 引入独立细胞状态 C_t 和三个 Sigmoid 门控，用门控加法更新 C_t 构建“梯度高速公路”缓解长程梯度消失；2) 数学公式：写出 f_t, i_t, g_t, o_t 与 C_t, h_t 更新式；3) 代码实现：PyTorch 实现单步 LSTMCell（合并 4 门线性层）与序列展开 LSTM；4) 工程与复杂度分析。

**参考回答**：

**回答：**

LSTM（Long Short-Term Memory）在普通 RNN 的隐藏状态 $h_t$ 之外引入了独立的**细胞状态 $c_t$**，并通过**遗忘门 $f_t$、输入门 $i_t$、候选记忆 $g_t$ 和输出门 $o_t$** 四个门控精细控制信息的保留、写入与暴露。

其缓解梯度消失的核心机制在于 $c_t = f_t \odot c_{t-1} + i_t \odot g_t$ 采用**元素级加法更新**：反向传播时 $\frac{\partial c_t}{\partial c_{t-1}} = f_t$，只要遗忘门接近 1，梯度即可近似无衰减地跨长序列传递。

**详细展开：**

**1. 核心前向公式：**
- 合并投影（工程优化，将 8 次小 GEMM 合并为 2 次大 GEMM）：
  $$[i_t, f_t, g_t, o_t] = W_{ih} x_t + b_{ih} + W_{hh} h_{t-1} + b_{hh}$$
- 门控激活与状态更新：
  $$i_t = \sigma(i_t),\quad f_t = \sigma(f_t),\quad g_t = \tanh(g_t),\quad o_t = \sigma(o_t)$$
  $$c_t = f_t \odot c_{t-1} + i_t \odot g_t,\qquad h_t = o_t \odot \tanh(c_t)$$

**2. PyTorch 手撕实现（工业级合并四门投影 + 遗忘门偏置初始化）：**
```python
import math
import torch
import torch.nn as nn

class CustomLSTMCell(nn.Module):
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        # 将 4 个门的权重合并为一个大矩阵，大幅提升 GEMM 算术强度与 GPU 利用率
        self.w_ih = nn.Linear(input_size, 4 * hidden_size)
        self.w_hh = nn.Linear(hidden_size, 4 * hidden_size)
        self.reset_parameters()

    def reset_parameters(self):
        std = 1.0 / math.sqrt(self.hidden_size)
        for p in self.parameters():
            nn.init.uniform_(p, -std, std)
        # 经典技巧：将遗忘门 bias 初始化为 1.0，使训练初期默认记住历史信息
        with torch.no_grad():
            self.w_ih.bias[self.hidden_size : 2 * self.hidden_size].fill_(1.0)
            self.w_hh.bias[self.hidden_size : 2 * self.hidden_size].fill_(0.0)

    def forward(self, x_t: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor]):
        h_prev, c_prev = state  # (B, H), (B, H)
        gates = self.w_ih(x_t) + self.w_hh(h_prev)  # (B, 4H)
        i, f, g, o = gates.chunk(4, dim=-1)
        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        g = torch.tanh(g)
        o = torch.sigmoid(o)
        c_t = f * c_prev + i * g
        h_t = o * torch.tanh(c_t)
        return h_t, c_t

class CustomLSTM(nn.Module):
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.cell = CustomLSTMCell(input_size, hidden_size)

    def forward(self, x: torch.Tensor, state=None):
        # x: (B, T, D)
        B, T, _ = x.shape
        if state is None:
            h = x.new_zeros(B, self.hidden_size)
            c = x.new_zeros(B, self.hidden_size)
        else:
            h, c = state
        outputs = []
        for t in range(T):
            h, c = self.cell(x[:, t, :], (h, c))
            outputs.append(h)
        return torch.stack(outputs, dim=1), (h, c)
```

**3. 复杂度分析：**
- 单层参数量 $4 H (D + H + 2)$；前向时间复杂度 $O(T B H (D + H))$，因 $h_t$ 强依赖 $h_{t-1}$，时间步维度 $T$ 无法并行（这是其被 Transformer 取代的根本原因）；空间复杂度 $O(B T H)$（反向传播需缓存每步门控激活值）。

**加分项：**

- **跨时间步并行输入投影**：在整序列前向中，`x @ W_ih.T` 与时间步状态无关，cuDNN 实现会先一次性对 `(B*T, D)` 做一次超大 GEMM 算完所有步的输入投影，再在时间循环内仅做 `h_prev @ W_hh.T` 和 Fused Elementwise Gate Kernel，吞吐可提升 2~3 倍。
- **LSTM vs GRU 取舍**：GRU 将遗忘门和输入门合并为更新门 $z_t$、去掉独立 $c_t$，参数和计算量少 25%，在小数据或低延迟端侧场景表现相近，但长序列复杂记忆任务中 LSTM 表达上限略高。

> **⚠️ 雷区：** 切忌说“LSTM 彻底解决了梯度爆炸”——LSTM 缓解的是梯度消失，当权重谱半径过大或序列极长时依然会发生梯度爆炸，因此训练 LSTM 必须配合梯度裁剪（`clip_grad_norm_`）；此外手撕时分别定义 8 个 `nn.Linear` 虽功能正确，但面试官会立刻追问合并 GEMM 的访存与 Launch 开销优化。

**常见追问**：既然 LSTM 因时间步串行依赖无法像 Transformer 那样并行训练，为什么近年来的 Mamba（SSM）和 RWKV 等线性 RNN 架构又能重新实现训练并行？

**核验资料**：[小红书面经原帖1](https://www.xiaohongshu.com/explore/6af9c91c00000000220394e4)

---

## 18. 手撕 CUDA：给定一个 NC 的矩阵（例如 C=4096），请手写按行计算 Softmax 的 CUDA Kernel，要求采用 Warp 内 Shuffle 结合 Warp 间 Shared Memory 完成归约的核心原理与实现要点是什么？

> 原题 ID：`q6043`

**高频程度**：★★★

**考察点**：按行 Safe Softmax CUDA Kernel 的 1 Block 管 1 行映射、Warp Shuffle + Shared Memory 两级归约与在线/寄存器优化

**回答框架**：

1) 核心结论：按行 Softmax 为 Memory-Bound 归约算子，采用 1 Block 负责 1 行，Warp 内 __shfl_down_sync 归约（零共享内存延迟），Warp 间用 Shared Memory 汇总并广播；2) 三趟与在线对比：先拆解清晰的两级归约实现，再给出 Online Softmax 减少 1 趟归约的进阶优化；3) 代码实现：完整 CUDA Kernel（支持 C=4096）；4) 访存与复杂度分析。

**参考回答**：

**回答：**

对 $N \times C$（如 $C=4096$）矩阵按行计算 Softmax 时，每个 Block 负责矩阵的一行（共启动 $N$ 个 Block，每 Block 配 128~512 线程），每线程按步长 `blockDim.x` 合并读取多个列元素。行内求最大值 $m$ 和求指数和 $S$ 均采用**层次归约**：第一级在 Warp 内通过 `__shfl_down_sync` 直接在寄存器间蝶形归约（无需 Shared Memory 和同步），第二级由各 Warp 的 lane 0 写入 Shared Memory，同步后交给 Warp 0 做最终归约并将结果广播给整个 Block。

**详细展开：**

**1. CUDA Kernel 实现（Warp Shuffle + Shared Memory 两级归约，支持任意 C）：**
```cuda
#include <cuda_runtime.h>
#include <float.h>
#include <math.h>

__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        val = fmaxf(val, __shfl_down_sync(0xffffffff, val, offset));
    return val;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        val += __shfl_down_sync(0xffffffff, val, offset);
    return val;
}

__global__ void row_softmax_kernel(const float* __restrict__ x,
                                   float* __restrict__ y, int N, int C) {
    int row = blockIdx.x;
    if (row >= N) return;
    const float* row_x = x + row * C;
    float* row_y = y + row * C;

    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int num_warps = (blockDim.x + 31) >> 5;
    __shared__ float smem[32];  // 最多 1024 线程 -> 32 Warps

    // Step 1: 求行最大值 row_max（线程局部 -> Warp -> Block）
    float max_val = -FLT_MAX;
    for (int col = tid; col < C; col += blockDim.x) {
        max_val = fmaxf(max_val, row_x[col]);
    }
    max_val = warp_reduce_max(max_val);
    if (lane == 0) smem[wid] = max_val;
    __syncthreads();

    float block_max = (tid < num_warps) ? smem[lane] : -FLT_MAX;
    if (wid == 0) {
        block_max = warp_reduce_max(block_max);
        if (lane == 0) smem[0] = block_max;
    }
    __syncthreads();
    float row_max = smem[0];

    // Step 2: 求行指数和 row_sum（同样两级归约）
    float sum_val = 0.0f;
    for (int col = tid; col < C; col += blockDim.x) {
        sum_val += __expf(row_x[col] - row_max);
    }
    sum_val = warp_reduce_sum(sum_val);
    if (lane == 0) smem[wid] = sum_val;
    __syncthreads();

    float block_sum = (tid < num_warps) ? smem[lane] : 0.0f;
    if (wid == 0) {
        block_sum = warp_reduce_sum(block_sum);
        if (lane == 0) smem[0] = block_sum;
    }
    __syncthreads();
    float inv_sum = 1.0f / smem[0];

    // Step 3: 归一化写回（合并写 Global Memory）
    for (int col = tid; col < C; col += blockDim.x) {
        row_y[col] = __expf(row_x[col] - row_max) * inv_sum;
    }
}
```

**2. 访存与复杂度分析（以 C=4096, FP32 为例）：**
- **共享内存与同步成本**：每行 4096 个 FP32 恰好 16KB，可完全装入当前 Block 的 Shared Memory（甚至单线程 256 线程 × 16 寄存器缓存），将原本 3 趟全局内存读优化为 **1 趟读 + 1 趟写**，理论带宽利用率直接翻 2 倍；归约用 `smem[32]` 仅占 128B，极低同步开销。
- **时间/空间复杂度**：计算复杂度 $O(NC / P)$，单 Block 内部规约深度仅 $O(\log_2 \text{blockDim.x})$。

**加分项：**

- **Online Softmax 单趟归约**：将 `(m_a, d_a)` 与 `(m_b, d_b)` 合并为 `m = max(m_a, m_b), d = d_a * exp(m_a - m) + d_b * exp(m_b - m)`，只需 1 次 Warp+Block 归约即可同时算出 `row_max` 和 `row_sum`，将两次 `__syncthreads()` 减半，且在 `C` 超大放不下 Shared Memory 时也能少读 1 趟 HBM。
- **float4 向量化 + 快速指令**：`C=4096` 是 4 的整数倍，改用 `float4` 加载可将指令发射数减至 1/4；使用 `__expf()` 硬件 SFU 近似指令替代软件 `expf()`，在保持深度学习精度下显著降低计算延迟。

> **⚠️ 雷区：** 切忌在 `__shfl_down_sync` 中使用非活跃线程的未定义值参与规约（例如 `blockDim.x` 不是 32 的倍数或 Warp 0 读 `smem` 超出 `num_warps` 时未初始化为 `-FLT_MAX` / `0.0f`），这会引入隐藏的 NaN 或错误最大值；同时在 Step 2 复用 `smem` 前必须确保前一次 `__syncthreads()` 已完成，防止 WAR（写后读）数据竞争。

**常见追问**：当矩阵列数 C 极大（如词表维度 C=128256）导致单个 Block 无法把整行放进 Shared Memory 或寄存器时，该如何设计多 Block 协同或 Online Softmax 策略？

**核验资料**：[小红书面经原帖1](https://www.xiaohongshu.com/explore/6aec650d000000000f01e67f)

---

## 19. 请使用 PyTorch 实现带 KV Cache 的多头注意力模块 KVCacheAttention(d_model, num_heads)，用于高效自回归解码。要求：forward(x, cache=None) 接收形状为 (B, S_new, d_model) 的输入张量及可选前序缓存 (K, V)，返回 (输出, (K_all, V_all))；K/V 缓存布局固定为 (B, num_heads, S_total, head_dim) 并沿序列维 dim=2 拼接；缩放因子为 1 / sqrt(head_dim)，预填充（S_new > 1）时应用因果掩码，且增量解码结果须与完整前向传播数值一致？

> 原题 ID：`q6044`

**高频程度**：★★★

**考察点**：带 KV Cache 的 MHA（KVCacheAttention）精确接口契约、dim=2 缓存拼接、带 past_len 偏移的因果掩码及增量/全量数值一致性

**回答框架**：

1) 核心结论：严格对齐 (B, num_heads, S_total, head_dim) 布局，增量步只投影 S_new 个 token 并沿 dim=2 拼接 K/V；2) 数值一致性保证：关键在于 S_new > 1 时按 past_len 偏移构造上三角因果掩码且不重复缩放；3) 代码实现：完整 PyTorch 模块 + 一致性自检单测；4) 复杂度与工程演进。

**参考回答**：

**回答：**

`KVCacheAttention(d_model, num_heads)` 通过将历史 Token 的 Key 和 Value 按 `(B, num_heads, S_total, head_dim)` 缓存在内存中，使自回归 Decode 阶段每步仅需对新输入的 `S_new` 个 Token 做 Q/K/V 线性投影，再沿 `dim=2` 与历史缓存拼接。

为了保证增量解码与完整前向传播数值严格一致，核心要点在于：当 `S_new > 1`（Prefill 或多 Token 增量输入）时，必须根据历史长度 `S_past` 构造带偏移的因果掩码，确保新输入中第 `i` 个 Token 可见全部历史 Token 及前 `i` 个新 Token，而单步 Decode（`S_new == 1`）时无需因果掩码。

**详细展开：**

**1. PyTorch 完整实现与增量/全量一致性验证：**
```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class KVCacheAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)

    def forward(
        self,
        x: torch.Tensor,
        cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        B, S_new, D = x.shape
        # 投影并变形为 (B, num_heads, S_new, head_dim)
        q = self.q_proj(x).view(B, S_new, self.num_heads, self.head_dim).transpose(1, 2)
        k_new = self.k_proj(x).view(B, S_new, self.num_heads, self.head_dim).transpose(1, 2)
        v_new = self.v_proj(x).view(B, S_new, self.num_heads, self.head_dim).transpose(1, 2)

        # 沿序列维 dim=2 拼接前序 KV Cache
        if cache is not None:
            k_past, v_past = cache
            k_all = torch.cat([k_past, k_new], dim=2)
            v_all = torch.cat([v_past, v_new], dim=2)
        else:
            k_all, v_all = k_new, v_new

        S_total = k_all.size(2)
        S_past = S_total - S_new

        # 缩放点积注意力: (B, H, S_new, S_total)
        scores = torch.matmul(q, k_all.transpose(-2, -1)) * self.scale

        # 预填充或 Chunked Prefill (S_new > 1) 应用带偏移因果掩码
        if S_new > 1:
            # 新 token 的绝对位置 [S_past, ..., S_total - 1] 只能看到 <= 自身位置的 key
            q_idx = torch.arange(S_past, S_total, device=x.device).unsqueeze(1)
            k_idx = torch.arange(S_total, device=x.device).unsqueeze(0)
            causal_mask = k_idx > q_idx  # True 表示需要屏蔽的未来位置
            scores = scores.masked_fill(causal_mask, float("-inf"))

        attn = F.softmax(scores.float(), dim=-1).to(q.dtype)
        out = torch.matmul(attn, v_all)                           # (B, H, S_new, head_dim)
        out = out.transpose(1, 2).contiguous().view(B, S_new, D)  # (B, S_new, d_model)
        return self.o_proj(out), (k_all, v_all)

# 数值一致性验证：完整前向 vs Prefill + 逐步 Decode
@torch.no_grad()
def verify_consistency():
    attn = KVCacheAttention(64, 4).eval()
    x = torch.randn(2, 10, 64)
    full_out, _ = attn(x, cache=None)

    out_prefill, cache = attn(x[:, :6, :], cache=None)
    outs = [out_prefill]
    for t in range(6, 10):
        out_step, cache = attn(x[:, t:t+1, :], cache=cache)
        outs.append(out_step)
    inc_out = torch.cat(outs, dim=1)
    assert torch.allclose(full_out, inc_out, atol=1e-5)
```

**2. 复杂度分析：**
- 生成总长度为 $T$ 的序列时，无 Cache 方案总计算量 $O(T^3 d)$，开启 KV Cache 后降至 $O(T^2 d)$；单层单样本 KV Cache 显存占用为 $2 \times T \times d_{\text{model}} \times \text{sizeof}(\text{dtype})$。

**加分项：**

- **RoPE 位置编码与 KV Cache 的先后顺序**：在引入 RoPE 的现代 LLM 中，必须先对 `k_new` 施加对应绝对位置 `[S_past, S_total)` 的旋转编码，**再存入 KV Cache**；如果把未旋转的 K 存进缓存，每步 Decode 都要重算整条历史序列的旋转。
- **为什么增量与全量仍有 $10^{-6}$ 级微小误差？** 由于 GPU GEMM（cuBLAS）在不同 Batch/M 维度（`S_new=10` vs `S_new=1`）会分发不同的分块算法，浮点加法不满足严格结合律，因此在单元测试中应使用 `torch.allclose(..., atol=1e-5)` 而非 `torch.equal`。

> **⚠️ 雷区：** 切忌在 `S_new > 1` 且 `cache is not None`（如 Chunked Prefill 或投机解码验证）时直接用 `torch.triu(ones(S_new, S_total), diagonal=1)`，因为没有加上 `diagonal=S_past + 1` 的偏移会把合法的历史 Token 也错掩成 `-inf`，导致增量结果与全量前向不一致。

**常见追问**：在 FP16/BF16 推理中，KV Cache 往往成为显存容量的第一瓶颈，KV Cache INT8/FP8 量化（如 Per-Token 或 Per-Channel 量化）具体该如何设计反量化时机？

**核验资料**：[小红书面经原帖1](https://www.xiaohongshu.com/explore/6addd8e70000000024039f22)

---

## 20. 手撕代码：实现 MoE（混合专家）层的核心计算流程，包括 Router 路由打分、Top-K Expert 选择、各 Expert 前向计算与加权结果合并？

> 原题 ID：`q6045`

**高频程度**：★★★

**考察点**：稀疏 MoE 层的 Router 路由打分、Top-K 选择、归一化门控权重与按 Expert 分发聚合的工程实现及负载均衡

**回答框架**：

1) 核心结论：MoE 用轻量 Router 将每个 Token 动态路由到 Top-K 个 Expert 计算并加权求和，实现参数量与 FLOPs 解耦；2) 代码实现：给出高效按 Expert 索引分发（Index-Select / Scatter-Add）的 PyTorch 实现，避免全量 Expert 空算；3) 核心细节：Top-K 后 Softmax 归一化顺序与 Load Balancing Aux Loss；4) 工程加速：Grouped GEMM 与 EP 通信。

**参考回答**：

**回答：**

稀疏 MoE（Mixture of Experts）层由一个轻量线性 Router 和 $E$ 个独立 FFN Expert 组成：对每个 Token $x$，Router 输出 $E$ 维 logits 并选出得分最高的 Top-K 个 Expert（典型如 $E=8, K=2$ 或 DeepSeek-V3 的 $E=256, K=8$），仅将 Token 分发给被选中的 Expert 做前向计算，最后按归一化后的门控权重加权聚合输出。

其核心价值是在大幅扩充模型参数容量的同时，将单 Token 的激活计算量保持在 $K/E$ 的稀疏水平。

**详细展开：**

**1. PyTorch 手撕 MoE 层（按 Expert 稀疏分发 + 负载均衡辅助损失）：**
```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class ExpertFFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)))

class SparseMoELayer(nn.Module):
    def __init__(self, d_model: int, d_ff: int, num_experts: int, top_k: int = 2):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.router = nn.Linear(d_model, num_experts, bias=False)
        self.experts = nn.ModuleList([ExpertFFN(d_model, d_ff) for _ in range(num_experts)])

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, S, D = x.shape
        tokens = x.view(-1, D)                          # (T, D), T = B * S
        T = tokens.size(0)

        # 1) Router 路由打分与 Top-K 选择
        logits = self.router(tokens)                    # (T, E)
        probs = F.softmax(logits.float(), dim=-1)       # 用于辅助损失的全专家概率
        topk_vals, topk_idx = torch.topk(logits, self.top_k, dim=-1)  # (T, K)
        topk_weights = F.softmax(topk_vals.float(), dim=-1).to(x.dtype)  # 仅对 Top-K 重归一化

        # 2) 按 Expert 稀疏分发计算并加权写回（避免对未选中 Expert 空算）
        out = torch.zeros_like(tokens)
        for e_id, expert in enumerate(self.experts):
            # 找到所有路由到当前 expert 的 (token_idx, k_pos)
            tok_idx, k_pos = torch.where(topk_idx == e_id)
            if tok_idx.numel() == 0:
                continue
            expert_in = tokens[tok_idx]                                  # (N_e, D)
            expert_out = expert(expert_in) * topk_weights[tok_idx, k_pos].unsqueeze(-1)
            out.index_add_(0, tok_idx, expert_out)

        # 3) Switch Transformer 负载均衡辅助损失: E * sum(f_i * P_i)
        one_hot = F.one_hot(topk_idx, num_classes=self.num_experts).float().mean(dim=1)  # (T, E)
        f_i = one_hot.mean(dim=0)                       # 各专家实际分配比例
        p_i = probs.mean(dim=0)                         # 各专家平均路由概率
        aux_loss = self.num_experts * torch.sum(f_i * p_i)

        return out.view(B, S, D), aux_loss
```

**2. 关键设计与复杂度分析：**
- **复杂度**：总参数量 $O(E \cdot D \cdot d_{ff})$，但实际 FLOPs 仅为 $O(T \cdot K \cdot D \cdot d_{ff})$；相比朴素“所有 Token 过所有 Expert 再乘掩码”的 $O(E)$ 写法，稀疏分发真正节省了 $(E-K)/E$ 的算力。
- **路由塌缩（Routing Collapse）防控**：若无负载均衡约束，Router 易将所有 Token 集中到少数 1~2 个 Expert；通过 `aux_loss` 惩罚分配比例 $f_i$ 与平均概率 $P_i$ 的内积，迫使负载均匀。

**加分项：**

- **消除 Python `for` 循环的生产级优化（Token Permutation + Grouped GEMM）**：Python 循环逐个 Expert 启动小 Kernel 会导致严重 Launch 开销与低 SM 利用率；Megatron-Core / DeepSeek-V3 先用 `argsort` 对 Token 按 `expert_id` 连续重排（Permute），再调用单次 **Grouped GEMM** Kernel 一次性算完所有 Expert，最后 Unpermute 归位。
- **无辅助损失均衡（Aux-Loss-Free Balancing）**：DeepSeek-V3 在 Top-K 选择阶段给每个 Expert 加上动态偏置 `b_i`（过载则减、欠载则加），而实际加权仍用原始未加偏置的权重，彻底避免 `aux_loss` 干扰主语言模型损失的梯度。

> **⚠️ 雷区：** 面试手撕时最容易踩两个坑：一是用 `out[tok_idx] += expert_out` 替代 `out.index_add_(0, tok_idx, expert_out)`（当同一 Token 若存在重复索引或并发写时 `+=` 会丢更新，且 `index_add_` 语义更安全规范）；二是忘记对 `topk_weights` 重新归一化（尤其 Top-K 后若直接取全局 Softmax 权重而不归一化，会导致输出方差剧烈缩放）。

**常见追问**：在多机多卡 Expert Parallelism（EP）部署 MoE 时，All-to-All 通信为什么容易成为性能瓶颈，DeepSeek-V3 是如何通过 DualPipe 实现通信与计算重叠的？

**核验资料**：[小红书面经原帖1](https://www.xiaohongshu.com/explore/6ad99bac000000002c010b80)

---

## 21. 请手撕实现 RMSNorm（Root Mean Square Layer Normalization）算子？

> 原题 ID：`q6046`

**高频程度**：★★★

**考察点**：RMSNorm 去掉均值中心化与偏置项的数学简化原理、FP32 精度保护实现及相对 LayerNorm 的访存/计算加速优势

**回答框架**：

1) 核心结论：RMSNorm 仅按均方根（RMS）做尺度不变归一化并去掉均值中心化与 beta 偏置，精度与 LayerNorm 持平但减少一次全局均值归约；2) 数学公式：写出 RMS(x) 与输出公式；3) 代码实现：PyTorch 模块（FP32 计算 + rsqrt）；4) 工程对比：为何 Llama/Qwen/DeepSeek 全面转向 RMSNorm。

**参考回答**：

**回答：**

RMSNorm（Root Mean Square Layer Normalization）认为 LayerNorm 的核心收益来自**缩放不变性（Re-scaling Invariance）**而非平移不变性（Re-centering），因此彻底省去计算均值 $\mu$ 和减去均值的步骤，直接用特征维的均方根 $\text{RMS}(x) = \sqrt{\frac{1}{H} \sum_{i=1}^H x_i^2 + \epsilon}$ 归一化，并仅保留可学习的缩放参数 $\gamma$（无偏置 $\beta$）。

相比 LayerNorm，它在保持同等收敛精度的前提下将归约次数减半、减少一次 HBM 读取，在 CUDA/Triton 中可提速 15%~30%，成为 Llama、Qwen、DeepSeek 等主流大模型的标配。

**详细展开：**

**1. 核心公式与 PyTorch 手撕实现：**
$$y_i = \gamma_i \cdot \frac{x_i}{\sqrt{\frac{1}{H} \sum_{j=1}^H x_j^2 + \epsilon}}$$
```python
import torch
import torch.nn as nn

class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        # 可学习缩放权重初始化为全 1（无 bias 项）
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        # 混合精度下必须在 FP32 中求平方和，避免 FP16 平方上溢（>65504）或累加精度丢失
        x_fp32 = x.float()
        mean_sq = x_fp32.pow(2).mean(dim=-1, keepdim=True)
        # 使用 rsqrt 一步完成 1/sqrt，比 1 / torch.sqrt 更快且精度一致
        x_norm = x_fp32 * torch.rsqrt(mean_sq + self.eps)
        return x_norm.to(orig_dtype) * self.weight
```

**2. 复杂度与工程优势分析：**
- **复杂度**：时间复杂度 $O(N H)$，参数量仅 $H$（比 LayerNorm 少一半）。
- **底层访存优势**：LayerNorm 需先算均值 $\mu$ 再算方差 $\sigma^2$（或维护 Welford 三元组），而 RMSNorm 只需单次平方和归约，同步延迟与寄存器占用显著降低；在 CUDA Kernel 中极其容易与前序的 `Residual Add` 融合为 `FusedAddRMSNorm`，把两次 HBM 读写压缩为一次。

**加分项：**

- **Gemma 的 `1 + weight` 技巧**：Gemma 将权重初始化为全 0 并在前向中计算 `x_norm * (1.0 + self.weight)`，这样在 Weight Decay 施加到所有参数时，缩放系数会被拉向 `1.0` 而非 `0.0`，避免归一化输出被衰减归零。
- **FP32 乘权重还是转回原精度再乘权重？** Llama 官方实现是 `x_norm.to(orig_dtype) * self.weight`，而 HuggingFace T5/部分高精实现倾向 `(x_norm * self.weight.float()).to(orig_dtype)`，当 `weight` 本身保持 FP32 主权重时后者数值精度更稳，两者在推理对齐时需注意一致。

> **⚠️ 雷区：** 切忌在 FP16 下直接 `x.pow(2).mean(-1)`——当激活值中存在 Outlier（如 $|x| > 256$）时，FP16 平方瞬间超过 65504 变成 `inf`，直接引发全层 `NaN`；务必先 `x.float()` 计算归约再转回原 dtype。

**常见追问**：在 Pre-Norm Transformer 架构中，如何将上一层的 Residual Add 与下一层的 RMSNorm 融合为一个 FusedAddRMSNorm CUDA/Triton Kernel，它能节省多少 HBM 访存量？

**核验资料**：[小红书面经原帖1](https://www.xiaohongshu.com/explore/6ad6db5a000000002f03a30b)

---

## 22. 手撕编程题：给定一个 Warp 中 32 个线程对 CUDA Shared Memory 的访存地址（或访存方式），请编写代码统计本次访存产生的 Bank Conflict 次数的核心原理与实现要点是什么？

> 原题 ID：`q6047`

**高频程度**：★★★

**考察点**：CUDA Shared Memory 32-Bank 映射规则、Broadcast 广播豁免机制及 Warp 访存 Bank Conflict 精确统计实现

**回答框架**：

1) 核心结论：Shared Memory 划分为 32 个 4B 宽 Bank，Bank Conflict 仅发生在“同一 Warp 内多个线程访问同一 Bank 但不同 Word 地址”时，访问同一地址触发 Broadcast 不算冲突；2) 核心算法：按 bank_id = (addr / 4) % 32 分桶，统计每个 Bank 内不重复的 Word 地址数 unique_words，单次访存串行事务数 = max(unique_words)；3) 代码实现：完整 C++ 统计函数（兼容 4B/8B 模式）；4) 概念澄清：Conflict 次数 vs 串行事务数。

**参考回答**：

**回答：**

在现代 NVIDIA GPU（Volta/Ampere/Hopper）中，Shared Memory 被划分为 **32 个宽 4 字节（32-bit）的 Bank**，字节地址 `addr` 映射到 `word_id = addr / 4`、`bank_id = word_id % 32`。

当一个 Warp（32 线程）同时访问 Shared Memory 时，**广播豁免**规则生效：若多个线程访问同一 Bank 的**相同 4B Word 地址**，硬件直接广播，产生 **0 次冲突**；只有当多个线程访问同一 Bank 的**不同 Word 地址**时才会发生串行化（N-way Bank Conflict）。

统计冲突的核心就是按 `bank_id` 分组统计各 Bank 的**去重 Word 地址数**。

**详细展开：**

**1. C++ 手撕实现（统计 32 线程 Warp 的 Bank Conflict 次数与总串行事务数）：**
```cpp
#include <algorithm>
#include <cstdint>
#include <unordered_set>
#include <vector>

struct BankConflictStats {
    int max_way;           // 最大 N-way 冲突度（硬件需要串行执行的内存事务总次数）
    int extra_replays;     // 相比无冲突（1 次事务）多出来的重放/延迟周期数 = max_way - 1
    int total_conflicts;   // 所有 Bank 内部额外冲突对之和 sum(max(0, unique_words[b] - 1))
};

// addrs: 长度 <= 32，表示活跃线程访问的 Shared Memory 字节地址（假设 4B 对齐访问）
BankConflictStats count_bank_conflicts(const std::vector<uint64_t>& addrs,
                                       uint32_t bank_width_bytes = 4) {
    constexpr int NUM_BANKS = 32;
    std::vector<std::unordered_set<uint64_t>> bank_words(NUM_BANKS);

    for (uint64_t addr : addrs) {
        uint64_t word_id = addr / bank_width_bytes;      // 所属 4B Word 编号
        int bank_id = static_cast<int>(word_id % NUM_BANKS);
        bank_words[bank_id].insert(word_id);             // 相同 Word 自动去重（Broadcast 无冲突）
    }

    int max_way = 0;
    int total_conflicts = 0;
    for (int b = 0; b < NUM_BANKS; ++b) {
        int unique_cnt = static_cast<int>(bank_words[b].size());
        if (unique_cnt > max_way) {
            max_way = unique_cnt;
        }
        if (unique_cnt > 1) {
            total_conflicts += (unique_cnt - 1);
        }
    }
    int extra_replays = (max_way > 0) ? (max_way - 1) : 0;
    return {max_way, extra_replays, total_conflicts};
}
```

**2. 两种常见口径与复杂度分析：**
- **硬件延迟口径（`extra_replays = max_way - 1`）**：因为 32 个 Bank 并行服务，整个 Warp 访存指令的耗时取决于冲突最严重的那个 Bank（即 `max_way` 次事务，比理想 1 次事务多出 `max_way - 1` 次串行重放）。例如 Bank 0 有 4 个不同地址、Bank 1 有 2 个不同地址，硬件耗时为 4-way（重放 3 次）。
- **总冲突累加口径（`total_conflicts`）**：统计所有 Bank 超过 1 个不同地址的累加和，用于衡量冲突分布广度；面试中同时返回并解释两者最能体现功底。
- **复杂度分析**：时间复杂度 $O(W)$（$W=32$），空间复杂度 $O(W)$。

**加分项：**

- **64-bit / 128-bit 宽访存（`LDS.64` / `LDS.128`）的特殊规则**：当单线程读 `float2`（8B）或 `float4`（16B）时，硬件将 1 个 Warp 拆分为 2 个或 4 个 Phase（如 `LDS.128` 分 4 组，每组 8 线程，8 线程 × 4 Bank = 32 Bank），冲突检测是在**同一 Phase 内部**独立进行的，而非跨 32 线程！因此写 `float4` 访问 Shared Memory 时只需保证每 8 个连续线程覆盖 32 个不同 Bank 即可实现 0 冲突。

> **⚠️ 雷区：** 面试时最常犯的错误是直接统计 `bank_count[bank_id]++` 而**忘记按 `word_id` 去重**，把 32 个线程同时读 `smem[0]` 误判成 32-way Bank Conflict（实际上那是完美 Broadcast，0 冲突）；另外注意字节地址要除以 4 转成 word 索引后再模 32。

**常见追问**：在 Tensor Core 的 `ldmatrix` 指令中，为什么即使一个 Warp 的 32 线程访问同一矩阵 Tile，有时仍需要 XOR Swizzle 才能避免 Bank Conflict？

**核验资料**：[小红书面经原帖1](https://www.xiaohongshu.com/explore/6aa7c3b4000000002b026da4)

---

## 23. 手撕代码：请不调用 nn.Linear，使用 PyTorch 实现全连接线性层（SimpleLinear），包括权重初始化、偏置参数定义、梯度追踪设置及前向传播计算？

> 原题 ID：`q6048`

**高频程度**：★★★

**考察点**：不调用 nn.Linear 手撕全连接层的 nn.Parameter 注册、Kaiming Uniform 权重初始化、偏置范围推导与高维张量矩阵乘

**回答框架**：

1) 核心结论：自定义 SimpleLinear 继承 nn.Module，用 nn.Parameter 封装 weight(out, in) 与 bias(out) 自动纳入参数追踪与梯度图；2) 初始化原理：严格对齐 PyTorch nn.Linear 默认的 Kaiming Uniform 初始化与 bias 均匀分布边界 1/sqrt(fan_in)；3) 代码实现：完整 PyTorch 代码（支持任意前缀维度 (*, in_features)）；4) 复杂度与显存布局。

**参考回答**：

**回答：**

- 不调用 `nn.Linear` 手撕全连接层 `SimpleLinear` 的核心要点有四：（1）继承 `nn.Module` 并用 `nn.Parameter` 封装权重 `weight`（形状 `(out_features, in_features)`，与 PyTorch 官方保持一致）与可选偏置 `bias`（形状 `(out_features,)`），使其自动具备 `requires_grad=True` 并被 `model.parameters()` 和 `state_dict()` 追踪；
- （2）采用 **Kaiming Uniform** 初始化权重以维持方差稳定；
- （3）前向计算用 `x @ self.weight.t() + self.bias`，天然支持 2D、3D 乃至任意高维输入 `(*, in_features)`。

**详细展开：**

**1. PyTorch 完整手撕实现（对齐 `nn.Linear` 初始化与接口）：**
```python
import math
import torch
import torch.nn as nn

class SimpleLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True, device=None, dtype=None):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        factory_kwargs = {"device": device, "dtype": dtype}

        # 1) 使用 nn.Parameter 注册权重（默认 requires_grad=True），形状 (out, in)
        self.weight = nn.Parameter(torch.empty((out_features, in_features), **factory_kwargs))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features, **factory_kwargs))
        else:
            # 注册为 None 参数，保持 state_dict 与属性访问规范
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        # 对齐 PyTorch nn.Linear 默认初始化：Kaiming Uniform (a=sqrt(5)) 等价于 U(-1/sqrt(in), 1/sqrt(in))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1.0 / math.sqrt(fan_in) if fan_in > 0 else 0.0
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (*, in_features) -> out: (*, out_features)
        # torch.matmul / @ 自动支持任意批量前缀维度
        out = torch.matmul(x, self.weight.transpose(-1, -2))
        if self.bias is not None:
            out = out + self.bias  # 广播加到最后一维
        return out
```

**2. 核心机制与复杂度分析：**
- **为什么不能直接用 `torch.randn(..., requires_grad=True)` 赋值给 `self.weight`？** 普通 `Tensor` 不会被 `nn.Module` 注册到 `_parameters` 字典中，导致 `optimizer = Adam(model.parameters())` 根本拿不到该权重、`.to('cuda')` 也不会迁移它、`state_dict()` 也不会保存它；必须用 `nn.Parameter` 包装。
- **为什么权重存成 `(out_features, in_features)` 而不是 `(in_features, out_features)`？** 这样在计算 `X @ W^T` 时，`W` 的每一行对应一个输出神经元的全部输入权重，在内存中连续存放，调用底层 cuBLAS `gemm(TransB=T)` 时访存更规整，且兼容历史 Torch/Lua 生态。
- **复杂度分析**：设输入形状 `(N, D_in)`，前向 FLOPs 为 $2 N D_{\text{in}} D_{\text{out}}$，参数量 $D_{\text{in}} D_{\text{out}} + D_{\text{out}}$。

**加分项：**

- **手写反向传播（`autograd.Function`）要点**：若面试官进一步追问不靠 autograd 手写 backward，给定上游梯度 `grad_out`（形状 `(N, D_out)`）：`grad_x = grad_out @ weight`、`grad_w = grad_out.t() @ x`、`grad_b = grad_out.sum(dim=0)`，注意高维输入需先把前缀维展平为 2D 再做 `grad_w` 累加。
- **初始化方差控制**：若用 `torch.randn` 直接初始化（方差为 1），经矩阵乘后输出方差会放大为 `in_features` 倍，多层堆叠后前向激活和反向梯度迅速爆炸；按 `1 / sqrt(fan_in)` 缩放才能让每层输出方差保持在 $O(1)$。

> **⚠️ 雷区：** 切忌在 `reset_parameters` 中漏掉 `no_grad` 上下文而直接做原地算术修改（`nn.init.*` 内部已自带 `with torch.no_grad():`，但如果你手写 `self.weight.uniform_(...)` 却没包 `torch.no_grad()`，PyTorch 会直接报错 `a leaf Variable that requires grad is being used in an in-place operation`）；也不要用 `torch.mm` 替代 `torch.matmul`，因为 `torch.mm` 仅支持 2D 张量，遇到 Transformer 的 3D 输入 `(B, S, D)` 会直接报错。

**常见追问**：在 Transformer 中，很多 Linear 层（如 QKV、FFN）为什么习惯设置 bias=False，以及 `torch.addmm` 相比分开算 `matmul + bias` 在性能上有什么优势？

**核验资料**：[小红书面经原帖1](https://www.xiaohongshu.com/explore/6aa38afc000000000b0028ba)

---

## 24. 手撕 PyTorch：请实现 LayerNorm 算子（沿最后一维归一化，含可学习参数 gamma、beta 与数值稳定项 eps），并注意方差计算中 unbiased=False 的处理？

> 原题 ID：`q6049`

**高频程度**：★★★

**考察点**：PyTorch LayerNorm 沿最后一维归一化实现、有偏方差 unbiased=False 的统计定义及 FP32 精度保护

**回答框架**：

1) 核心结论：LayerNorm 对每个样本的最后一维独立求均值与有偏方差（除以 N），归一化后施加可学习仿射变换 gamma/beta；2) 关键细节：解释为何必须传 unbiased=False（对齐 nn.LayerNorm 总体方差定义并避免 H=1 除零）；3) 代码实现：完整 PyTorch 模块（FP32 归约 + rsqrt）；4) 复杂度与和 BatchNorm 的核心区别。

**参考回答**：

**回答：**

PyTorch 的 `LayerNorm` 对输入张量沿最后一维（特征维 `normalized_shape`）独立计算均值 $\mu$ 和**总体方差（有偏方差，即 `unbiased=False`，分母为 $H$）** $\sigma^2 = \frac{1}{H} \sum_{i=1}^H (x_i - \mu)^2$，再执行标准化与逐通道可学习仿射变换 $y = \gamma \cdot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta$。

手撕时必须显式传入 `unbiased=False`（PyTorch 中 `torch.var` 默认 `unbiased=True` 使用贝塞尔校正 $H-1$），否则不仅与 `nn.LayerNorm` 数值对不上，在 $H=1$ 时还会直接触发除零 `NaN`。

**详细展开：**

**1. PyTorch 手撕 LayerNorm 完整实现（对齐 `nn.LayerNorm` 数值）：**
```python
import torch
import torch.nn as nn

class CustomLayerNorm(nn.Module):
    def __init__(self, normalized_shape: int, eps: float = 1e-5):
        super().__init__()
        self.normalized_shape = normalized_shape
        self.eps = eps
        # 可学习仿射参数：gamma 初始化为 1，beta 初始化为 0
        self.gamma = nn.Parameter(torch.ones(normalized_shape))
        self.beta = nn.Parameter(torch.zeros(normalized_shape))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.shape[-1] == self.normalized_shape
        orig_dtype = x.dtype
        # 混合精度下在 FP32 中计算统计量，防止溢出与精度损失
        x_fp32 = x.float()

        mean = x_fp32.mean(dim=-1, keepdim=True)
        # 必须 unbiased=False（除以 H），与 nn.LayerNorm 严格一致
        var = x_fp32.var(dim=-1, unbiased=False, keepdim=True)
        x_norm = (x_fp32 - mean) * torch.rsqrt(var + self.eps)

        out = x_norm * self.gamma.float() + self.beta.float()
        return out.to(orig_dtype)
```

**2. 为什么必须使用 `unbiased=False`？**
- **数学语义**：LayerNorm 归一化的是单个样本自身的确定特征向量集合，并非从总体中抽样去估计未知总体方差，因此采用二阶中心矩（有偏方差 $1/H$）才是规范定义；此外官方 `F.layer_norm` 底层 CUDA Kernel（Welford / 两趟归约）全部按 $1/H$ 实现。
- **边界安全**：当特征维 $H$ 较小（例如调试时 $H=4$）时，$H/(H-1)$ 会引入高达 33% 的方差偏差；若 $H=1$，`unbiased=True` 直接除以 0 报 `NaN`。
- **复杂度分析**：时间复杂度 $O(N H)$，空间复杂度 $O(N H)$，参数量 $2H$；不依赖 Batch 大小，训练与推理行为完全一致。

**加分项：**

- **避免重复计算均值**：调用 `x.var(dim=-1, unbiased=False)` 内部会再算一遍均值，工程上更高效的写法是先算 `diff = x_fp32 - mean`，再用 `var = diff.pow(2).mean(dim=-1, keepdim=True)`，既省一次均值归约，又直接复用 `diff` 计算 `diff * torch.rsqrt(var + self.eps)`。
- **Pre-LN vs Post-LN 训练稳定性**：现代大模型（GPT/Llama）几乎全部采用 Pre-LN（LayerNorm 放在 Attention/FFN 之前），使残差主干保持恒等映射直通，大幅缓解深层梯度爆炸并摆脱对严苛 Learning Rate Warmup 的强依赖。

> **⚠️ 雷区：** 面试手撕时最常踩的坑就是直接写 `x.var(dim=-1, keepdim=True)` 而忘了加 `unbiased=False`（PyTorch 默认 `correction=1` 即 `unbiased=True`）；其次是把 `eps` 放在 `sqrt` 外面写成 `torch.sqrt(var) + self.eps`——虽然数值接近，但与 `nn.LayerNorm` 的 `sqrt(var + eps)` 在反向传播梯度（尤其 `var=0` 时）存在本质差异，放在根号外面会导致 `var=0` 处 `sqrt` 梯度无穷大产生 `NaN`！

**常见追问**：在 LayerNorm 中，为什么 `eps` 必须写在平方根内部 `sqrt(var + eps)` 而不是外部 `sqrt(var) + eps`，从反向传播求导的角度该如何证明？

**核验资料**：[小红书面经原帖1](https://www.xiaohongshu.com/explore/6aa38afc000000000b0028ba)

---

## 25. 请使用 PyTorch 手撕实现缩放点积注意力（Scaled Dot-Product Attention），处理输入张量 Q、K、V 的形状变换与缩放因子 sqrt(d_k)？

> 原题 ID：`q6050`

**高频程度**：★★★

**考察点**：缩放点积注意力（SDPA）的张量维度变换、1/sqrt(d_k) 方差稳定推导、Mask 掩码处理与 Softmax 数值稳定实现

**回答框架**：

1) 核心结论：SDPA 通过 QK^T / sqrt(d_k) 计算相似度，经 Mask 和 Softmax 归一化后对 V 加权求和；2) 数学推导：证明独立同分布 N(0,1) 下点积方差为 d_k，除以 sqrt(d_k) 拉回单位方差防 Softmax 饱和梯度消失；3) 代码实现：完整 PyTorch 实现（支持 3D/4D、Additive/Bool Mask、Dropout）；4) 复杂度与 FlashAttention 演进。

**参考回答**：

**回答：**

缩放点积注意力（Scaled Dot-Product Attention, SDPA）的计算公式为 $\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^\top}{\sqrt{d_k}} + M\right) V$。

引入缩放因子 $\frac{1}{\sqrt{d_k}}$ 的根本原因是：假设 $Q, K$ 各维独立同分布且均值为 0、方差为 1，则点积 $q \cdot k = \sum_{i=1}^{d_k} q_i k_i$ 的方差为 $d_k$；当 $d_k$ 较大（如 128）时，点积数值绝对值过大，会把 Softmax 推入极度饱和的 One-Hot 区域，导致反向传播梯度趋近于 0，除以 $\sqrt{d_k}$ 恰好将点积方差拉回 1。

**详细展开：**

**1. PyTorch 手撕 SDPA 完整实现（支持 3D `(B, S, d)` 与 4D `(B, H, S, d)` 及因果/自定义掩码）：**
```python
import math
import torch
import torch.nn.functional as F

def scaled_dot_product_attention(
    q: torch.Tensor,                        # (..., S_q, d_k)
    k: torch.Tensor,                        # (..., S_k, d_k)
    v: torch.Tensor,                        # (..., S_k, d_v)
    attn_mask: torch.Tensor | None = None,  # bool mask (True=保留) 或 float 加性掩码
    is_causal: bool = False,
    dropout_p: float = 0.0,
    training: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    d_k = q.size(-1)
    S_q, S_k = q.size(-2), k.size(-2)

    # 1) 缩放点积: (..., S_q, d_k) @ (..., d_k, S_k) -> (..., S_q, S_k)
    # 使用 transpose(-2, -1) 兼容任意前缀维（3D/4D/5D）
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)

    # 2) 应用因果掩码或自定义掩码
    if is_causal:
        causal_mask = torch.ones((S_q, S_k), dtype=torch.bool, device=q.device).tril()
        scores = scores.masked_fill(~causal_mask, float("-inf"))
    if attn_mask is not None:
        if attn_mask.dtype == torch.bool:
            scores = scores.masked_fill(~attn_mask, float("-inf"))
        else:
            scores = scores + attn_mask  # 加性掩码（如 ALiBi / 0 与 -inf）

    # 3) FP32 数值稳定 Softmax，并处理全 -inf 行防 NaN
    attn_weights = F.softmax(scores.float(), dim=-1).to(q.dtype)
    attn_weights = torch.nan_to_num(attn_weights, nan=0.0)
    if dropout_p > 0.0 and training:
        attn_weights = F.dropout(attn_weights, p=dropout_p, training=True)

    # 4) 加权聚合 V: (..., S_q, S_k) @ (..., S_k, d_v) -> (..., S_q, d_v)
    out = torch.matmul(attn_weights, v)
    return out, attn_weights
```

**2. 复杂度分析与显存瓶颈：**
- **时间复杂度**：$O(B H S_q S_k (d_k + d_v))$，当 $S_q = S_k = S$ 时为 $O(S^2 d)$。
- **空间复杂度**：标准实现需在 HBM 中显式物化 $S_q \times S_k$ 的 `scores` 和 `attn_weights` 矩阵，显存占用 $O(B H S^2)$，长序列下成为绝对瓶颈。

**加分项：**

- **从标准 SDPA 到 FlashAttention**：FlashAttention 通过对 Q/K/V 分块（Tiling）载入 SRAM，结合 Online Softmax 在片上直接完成 `QK^T -> Softmax -> PV` 融合，不将 $S \times S$ 矩阵写回 HBM，将显存复杂度从 $O(S^2)$ 降至 $O(S)$，且大幅减少 HBM 访存量。
- **先缩放 Q 还是先算点积再缩放？** `q = q * (1.0 / math.sqrt(d_k))` 再算 `q @ k.T` 可把缩放复杂度从 $O(S^2)$ 降到 $O(S d_k)$，且在 FP16 下能防止 `QK^T` 点积本身就提前溢出 `65504`。

> **⚠️ 雷区：** 面试手撕时容易用 `k.transpose(1, 2)` 硬编码维度，遇到 4D `(B, H, S, d)` 直接维度错乱，务必用 `k.transpose(-2, -1)`；另外 Mask 必须在 **Softmax 之前**填充 `-inf`（绝不是填充 `0`，因为 $e^0 = 1$ 会分走注意力权重），且 Dropout 必须加在 Softmax 之后的 `attn_weights` 上。

**常见追问**：在 FlashAttention 中，为什么不能直接对每个 K/V 分块独立做标准 Softmax 再拼接结果，Online Softmax 是如何修正历史分块输出的？

**核验资料**：[小红书面经原帖1](https://www.xiaohongshu.com/explore/6aa38afc000000000b0028ba)

---

## 26. 请使用 PyTorch 手撕实现 BatchNorm 算子，正确实现训练模式下的批统计量归一化与 running_mean/running_var 原地更新（detach 避免梯度追踪），以及推理模式下使用全局滑动统计量的逻辑，并解释为什么推理阶段不能使用当前小批次统计量？

> 原题 ID：`q6051`

**高频程度**：★★★

**考察点**：BatchNorm 训练/推理双模式实现、running_mean/running_var 滑动平均原地更新（no_grad/detach）及推理禁用当前批统计量的原因

**回答框架**：

1) 核心结论：BatchNorm 沿 Batch（及空间维）计算通道级均值方差，训练时用当前批统计量并滑动更新全局 running stats，推理时冻结使用全局统计量；2) 代码实现：完整 PyTorch BatchNorm1d/2d 通用模块（register_buffer + no_grad 原地更新 + 有偏/无偏区分）；3) 原理拆解：解释为何推理绝对不能用当前 Mini-batch 统计量（batch=1 崩溃、非确定性、分布泄露）；4) 工程细节：BN 折叠融合与 SyncBN。

**参考回答**：

**回答：**

BatchNorm 对每个特征通道 $C$ 沿 Batch（及 2D 特征图的 $H, W$）维度归一化。**训练模式**下使用当前 Mini-batch 的均值 $\mu_B$ 和有偏方差 $\sigma_B^2$ 做归一化，同时在 `torch.no_grad()` 下用指数移动平均（EMA）原地更新 `running_mean` 与 `running_var`（避免把历史计算图挂进当前步导致显存泄漏）；**推理模式**下则完全冻结并使用累积好的全局 `running_mean / running_var`。

推理绝不能用当前小批次统计量，因为线上推理常为 `batch_size=1`（方差为 0 直接失效）、且同一样本输出不应受同批其他无关样本影响（破坏确定性与独立性）。

**详细展开：**

**1. PyTorch 手撕 BatchNorm 完整实现（兼容 2D `(N, C)` 与 4D `(N, C, H, W)`）：**
```python
import torch
import torch.nn as nn

class CustomBatchNorm(nn.Module):
    def __init__(self, num_features: int, eps: float = 1e-5, momentum: float = 0.1):
        super().__init__()
        self.eps = eps
        self.momentum = momentum
        # 可学习仿射参数
        self.gamma = nn.Parameter(torch.ones(num_features))
        self.beta = nn.Parameter(torch.zeros(num_features))
        # 非可学习状态注册为 buffer：随 model.to(device) 迁移并写入 state_dict，但不参与梯度更新
        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_var", torch.ones(num_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 支持 (N, C) 和 (N, C, H, W)：归约除通道维 dim=1 外的所有维度
        assert x.dim() in (2, 4)
        reduce_dims = (0,) if x.dim() == 2 else (0, 2, 3)
        view_shape = (1, -1) if x.dim() == 2 else (1, -1, 1, 1)

        if self.training:
            mean = x.mean(dim=reduce_dims)
            # 归一化用有偏方差（除以 M），更新 running_var 用无偏方差（除以 M-1），对齐官方 nn.BatchNorm
            var_biased = x.var(dim=reduce_dims, unbiased=False)
            var_unbiased = x.var(dim=reduce_dims, unbiased=True)

            with torch.no_grad():
                # 原地更新（detach 避免梯度图追踪与历史计算图显存泄漏）
                self.running_mean.mul_(1.0 - self.momentum).add_(mean.detach(), alpha=self.momentum)
                self.running_var.mul_(1.0 - self.momentum).add_(var_unbiased.detach(), alpha=self.momentum)

            use_mean = mean.view(view_shape)
            use_var = var_biased.view(view_shape)
        else:
            use_mean = self.running_mean.view(view_shape)
            use_var = self.running_var.view(view_shape)

        x_norm = (x - use_mean) * torch.rsqrt(use_var + self.eps)
        return x_norm * self.gamma.view(view_shape) + self.beta.view(view_shape)
```

**2. 为什么推理阶段不能使用当前小批次统计量？**
- **单样本失效（Batch Size = 1）**：线上实时服务常逐条推理，`N=1` 时单样本均值等于自身、方差为 0，归一化输出恒为 `beta`，特征信息全部归零。
- **破坏预测确定性与独立性**：同一张图片与不同图片拼成 Batch 推理会得到不同结果，违反推理服务的幂等性，且存在跨用户数据泄露风险。
- **小 Batch 统计噪声**：推理时 Batch 通常较小或非 i.i.d.（如连续几帧相似视频），当前批统计量严重偏离训练集全局分布，导致精度暴跌。
- **复杂度分析**：时间复杂度 $O(N C H W)$，参数量 $2C$，缓冲区 $2C$。

**加分项：**

- **推理期 Conv + BN 算子折叠（Folding）**：由于推理时 `running_mean / running_var` 均为常量，BN 退化为纯线性仿射变换，部署编译器（TensorRT / ONNX Runtime）会将 BN 的缩放与偏置直接吸收到前一层卷积核 $W' = \frac{\gamma}{\sqrt{\sigma^2 + \epsilon}} W$ 与 $b' = \frac{\gamma (b - \mu)}{\sqrt{\sigma^2 + \epsilon}} + \beta$ 中，实现 **0 额外推理耗时**。
- **多卡小 Batch 下的 SyncBN**：当目标检测/分割单卡 Batch 仅 2~4 时，各卡独立统计方差噪声极大，需用 `SyncBatchNorm` 通过 `AllReduce` 同步全卡的 $\sum x$ 和 $\sum x^2$ 计算全局统计量。

> **⚠️ 雷区：** 面试手撕有三大高频丢分点：（1）未用 `self.register_buffer` 注册 `running_mean/running_var`，导致模型转到 GPU 时报设备不匹配错误；（2）更新 `running_mean` 时未用 `torch.no_grad()` 或 `.detach()`，导致多个 step 的计算图串联引发 OOM；（3）未区分训练归一化用 `unbiased=False`、更新 `running_var` 用 `unbiased=True`（贝塞尔校正）的官方细节。

**常见追问**：在部署推理优化中，请推导出将 Conv2d 和 BatchNorm2d 融合为单个等效 Conv2d 的新权重 W_fused 和新偏置 b_fused 的精确数学公式？

**核验资料**：[小红书面经原帖1](https://www.xiaohongshu.com/explore/6aa38afc000000000b0028ba)

---

## 27. 手撕 CUDA 编程：如何使用 CUDA 实现高效向量乘法（含向量化合并访存与点积归约优化）？

> 原题 ID：`q6052`

**高频程度**：★★★

**考察点**：CUDA 向量乘法（逐元素哈达玛积与内积点积）的 float4 向量化合并访存、Grid-Stride Loop 与 Warp Shuffle/Shared Memory 归约优化

**回答框架**：

1) 核心结论：CUDA 向量乘法分逐元素乘（Hadamard）和点积（Dot Product），均属极致 Memory-Bound 算子，核心优化是 float4 128-bit 合并访存 + Grid-Stride Loop +（点积时）两级层次归约与原子累加；2) 代码实现：同时给出 float4 向量化逐元素乘与高性能点积归约 CUDA Kernel；3) 性能分析：带宽利用率、指令发射数与边界尾数处理；4) 硬件级进阶优化。

**参考回答**：

**回答：**

CUDA 中的向量乘法常见两类：一是**逐元素向量乘** $c_i = a_i b_i$（Hadamard Product），二是**向量点积** $s = \sum_i a_i b_i$（Dot Product），两者算术强度均仅约 $0.125 \sim 0.25\text{ FLOP/B}$，属于极致 **Memory-Bound** 算子。

- 优化的核心在于打满 HBM 带宽并最小化指令与同步开销：（1）使用 **`float4`（128-bit）向量化读写**，将单线程访存宽度提高 4 倍、减少 75% 内存指令发射；
- （2）采用 **Grid-Stride Loop** 适配任意长度并处理非 4 倍数尾部；
- （3）点积归约采用 **线程局部累加 → Warp 内 `__shfl_down_sync` → Warp 间 Shared Memory → 单次 `atomicAdd`**，将全局原子竞争降到每 Block 仅 1 次。

**详细展开：**

**1. CUDA 实现一：float4 向量化逐元素向量乘（含尾部处理）：**
```cuda
#include <cuda_runtime.h>

__global__ void vec_mul_vec4(const float* __restrict__ a,
                             const float* __restrict__ b,
                             float* __restrict__ c, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    int n_vec = N / 4;

    const float4* a4 = reinterpret_cast<const float4*>(a);
    const float4* b4 = reinterpret_cast<const float4*>(b);
    float4* c4 = reinterpret_cast<float4*>(c);

    // 主循环：128-bit 合并读写，单条 LDG.E.128 / STG.E.128 吞吐 4 个 float
    for (int i = idx; i < n_vec; i += stride) {
        float4 va = a4[i];
        float4 vb = b4[i];
        c4[i] = make_float4(va.x * vb.x, va.y * vb.y, va.z * vb.z, va.w * vb.w);
    }
    // 尾部标量兜底（处理 N % 4 != 0 的最后 1~3 个元素）
    int tail_start = n_vec * 4;
    for (int i = tail_start + idx; i < N; i += stride) {
        c[i] = a[i] * b[i];
    }
}
```

**2. CUDA 实现二：float4 + Warp Shuffle + Shared Memory 高性能向量点积：**
```cuda
__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        v += __shfl_down_sync(0xffffffff, v, offset);
    return v;
}

__global__ void vec_dot_vec4(const float* __restrict__ a,
                             const float* __restrict__ b,
                             float* __restrict__ out, int N) {
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;
    int stride = gridDim.x * blockDim.x;
    int n_vec = N / 4;

    const float4* a4 = reinterpret_cast<const float4*>(a);
    const float4* b4 = reinterpret_cast<const float4*>(b);

    // 1) 线程私有寄存器累加（避免同步，最大化 ILP）
    float sum = 0.0f;
    for (int i = idx; i < n_vec; i += stride) {
        float4 va = a4[i];
        float4 vb = b4[i];
        sum += va.x * vb.x + va.y * vb.y + va.z * vb.z + va.w * vb.w;
    }
    int tail_start = n_vec * 4;
    for (int i = tail_start + idx; i < N; i += stride) {
        sum += a[i] * b[i];
    }

    // 2) Warp 内寄存器归约 -> Shared Memory -> Warp 0 汇总
    sum = warp_reduce_sum(sum);
    __shared__ float smem[32];
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) smem[wid] = sum;
    __syncthreads();

    int num_warps = (blockDim.x + 31) >> 5;
    sum = (tid < num_warps) ? smem[lane] : 0.0f;
    if (wid == 0) {
        sum = warp_reduce_sum(sum);
        // 3) 每个 Block 仅做 1 次全局 atomicAdd，几乎零竞争
        if (lane == 0) atomicAdd(out, sum);
    }
}
```

**3. 复杂度与访存分析：**
- 逐元素乘总访存 $12N$ 字节（2 读 1 写），点积总访存 $8N$ 字节（2 读），时间复杂度均为 $O(N / P)$；使用 `float4` 后在 A100/H100 上可轻松跑出 85%~92% 的 HBM 理论峰值带宽。

**加分项：**

- **避免 `atomicAdd` 跨 Block 不确定性**：若业务要求严格位一致（Deterministic），可用两阶段归约（Stage 1 每 Block 写入 `partial[blockIdx.x]`，Stage 2 用单 Block 归约 `partial`）或 `cooperative_groups::grid_group` 替代 `atomicAdd`。
- **地址 16B 对齐前提**：`cudaMalloc` 返回的指针天然保证 256B 对齐，但若传入切片偏移指针（如 `a + 1`），需先处理未对齐前缀再进入 `float4` 主循环。

> **⚠️ 雷区：** 面试写点积最忌讳每个线程直接 `atomicAdd(out, a[i] * b[i])`，数百万线程打在同一个地址上会让吞吐暴跌数百倍；另外调用 `vec_dot_vec4` 前必须确保 `out` 显存已 `cudaMemset` 清零。

**常见追问**：在点积归约中，如果把 `gridDim.x` 设为 SM 数量的 2~4 倍（配合 Grid-Stride Loop）相比直接按 `(N + blockDim - 1) / blockDim` 启动数万个 Block，在性能和调度开销上有什么区别？

**核验资料**：[小红书面经原帖1](https://www.xiaohongshu.com/explore/6a61dc310000000001002466)

---

## 28. 请使用 CUDA、Triton 或 TileLang 手写实现一个量化矩阵乘（Quantized GEMM）算子？

> 原题 ID：`q6053`

**高频程度**：★★★

**考察点**：量化矩阵乘（W4A16/W8A16 或 W8A8 Quantized GEMM）的 Triton 分块实现：块内反量化、Scale 广播、FP32 累加与 HBM 带宽压缩

**回答框架**：

1) 核心结论：大模型 Decode 阶段 GEMM 严重 Memory-Bound，Weight-Only 量化（如 W8A16/W4A16）将权重以 INT8/INT4 存 HBM 并在片上寄存器/SRAM 反量化为 FP16 后送入 Tensor Core，直接把权重读取带宽压降 2~4 倍；2) 核心机制：Tile 级加载 INT8 权重 + Per-Channel/Per-Group Scale 反量化 + tl.dot FP32 累加；3) 代码实现：完整可运行 Triton W8A16 Quantized GEMM；4) 对比扩展：W8A16 vs W8A8（INT8 Tensor Core）。

**参考回答**：

**回答：**

量化矩阵乘（Quantized GEMM）按量化对象分为两类：

- 一是 **Weight-Only 量化（W8A16 / W4A16）**，权重以 INT8/INT4 存储于 HBM，在 Kernel 分块加载到片上 SRAM/寄存器后**在线反量化（Dequantize）为 FP16/BF16** 再调用 FP16 Tensor Core 计算，核心收益是将 Memory-Bound 场景（如 LLM Decode）的权重访存量降低 2~4 倍；
- 二是 **W8A8（INT8/FP8）**，激活与权重均量化并直接调用低精度 Tensor Core（如 `mma.sync.m16n8k32.s8`）实现翻倍算力，仅在输出 Epilogue 阶段乘回 `scale_a * scale_b`。

**详细展开：**

**1. Triton 手撕 Per-Group W8A16 Quantized GEMM（支持任意 M, N, K 与 Group Size）：**
```python
import torch
import triton
import triton.language as tl

@triton.jit
def w8a16_gemm_kernel(
    a_ptr, b_q_ptr, b_scale_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_sk, stride_sn,
    stride_cm, stride_cn,
    GROUP_SIZE_K: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    # 2D Grid 映射输出矩阵 C 的 (BLOCK_M, BLOCK_N) 子块
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_q_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    # 累加器必须使用 FP32 防止 FP16 累加下溢/饱和
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k in range(0, K, BLOCK_K):
        k_mask = (k + offs_k) < K
        # 1) 加载 FP16 激活 A_tile 与 INT8 权重 B_q_tile
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & k_mask[None, :], other=0.0)
        b_q = tl.load(b_ptrs, mask=k_mask[:, None] & (offs_n[None, :] < N), other=0)

        # 2) 按当前 K 所在的 Group 加载量化缩放因子并在线反量化到 FP16
        group_id = k // GROUP_SIZE_K
        s_ptrs = b_scale_ptr + group_id * stride_sk + offs_n[None, :] * stride_sn
        b_scale = tl.load(s_ptrs, mask=offs_n[None, :] < N, other=1.0)
        b_fp16 = b_q.to(tl.float16) * b_scale.to(tl.float16)

        # 3) Tensor Core 矩阵乘加（FP16 输入 -> FP32 累加）
        acc = tl.dot(a, b_fp16, acc)

        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, acc.to(tl.float16), mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))
```

**2. 复杂度与访存收益分析：**
- 设 Decode 阶段 $M=16, N=4096, K=4096$：FP16 权重占 32MB，W8A16 仅读 16MB（W4A16 仅读 8MB），总 FLOPs 相同为 $2MNK$，但权重 HBM 搬运量直降 2×~4×，算术强度翻倍。
- **核心约束**：为保证一个 `BLOCK_K` 内共用同一个 `group_id` 的 Scale，通常令 `GROUP_SIZE_K`（如 128）为 `BLOCK_K`（如 32/64）的整数倍。

**加分项：**

- **INT4 位解包与快速反量化（Marlin / FasterTransformer 技巧）**：W4A16 把 8 个 INT4 打包进 1 个 `int32`；在 CUDA 生产 Kernel 中不用逐元素除法/强转，而是通过 **LOP3 逻辑指令 + FP16 魔法数指数位拼接（Magic Bias Subtraction）** 直接用几条位运算把 INT4 批量转成 FP16，消除反量化 ALU 瓶颈，避免 Tensor Core 饥饿。
- **L2 Cache Swizzling（Group-M 调度）**：在大 $M, N$ 时对 `pid_m, pid_n` 做分组重排（如 `GROUP_M = 8`），提升相邻 CTA 对同一权重 Tile 的 L2 命中率。

> **⚠️ 雷区：** 面试写 Quantized GEMM 时两大常见错误：一是把反量化后的权重先写回 HBM 再调 `cuBLAS`（这叫假量化融合，HBM 带宽不仅没省反而多写一趟）；二是 W8A8 场景下在 K 维循环内每步都乘 `scale_a * scale_b`——若是 Per-Tensor/Per-Channel 静态量化，应全程在 INT32 Tensor Core 累加完再在 Epilogue 统一乘一次 Scale，若按 Group 量化才需要在组边界做一次 FP32 缩放累加。

**常见追问**：在 W4A16（如 AWQ / GPTQ）的高性能 CUDA 实现（如 Marlin Kernel）中，为什么要对权重做离线布局重排（Weight Repacking / Interleaving），不重排会产生什么指令瓶颈？

**核验资料**：[小红书面经原帖1](https://www.xiaohongshu.com/explore/6a50bae7000000000803e7a3)

---
