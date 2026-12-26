# AI Infra 手撕与编程

> 题目数量：**31** ｜ 渲染时间：自动 ｜ 源：authored/ai-coding.jsonl

---

## 1. 手撕代码：使用 PyTorch 实现多头注意力机制（Multi-Head Attention, MHA）前向计算，完成 Q/K/V 线性投影、多头切分与转置、缩放点积注意力计算、多头拼接（contiguous().view）及输出投影？

> 原题 ID：`q6026`

**高频程度**：★★★★★

**考察点**：PyTorch 手撕多头注意力机制（MHA）前向计算，重点考察 Q/K/V 线性投影、维度切分与转置（B, H, L, D_k）、缩放点积注意力、Mask 处理、contiguous().view 拼接及时间/空间复杂度分析。

**回答框架**：

1) 核心结论：先概括 MHA 的四步数据流与张量形状演变 `(B, L, D) -> (B, H, L, D_k) -> Attention -> (B, L, D)`；2) 完整代码实现：写出边界完整、支持 Padding/Causal Mask 与 Dropout 的标准 PyTorch `nn.Module`；3) 关键细节拆解：解释为何除以 $\sqrt{d_k}$、为何拼接前通常调用 `contiguous()`；4) 时间/空间/访存复杂度分析与工程优化（QKV 融合与 SDPA）。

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
        # 假定同设备、同精度且与投影层匹配，B、L_q、L_k 均为正。
        # query: (B, L_q, D)，key/value: (B, L_k, D)，D = d_model。
        B, L_q, _ = query.shape
        L_k = key.shape[1]

        # 1. 线性投影 + 多头切分与转置: (B, L, D) -> (B, L, H, d_k) -> (B, H, L, d_k)
        q = self.w_q(query).view(B, L_q, self.num_heads, self.d_k).transpose(1, 2)
        k = self.w_k(key).view(B, L_k, self.num_heads, self.d_k).transpose(1, 2)
        v = self.w_v(value).view(B, L_k, self.num_heads, self.d_k).transpose(1, 2)

        # 2. 缩放点积注意力: (B, H, L_q, d_k) @ (B, H, d_k, L_k) -> (B, H, L_q, L_k)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)

        if attn_mask is not None:
            # 批量有效键 (B, L_k) 要先扩成 (B, 1, 1, L_k) 再传入。
            # 自注意力的因果保留区可传 (L, L) 的下三角布尔矩阵。
            scores = scores.masked_fill(attn_mask == 0, float("-inf"))

        # FP16/BF16 下建议在 FP32 做 softmax 提升数值稳定性，再转回原精度
        # 全遮蔽行没有概率分布。约定权重为零，并在 softmax 前消除未定义的梯度。
        empty = torch.isneginf(scores).all(dim=-1, keepdim=True)
        work = scores.float() if scores.dtype in (torch.float16, torch.bfloat16) else scores
        safe = work.masked_fill(empty, 0.0)
        attn_weights = F.softmax(safe, dim=-1).masked_fill(empty, 0.0).to(q.dtype)
        attn_weights = self.attn_dropout(attn_weights)

        # 3. 加权求和: (B, H, L_q, L_k) @ (B, H, L_k, d_k) -> (B, H, L_q, d_k)
        context = torch.matmul(attn_weights, v)

        # 4. 多头拼接 + 输出投影: (B, H, L_q, d_k) -> (B, L_q, H, d_k) -> (B, L_q, D)
        # 转置后 H 和 d_k 的步幅通常不允许直接合并，先连续化再 view。
        context = context.transpose(1, 2).contiguous().view(B, L_q, self.d_model)
        out = self.w_o(context)
        return out, attn_weights
```

**2. 关键实现细节**
- **为何除以 $\sqrt{d_k}$**：假设 $q, k$ 各分量独立且均值 0、方差 1，则点积 $q \cdot k$ 的方差为 $d_k$；当 $d_k$ 较大时，点积绝对值过大把 Softmax 推入梯度趋近于 0 的饱和区，除以 $\sqrt{d_k}$ 可将方差拉回 1。
- **为何使用 `contiguous().view(...)`**：转置只交换维度和步幅，`view` 合并相邻维要求步幅兼容。这里 H 与头内特征通常不再相邻，`contiguous()` 必要时重排数据，亦可改用 `reshape` 让框架决定是否复制。全遮蔽行的 context 为零，若输出投影有偏置，该行最终输出仍含偏置。

**3. 时间、空间与访存复杂度分析（设 $L_q = L_k = L, D = H \cdot d_k$）**
- **计算复杂度（FLOPs）**：Q/K/V/O 四个投影总计 $4 \times 2 B L D^2 = 8 B L D^2$；注意力矩阵乘 $QK^T$ 与 $PV$ 总计 $4 B L^2 D$。总时间复杂度 $O(B L D^2 + B L^2 D)$。
- **空间与 HBM 访存复杂度**：标准朴素实现需显式物化 $(B, H, L, L)$ 的 `scores` 和 `attn_weights` 矩阵，仅这些中间量就占 $O(BHL^2)$ 空间，另有 $O(BLD)$ 的投影激活。显式写回和重读分数、概率会带来二次增长的流量，实际 HBM 读写还取决于缓存与矩阵乘法分块。逐元素操作常受带宽限制，整个算子的瓶颈需实测。

**加分项：**

生产环境中，自注意力会将 `w_q/w_k/w_v` 合并为**单次大 GEMM `nn.Linear(D, 3 * D)`** 以减少 Kernel Launch 开销并提升 Tensor Core 利用率；同时用 `F.scaled_dot_product_attention` 替代手写 Softmax，由框架按设备、形状、数据类型与掩码选择可用后端。FlashAttention 通过分块和在线归一化避免把完整注意力矩阵写回 HBM，额外显存可随序列长度线性增长。HBM 累计读写量还取决于片上容量和分块，不能据此写成线性。需要返回全部注意力权重时仍需二次空间。

> **⚠️ 雷区：** 常见手写错误包括：直接把 `(B, L, D)` `view` 成 `(B, H, L, d_k)` 而漏掉先拆成 `(B, L, H, d_k)` 再 `transpose(1, 2)`（这会把不同 Token 的特征彻底打乱！）；以及在全行被 Mask 的极端情况下 `softmax(-inf)` 产生 `NaN`（只填相同的有限负数会产生均匀分布，示例明确将该行权重置零）。

**常见追问**：在自回归推理（Decode 阶段）中，如果要为这段 MHA 代码加上 KV Cache 并改造成 GQA（Grouped-Query Attention），张量形状和显存访问模式会发生哪些核心变化？

**核验资料**：[小红书面经原帖1](https://www.xiaohongshu.com/explore/6a73f6e400000000050314e6)；[小红书面经原帖2](https://www.xiaohongshu.com/explore/6a40e01700000000080316f6)；[小红书面经原帖3](https://www.xiaohongshu.com/explore/6aa38afc000000000b0028ba)；[小红书面经原帖4](https://www.xiaohongshu.com/explore/6a698e85000000001002a1db)

---

## 2. 手撕 CUDA：请实现高性能 GPU 并行求和归约（Parallel Sum Reduction）算子，阐述从线程内、Warp Shuffle 到 Block 的多级归约优化，减少同步、全局访存与原子争用并避免 Bank Conflict、兼顾尾部边界与浮点精度？

> 原题 ID：`q6027`

**高频程度**：★★★★

**考察点**：CUDA 高性能并行求和归约（Parallel Sum Reduction）的多级架构设计：Grid-Stride 向量化访存、Warp Shuffle（__shfl_down_sync）、无 Bank Conflict 的 Shared Memory Block 归约、尾部边界处理与 FP32 累加精度。

**回答框架**：

1) 估算 FP32 求和的算术强度。2) 按地址对齐分派向量或标量加载，处理尾部和空输入。3) 用完整 Warp 洗牌、块内共享内存、块间原子加完成归约。4) 对比不同精度及两阶段归约的误差、确定性与带宽。

**参考回答**：

**回答：**

FP32 向量求和每读 4 B 约做一次有效加法，大数组常受显存带宽限制。先在线程内累加，再做 Warp 归约、块内归约，最后每块只向输出提交一次原子加。线程数、FP64 吞吐和原子争用也会影响耗时。

**详细展开：**

**1. CUDA 示例**

输入为连续 FP32 数组，输出指向不与输入重叠的一个可写设备 float。使用 32 线程的 Warp 和一维网格，一维线程块大小须为 32 的正整数倍且不超过设备与内核上限（最多 1024）。下方固定为 256。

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

// 整个线程块均参与，最终只有线程 0 的返回值是块总和。
__device__ __forceinline__ float block_reduce_sum(float val) {
    __shared__ float warp_sums[32];  // 仅 128 Bytes，每个 Warp 的 lane 0 写各自槽位，零 Bank Conflict
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;

    val = warp_reduce_sum(val);
    if (lane == 0) warp_sums[wid] = val;
    __syncthreads();

    // 首个完整 Warp 读取已写入的槽位，剩余 lane 用零填充。
    int num_warps = blockDim.x / 32;
    val = (threadIdx.x < num_warps) ? warp_sums[lane] : 0.0f;
    if (wid == 0) val = warp_reduce_sum(val);
    return val;
}

// 高性能 Grid-Stride + float4 向量化求和 Kernel
__global__ void sum_reduce_kernel(const float* __restrict__ in, float* __restrict__ out, size_t N) {
    // 线程内使用 FP64，交给块归约前才转为 FP32。
    double local_sum = 0.0;
    size_t tid = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;

    size_t start = 0;
    if (reinterpret_cast<std::uintptr_t>(in) % 16 == 0) {
        const float4* vec = reinterpret_cast<const float4*>(in);
        for (size_t i = tid; i < N / 4; i += stride) {
            float4 v = vec[i];
            local_sum += double(v.x) + double(v.y) + double(v.z) + double(v.w);
        }
        start = (N / 4) * 4;
    }
    // 对齐时处理最后 0~3 个元素，否则整段标量读取。
    for (size_t i = start + tid; i < N; i += stride)
        local_sum += double(in[i]);

    // 2. Warp + Block 多级归约
    float block_sum = block_reduce_sum(static_cast<float>(local_sum));

    // 每个块只执行一次全局原子加。
    if (threadIdx.x == 0) {
        atomicAdd(out, block_sum);
    }
}
cudaError_t sum_reduce(const float* in, float* out, size_t n, cudaStream_t stream) {
    if (!out || (n && !in)) return cudaErrorInvalidValue;
    cudaError_t err = cudaMemsetAsync(out, 0, sizeof(float), stream);
    if (err != cudaSuccess || n == 0) return err;
    constexpr int threads = 256;
    size_t needed = 1 + (n - 1) / threads;
    int blocks = int(needed < 512 ? needed : 512);
    sum_reduce_kernel<<<blocks, threads, 0, stream>>>(in, out, n);
    return cudaGetLastError();
}
```

**2. 正确性与精度**

- `warp_reduce_sum` 用满掩码，每个 Warp 的 32 个线程都执行 Shuffle，即使没有输入也以零参与。若块大小不是 32 的倍数，最后一个 Warp 可能读取未参与的源 lane，仅把 Warp 数向上取整无法修复。`block_reduce_sum` 中各 Warp 的 lane 0 写独立槽位，块同步后首个 Warp 连续读取有效槽位。
- 在没有溢出等异常且舍入误差足够小时，串行求和的一阶绝对误差界为 $O(Nu)\sum_i|x_i|$，平衡二叉树可降至 $O(u\log N)\sum_i|x_i|$，其中 $u$ 为单位舍入误差。这里线程内有串行 FP64 累加，之后转为 FP32 做树形归约和顺序不定的原子加，不能套用全程平衡树的界。要求可重复时可将块结果写到固定位置，再用固定顺序二次归约。
- A100、H100 的常规 FP64 峰值约为 FP32 的一半，RTX 4090、L40S 一类 Ada GPU 的 FP64 吞吐相对 FP32 低得多。可按精度需求比较 FP32、补偿求和与 FP64 累加，计入指令和寄存器代价。

**3. 复杂度与测量**

总工作量 $O(N)$，没有额外全局临时数组。以 $4N/t$ 报告输入有效带宽，实际总线还涉及缓存、事务粒度、清零和原子写回。示例的 512 块上限用于控制争用，需按输入规模和设备调优。`cudaGetLastError` 仅检查启动等即时错误，读取结果前需等待流完成并检查异步错误。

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

**因果遮罩必须加在 Softmax 之前，绝对不能放在 Softmax 之后直接乘 0**：因为 Softmax 的分母包含所有位置的指数和 $\sum_{k=1}^L e^{s_{i,k}}$，若在 Softmax 之后乘 0，一方面未来位置的分数 $s_{i,j} (j>i)$ 已经参与了分母计算，导致**未来信息通过归一化常数泄漏**且反向传播时可能向未来 $K_j$ 传递非零梯度；另一方面，把部分概率直接清零会导致当前行权重之和 $\sum_{j \le i} p_{i,j} < 1$，彻底破坏注意力加权平均的尺度稳定性。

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

    def forward(self, x: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
        B, L, D = x.shape
        assert 0 < L <= self.causal_mask.size(-1)

        # 1. QKV 投影、切分与转置: (B, L, 3D) -> 3 * (B, H, L, d_k)
        qkv = self.qkv_proj(x).view(B, L, 3, self.num_heads, self.d_k)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

        # 2. 缩放点积分数: (B, H, L, L)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)

        # 3. Softmax 前施加因果掩码：将 j > i 的未来位置置为 -inf
        mask = self.causal_mask[:, :, :L, :L]
        if valid is not None:  # 同设备布尔张量 (B, L)，True 表示真实 token
            mask = mask | ~valid[:, None, None, :] | ~valid[:, None, :, None]
        scores = scores.masked_fill(mask, float("-inf"))

        # 4. 全遮蔽行先替换为有限值，再将概率清零。
        empty = mask.all(dim=-1, keepdim=True)
        work = scores.float() if scores.dtype in (torch.float16, torch.bfloat16) else scores
        safe = work.masked_fill(empty, 0.0)
        attn_weights = F.softmax(safe, dim=-1).masked_fill(empty, 0.0).to(v.dtype)
        attn_weights = self.attn_dropout(attn_weights)

        # 5. 加权聚合 + 多头拼接 + 输出投影: (B, H, L, d_k) -> (B, L, D)
        out = torch.matmul(attn_weights, v).transpose(1, 2).contiguous().view(B, L, D)
        return self.o_proj(out)
```

**2. 数学证明：为何不能在 Softmax 之后乘零？**
只考虑纯因果约束、有限打分与 Dropout 前的概率。设第 $i$ 行打分为 $s_{i,1}, \dots, s_{i,L}$。
- **正确做法（Softmax 前置 `-inf`）**：
  $$p_{i,j} = \frac{e^{s_{i,j}}}{\sum_{k=1}^{i} e^{s_{i,k}}} \quad (j \le i), \qquad p_{i,j} = 0 \quad (j > i)$$
合法历史权重严格满足 $\sum_{j=1}^i p_{i,j} = 1$，且 $\frac{\partial p_{i,m}}{\partial s_{i,j}} = 0\ (\forall m \le i, j > i)$，前向与反向都彻底切断未来信息。
- **错误做法（Softmax 后乘 0）**：
  $$\tilde{p}_{i,j} = \frac{e^{s_{i,j}}}{\sum_{k=1}^{i} e^{s_{i,k}} + \underbrace{\sum_{k=i+1}^{L} e^{s_{i,k}}}_{Z_{\text{future}}}} \quad (j \le i)$$
  1. **信息泄漏**：合法位置的权重 $\tilde{p}_{i,j}$ 显式依赖未来项 $Z_{\text{future}}$，训练时模型可通过分母大小“偷看”未来 Token 特征，造成严重的训练-推理不一致（Train-Inference Mismatch）。
  2. **反向传播**：记未遮蔽的整行 Softmax 为 $p$，对 $m\le i<j$ 有 $\partial\tilde p_{i,m}/\partial s_{i,j}=-p_{i,m}p_{i,j}$。未来打分仍影响保留权重；传到未来键的总梯度还取决于上游梯度及各项是否抵消。
  3. **权重和变小**：例如一行分数相同时，第一行仅保留 $1/L$ 的权重。事后再归一化在精确算术且保留项的概率和非零时可恢复分布，但在有限精度下保留项可能已全部下溢。

**3. 复杂度分析**
- 手写实现耗时 $O(BLD^2+BL^2D)$，显式分数矩阵占 $O(BHL^2)$ 空间，缓存的布尔因果掩码另占 $O(L_{\max}^2)$。掩码不会减少上述稠密矩阵乘法的运算量。

**加分项：**

纯因果掩码保留对角线。叠加 Padding 后，整行 `-inf` 会使普通 Softmax 产生 NaN，整行 `torch.finfo(dtype).min` 则产生均匀分布。有限负数仅适合至少有一个有效位置且遮蔽项可忽略的场景。示例明确把全遮蔽行的权重置零。仅需因果约束时可用 `F.scaled_dot_product_attention(..., is_causal=True)`，适配的内核可跳过完全位于未来的块。若传入组合布尔掩码，应按 SDPA 的 True 表示保留的约定取反，关闭 `is_causal`，并核对后端的空行语义和推理时的 `dropout_p=0.0`。

> **⚠️ 雷区：** `triu(diagonal=0)` 会一并遮住对角线，导致第一行没有合法位置。`tril` 构造的是保留区域，用于 `masked_fill` 前应取反。

**常见追问**：在自回归推理的 Decode 阶段（输入 `query` 长度为 1，而 `KV Cache` 长度为 `L_past + 1`），这段 Causal Mask 逻辑还能直接切片 `[:, :, :L, :L]` 吗？应该如何修正？

**核验资料**：[小红书面经原帖1](https://www.xiaohongshu.com/explore/6b10f102000000000b03a07f)；[小红书面经原帖2](https://www.xiaohongshu.com/explore/6b016c1a000000002c00c323)；[小红书面经原帖3](https://www.xiaohongshu.com/explore/6aa38afc000000000b0028ba)

---

## 4. 手撕 CUDA：请实现通用矩阵乘法（GEMM，C = AB）算子（无需 Tensor Core），并说明基础实现思路、Shared Memory 分块（Tiling）等优化方法与性能评估指标？

> 原题 ID：`q6029`

**高频程度**：★★★★

**考察点**：CUDA 手撕通用矩阵乘法（GEMM，C = AB）的朴素版与 Shared Memory 分块（Tiling）实现，以及面向 Roofline 模型的访存合并、寄存器分块、双缓冲优化路径与 TFLOPS/算术强度评估指标。

**回答框架**：

1) 核心结论：点明朴素 GEMM 算术强度极低（按输入加载请求量估算），通过 Shared Memory Tiling 将数据复用倍数提升 $T$ 倍（AI 从 0.25 提升到 $T/4$）；2) 完整 CUDA 实现：给出边界完整的 Shared Memory Tiling GEMM 代码；3) 高阶优化路径：线程粗化（Register Tiling 2D）、向量化 `float4`、Shared Memory 消 Bank Conflict 与异步双缓冲；4) 性能评估指标：TFLOPS、算术强度与 Roofline 利用率。

**参考回答**：

**回答：**

通用矩阵乘法 $C_{M \times N} = A_{M \times K} \times B_{K \times N}$ 的总浮点计算量为 $2MNK$ FLOPs。朴素 CUDA GEMM 让每个线程直接从 Global Memory 读整行 $A$ 和整列 $B$，每算 1 次 FMA（2 FLOPs）就要读 8 Bytes（2 个 FP32），算术强度（AI）仅 **0.25 FLOP/B**，此处按加载请求量估算，忽略缓存和输出写回。

核心优化思路是 **Shared Memory 分块（Tiling）**：将 $C$ 划分为 $T \times T$ 子块，每个 Thread Block 沿着 $K$ 维每次协同加载 $A, B$ 的 $T \times T$ 切片到高速 Shared Memory 中复用 $T$ 次，完整分块的输入加载请求量降至朴素实现的 $1/T$。实际显存流量还取决于缓存命中和边缘块比例。

**详细展开：**

**1. 完整可运行 CUDA Shared Memory Tiling GEMM 实现**

```cuda
#include <cuda_runtime.h>

#define TILE 32  // 32x32=1024 线程/Block，兼顾合并访存与高复用

__global__ void sgemm_tiled_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    size_t M, size_t N, size_t K
) {
    // Shared Memory 分块缓存（+1 padding 可在需要转置访存时消除 32-way Bank Conflict）
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    size_t row = size_t(blockIdx.y) * TILE + ty;
    size_t col = size_t(blockIdx.x) * TILE + tx;

    float acc = 0.0f;
    size_t num_tiles = K / TILE + (K % TILE != 0);

    // 沿 K 维滑动窗口分块累加
    for (size_t t = 0; t < num_tiles; ++t) {
        size_t a_col = t * TILE + tx;
        size_t b_row = t * TILE + ty;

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

// M 或 N 为 0 时跳过启动。确保分配大小可表示，网格与块尺寸满足设备限制。
// dim3 block(TILE, TILE);
// dim3 grid(1 + (N - 1) / TILE, 1 + (M - 1) / TILE);
// sgemm_tiled_kernel<<<grid, block>>>(A, B, C, M, N, K);
```

**2. 进阶优化**

示例每块 1024 个线程，若每块最多使用 65536 个 32 位寄存器，平均每线程上限为 64 个，还要考虑分配粒度和内核限制。引入寄存器分块时需重新设计线程块尺寸，例如改为 256 线程，再依据实际资源占用调优。
- **2D 寄存器分块（Thread Coarsening / Register Tiling）**：上述代码中每做 1 次 FMA 仍需 2 次 Shared Memory 读（受限于 SMEM 带宽）。让每个线程计算 $8 \times 8$ 个 $C$ 的输出元素（把 $8$ 个 $A$ 与 $8$ 个 $B$ 载入寄存器做外积），16 次 SMEM 读可支撑 64 次 FMA，复用率再翻 8 倍。
- **向量化访存**：地址满足 16 字节对齐且有完整四个元素时可尝试 `float4`，边缘用标量回退。共享内存按后续访问模式安排布局，通过填充或重排降低 Bank Conflict。
- **双缓冲软件流水（Double Buffering / `cp.async`）**：开两份 SMEM 缓冲区，在计算第 $t$ 块的同时异步预取第 $t+1$ 块，掩盖几百周期的 Global Memory 访存延迟。

**3. 核心性能评估指标与复杂度**
- **计算量与有效算力（TFLOPS）**：$\text{TFLOPS} = \frac{2 M N K}{t_{\text{sec}} \times 10^{12}}$（例如 $M=N=K=4096$ 总计 $137.4\text{ GFLOPs}$，若耗时 $5\text{ ms}$ 则为 $27.5\text{ TFLOPS}$）。
- **算术强度**：完整分块每步做 $2T^3$ FLOPs，读取 $8T^2$ 字节。只按输入请求估算，$\text{AI}=T/4$，$T=32$ 时为 8 FLOP/B。
- **Roofline**：以 H100 SXM 为例，常规 FP32 理论峰值为 67 TFLOPS。结合实测显存流量计算算术强度，再取算力峰值和带宽乘以算术强度的较小值作为上界。用 Nsight Compute 查看 L2 命中率、共享内存冲突和占用率。

**加分项：**

按组重排输出块索引可使相邻调度的块更可能复用同一行或列的输入分块。收益取决于矩阵尺寸、L2 容量及实际调度，需在相同精度和输入下测量。

> **⚠️ 雷区：** 缺少第二次 `__syncthreads()` 时，快 Warp 可能在慢 Warp 读完前覆盖缓存。边界线程也须参加块同步，不能提前返回。行主序下应让相邻的 `threadIdx.x` 对应连续列。

**用 128 方阵区分 FMA 数和 FLOPs**

- 结果有 128² 个元素，每个元素对长度为 128 的向量求内积，用从零累加的 FMA 表示时为 128³，即 2,097,152 次乘加。
- 性能统计通常按一乘一加计 2 FLOPs，共约 4.19 MFLOP，若严格按朴素点积的独立操作数计算，每个输出为 128 次乘与 127 次加。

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

以逐元素向量加法为例，开发分四步。
1. 在 `.cu` 文件中实现 Kernel 及其启动函数。
2. 检查输入设备、形状和类型，设置设备守卫，按当前流及数据类型启动。
3. 用 pybind11 暴露 Python 模块，并用 `TORCH_LIBRARY` 和 `TORCH_LIBRARY_IMPL` 注册算子和 CUDA 实现。
4. 使用 `torch.utils.cpp_extension` 编译并导入扩展。训练和编译场景还要分别注册梯度和假张量实现。

**详细展开：**

**1. 端到端完整开发代码（以 Vector Add 算子为例）**

**Step 1：编写 CUDA Kernel 与 C++ 启动包装（`vec_add_kernel.cu`）**
```cuda
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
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
    TORCH_CHECK(a.device() == b.device(), "Input devices must match");
    TORCH_CHECK(a.scalar_type() == b.scalar_type(), "Input dtypes must match");
    TORCH_CHECK(a.scalar_type() == at::kFloat || a.scalar_type() == at::kDouble ||
                a.scalar_type() == at::kHalf || a.scalar_type() == at::kBFloat16,
                "Expected FP32/FP64/FP16/BF16");
    const c10::cuda::CUDAGuard device_guard(a.device());
    a = a.contiguous();
    b = b.contiguous();

    // 2. 复用当前设备上 PyTorch 正在使用的 CUDA Stream。
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    auto out = torch::empty_like(a);
    int64_t n = a.numel();
    if (n == 0) return out;

    const int threads = 256;
    TORCH_CHECK(n <= 2147483647LL * threads, "input exceeds grid limit");
    const int blocks = static_cast<int>((n + threads - 1) / threads);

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

// 方式 B（PyTorch 2.x 生产推荐）：注册到 PyTorch Dispatcher，若要使用 torch.compile 还需提供 FakeTensor 实现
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
            extra_compile_args={"cxx": ["-O3"], "nvcc": ["-O3"]},
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
```

构建环境需先安装匹配的 PyTorch、CUDA Toolkit、C++ 编译器、setuptools 和 wheel。在项目目录运行 `python -m pip install . --no-build-isolation`，让构建过程能导入该环境的 PyTorch。可在 `pyproject.toml` 中指定 `setuptools.build_meta`。开发期也可用 `torch.utils.cpp_extension.load` 即时编译。默认不加 `--use_fast_math`，该选项会改变部分数学函数精度和非正规数处理。

```python
import torch
import my_vec_add  # 导入时执行静态注册
a = torch.randn(1024, device="cuda")
b = torch.randn_like(a)
out = torch.ops.my_ops.vec_add(a, b)
torch.testing.assert_close(out, a + b)
```

**2. 接入自动求导**

训练时要调用 torch.ops.my_ops.vec_add；直接从 my_vec_add.vec_add 进入 CUDA 包装函数会绕过该算子的 Dispatcher 注册和反向规则。这里两个输入形状相同且没有广播，两个输入的梯度都等于上游梯度。通过 Dispatcher 调用前，在扩展导入后注册一次即可。

```python
def backward(ctx, grad_out):
    return grad_out, grad_out

torch.library.register_autograd("my_ops::vec_add", backward)
```

**3. 复杂度与开销说明**
- 该向量加算子时间与空间复杂度均为 $O(N)$，连续输入的逻辑全局内存访问量为 $3N \times \text{sizeof}(T)$ Bytes。非连续输入还可能发生额外复制。小向量的调度开销可能占主导，需实测后决定是否融合。

**加分项：**

使用 `torch.compile` 时还要为 schema 注册 `torch.library.register_fake`，返回与实际实现的尺寸、设备、类型和步长一致的假张量。本例面向稠密 CUDA 张量，C++ 先把 a 连续化，再创建同布局输出。假实现不能直接沿用任意非连续输入的步长。

```python
@torch.library.register_fake("my_ops::vec_add")
def vec_add_fake(a, b):
    torch._check(a.device.type == "cuda" and a.device == b.device)
    torch._check(a.dtype == b.dtype)
    torch._check(a.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64))
    torch._check(a.dim() == b.dim())
    for sa, sb in zip(a.shape, b.shape):
        torch._check(sa == sb)
    torch._check(a.numel() <= 2147483647 * 256)
    return torch.empty_like(a.contiguous())
```

导入并注册后，用连续和转置输入分别做 torch.library.opcheck 和数值对照。前者检查注册是否符合约定，梯度数值可另用双精度 gradcheck 验证。CUDA Graph 捕获还取决于流、地址稳定性及主机同步操作。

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

行主序矩阵逐行读取、跨行写回时，同一 Warp 的写入地址可能散落在多个扇区。用共享内存分块中转，先合并读入，再交换块坐标、在块内转置并合并写回。FP32 标量布局用 `tile[32][33]` 分散同列访问对应的 Bank。

**详细展开：**

**1. 非原地转置，输入 M×N，输出 N×M**
```cuda
#include <cuda_runtime.h>
#define TILE_DIM 32
#define BLOCK_ROWS 8

__global__ void transpose_smem(const float* __restrict__ in,
                               float* __restrict__ out, size_t M, size_t N) {
    // +1 Padding 使每行步长为 33，相邻行同列元素错开 1 个 Bank，消除列读 Bank Conflict
    __shared__ float tile[TILE_DIM][TILE_DIM + 1];

    size_t x = size_t(blockIdx.x) * TILE_DIM + threadIdx.x;
    size_t y = size_t(blockIdx.y) * TILE_DIM + threadIdx.y;

    // 1) 合并读 Global Memory -> 按行写 Shared Memory（无 Bank Conflict）
    #pragma unroll
    for (int j = 0; j < TILE_DIM; j += BLOCK_ROWS) {
        if (x < N && (y + j) < M) {
            tile[threadIdx.y + j][threadIdx.x] = in[(y + j) * N + x];
        }
    }
    __syncthreads();

    // 2) 翻转 Block 坐标，保持 threadIdx.x 沿输出矩阵行方向连续写
    x = size_t(blockIdx.y) * TILE_DIM + threadIdx.x;
    y = size_t(blockIdx.x) * TILE_DIM + threadIdx.y;

    // 3) 按列读 Shared Memory（因 +1 Padding 无冲突）-> 合并写 Global Memory
    #pragma unroll
    for (int j = 0; j < TILE_DIM; j += BLOCK_ROWS) {
        if (x < M && (y + j) < N) {
            out[(y + j) * M + x] = tile[threadIdx.x][threadIdx.y + j];
        }
    }
}

// 已确认矩阵大小可表示，且网格不超过设备限制。
void launch_transpose(const float* in, float* out, size_t M, size_t N) {
    if (!M || !N) return;
    dim3 block(TILE_DIM, BLOCK_ROWS);
    dim3 grid(1 + (N - 1) / TILE_DIM, 1 + (M - 1) / TILE_DIM);
    transpose_smem<<<grid, block>>>(in, out, M, N);
}
```

**2. 访存与 Bank Conflict 原理：**
- **合并访存**：按 32 B 扇区计，若 32 个线程各向不同扇区写一个 float，有效字节占比为 `4/32=1/8`。这是扇区利用率，不能当作实测带宽比例。示例中相邻线程读写相邻列，完整且起始地址按 32 B 对齐的 Warp 只需 4 个扇区，边界或错位时利用率会降低。
- **Bank Conflict 消除**：FP32 下每 Bank 宽 4B、共 32 Bank。若声明 `tile[32][32]`，写回阶段 `tile[threadIdx.x][col]` 中 32 线程访问同列不同行，地址步长 32，全部落入同一 Bank 触发 32-way Conflict；改为 `tile[32][33]` 后，第 `r` 行第 `c` 列映射到 `(33r + c) % 32 = (r + c) % 32`，32 个线程严格分散到 32 个不同 Bank。
- **复杂度分析**：总工作量 $O(MN)$，每块占用 $32\times33\times4$ 字节共享内存，逻辑全局访存量 $2MN \times 4\text{B}$（1 读 1 写），属于典型 Memory-Bound 算子，采用 `BLOCK_ROWS = 8` 让单线程处理 4 个元素有利于指令级并行（ILP），相对每元素一线程减少了每块所需的线程数。

**加分项：**

- **向量化布局**：33 个 float 的行距无法保证每行都按 16 B 对齐。对起始地址对齐、行宽为 32 个 float 的分块，标量 `col ^ row` 会扰动向量内部顺序。可按四个 float 一组，令 `chunk = col >> 2`、`phys_chunk = chunk ^ (row & 7)`、`phys_col = 4 * phys_chunk + (col & 3)`，读写双方使用相同映射。这样保留组内顺序及组首对齐。转置后还要重新组织连续向量，边缘不足四项时用标量。需按具体指令和线程映射验证 Bank Conflict，TMA 另有硬件支持的布局及对齐约束。
- **Diagonal Block Indexing（对角块映射）**：若实测显示相邻块集中访问某些显存分区，可以尝试对角重排块索引后比较吞吐。分区映射取决于硬件，不能仅凭矩阵宽度是 2 的幂判断。

> **⚠️ 雷区：** 切忌忘记翻转 `blockIdx.x` 和 `blockIdx.y` 而直接按 `out[x * M + y]` 写回，那样依然是跨步写 Global Memory，Shared Memory 完全白用；同时切勿在 `if (x < N && y < M)` 分支内部调用 `__syncthreads()`，否则边界块内线程可能在不同分支执行同步，行为未定义，可能挂起或产生错误结果。

**常见追问**：转置引入 float4 向量化或 Hopper TMA 时，如何同时满足地址对齐、边界处理和共享内存访问要求？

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

对于非空、无 NaN 和正无穷且至少有一个有限值的浮点行，数值稳定的 Safe Softmax 在计算指数前先减去沿目标维度 `dim` 的最大值 $m = \max_i x_i$，利用 $\text{softmax}(x_i) = \frac{e^{x_i - m}}{\sum_j e^{x_j - m}}$ 的平移不变性，将所有指数项限制在 $[0, 1]$ 区间内，彻底避免 `exp` 上溢产生 `inf/inf = NaN`，同时保证至少有一项为 $e^0 = 1$ 避免分母全下溢为 0。

其中 `keepdim=True` 保留被归约维度的长度为 1，确保 `x - max_val` 和 `exp_x / sum_exp` 在任意 `dim` 下都能沿正确轴完成广播。

**详细展开：**

**1. PyTorch 手撕实现（支持任意 dim 与混合精度保护）：**
```python
import torch

def safe_softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    # 混合精度下在 FP32 中做归约，防止 FP16(max~65504) 累加溢出或精度损失
    orig_dtype = x.dtype
    if not x.is_floating_point():
        raise TypeError("expected floating point scores")
    work = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
    empty = torch.isneginf(work).all(dim=dim, keepdim=True)
    work = work.masked_fill(empty, 0.0)

    # 1) 求最大值并保留维度，.values 取出张量
    x_max = torch.max(work, dim=dim, keepdim=True).values

    # 2) 平移后求指数，所有值落在 [0, 1]，杜绝 exp 上溢
    exp_x = torch.exp(work - x_max)

    # 3) 沿同维度求和并保留维度，做归一化
    sum_exp = torch.sum(exp_x, dim=dim, keepdim=True)
    out = exp_x / sum_exp
    return out.masked_fill(empty, 0.0).to(orig_dtype)
```

**2. 减去最大值的数值稳定性分析：**
- **防上溢（Overflow）**：FP32 的 `exp(x)` 在 $x > 88.72$ 时即溢出为 `+inf`，FP16 更是早在 $x > 11.09$ 就溢出。减去 `x_max` 后最大值变为 0，指数最大值为 1，彻底消除上溢。
- **防分母下溢为 0（Underflow）**：若所有 $x_i$ 均为极小负数（如 -1000），直接算 `exp(x)` 会全部下溢为 0 导致 `0/0 = NaN`；减去最大值后至少有一个元素满足 $x_k - m = 0 \Rightarrow e^0 = 1$，保证分母 $\ge 1$。

**3. `keepdim=True` 对广播机制的关键作用：**
- 假设 `x` 形状为 `(B, S, V)`，沿 `dim=1` 求最大值：
  - 若 `keepdim=True`，`x_max` 形状为 `(B, 1, V)`，与 `(B, S, V)` 逐维对齐，第 1 维由 `1` 广播到 `S`，语义完全正确。
  - `keepdim=False` 得到 `(B,V)`，按右对齐规则会让 B 与 S 对齐。两者不等且都大于 1 时会报错，相等时可能静默地按序列位置取错批次的最大值。可以用 `unsqueeze(1)` 恢复原轴。
- **复杂度分析**：时间复杂度 $O(N)$，显式实现要计算行最大值、指数、行和与归一化，实际读写量还受临时张量、融合和缓存影响，空间复杂度 $O(N)$。

**加分项：**

- **处理全 `-inf` Mask 行**：在 Attention 带 Padding Mask 时，若整行被掩码为 `-inf`，`(-inf) - (-inf)` 会产生 `NaN`，这里约定全遮蔽行输出全零。在减最大值之前先置换整行，反向传播也不会经过 NaN。
- **Online Softmax 访存融合**：CUDA/Triton 生产算子（如 FlashAttention）采用 Online Softmax，单趟遍历同时动态维护最大值 $m$ 和缩放累加和 $d$，可减少归约所需的输入遍历。要输出完整概率仍需保存或重新读取相应元素。

> **精度边界**：遮蔽项的指数为零，有限输入的极小指数也可能下溢为零。FP16 的动态范围较小，提升到 FP32 有助于避免求和上溢并降低舍入误差。BF16 与 FP32 的指数位数相同，但尾数更短，提升精度主要为减少累加误差。

**常见追问**：在计算交叉熵损失（CrossEntropyLoss）时，为什么生产框架更推荐直接计算 LogSoftmax（LogSumExp 技巧）而不是先算 Softmax 再取 log？

**核验资料**：[小红书面经原帖1](https://www.xiaohongshu.com/explore/6ae56c30000000001a023a30)；[小红书面经原帖2](https://www.xiaohongshu.com/explore/6aa38afc000000000b0028ba)

---

## 8. 手撕代码：使用 PyTorch 实现分组查询注意力（Grouped-Query Attention, GQA）前向计算，并说明扩展 K/V 头时 repeat_interleave 与 repeat 的区别？

> 原题 ID：`q6033`

**高频程度**：★★★★

**考察点**：GQA 分组查询注意力前向计算实现，以及 repeat_interleave 与 repeat 在多头分组映射与内存布局上的本质区别

**回答框架**：

1) 核心结论：GQA 将 Q 头按组共享更少的 KV 头以减少 KV Cache 容量和潜在读取量；2) 代码实现：完整写出 Q/K/V 投影、reshape、KV 组扩展与手写缩放点积注意力计算，补充 enable_gqa 的限制；3) 核心对比：拆解 repeat_interleave（逐元素重复）与 repeat（整块平铺）的逻辑错误差异，以及 expand 视图与 reshape 可能产生的拷贝；4) 工程取舍：MHA/GQA/MQA 显存与精度权衡。

**参考回答**：

**回答：**

Grouped-Query Attention（GQA）是介于 MHA 与 MQA 之间的折中架构：将 `num_q_heads` 个查询头均分为 `num_kv_heads` 组，每组内 `group_size = num_q_heads // num_kv_heads` 个 Q 头共享同一组 K/V 头，在头维度和序列长度不变、未复制 KV 头时，缓存容量是 MHA 的 `1 / group_size`。实际 HBM 读取量还取决于分组内复用、缓存和临时扩展。

在扩展 KV 头时，必须让同一个 KV 头相邻重复以对齐同组 Q 头，因此应使用 `repeat_interleave`（或按相同分组顺序扩展后重排），而不能直接用 `repeat`。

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
        # 约定 S > 0，attn_mask 可广播至 (B, Hq, S, S)，True/1 保留，False/0 遮蔽。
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
        # 全遮蔽行没有概率分布。约定权重为零，并在 softmax 前消除未定义的梯度。
        empty = torch.isneginf(scores).all(dim=-1, keepdim=True)
        work = scores.float() if scores.dtype in (torch.float16, torch.bfloat16) else scores
        safe = work.masked_fill(empty, 0.0)
        attn = F.softmax(safe, dim=-1).masked_fill(empty, 0.0).to(q.dtype)
        out = torch.matmul(attn, v)  # (B, Hq, S, d)
        out = out.transpose(1, 2).contiguous().view(B, S, D)
        return self.o_proj(out)
```

**2. `repeat_interleave` vs `repeat` 的本质区别：**
- 设 `num_kv_heads = 2`（记为 `[K0, K1]`），`group_size = 2`，`num_q_heads = 4`（`[Q0, Q1]` 属组 0，`[Q2, Q3]` 属组 1）：
  - **`k.repeat_interleave(2, dim=1)`**：沿 `dim=1` **逐元素连续重复**，结果为 `[K0, K0, K1, K1]`，严格保证 `(Q0, Q1)` 绑定 `K0`、`(Q2, Q3)` 绑定 `K1`，与预训练权重分组完全一致。
  - **`k.repeat(1, 2, 1, 1)`**：沿 `dim=1` **整块平铺重复**，结果为 `[K0, K1, K0, K1]`，导致 `Q1` 错配到 `K1`、`Q2` 错配到 `K0`。这会改变原有预训练权重的头映射。
- **复杂度分析**：仅注意力矩阵乘的时间复杂度 $O(B H_q S^2 d)$；KV 投影参数与 KV Cache 显存降为 MHA 的 $H_{kv} / H_q$。

**加分项：**

- **内存开销**：`repeat_interleave` 会物化重复值。`expand` 只创建零步长视图，但合并头维的 `reshape` 可能触发复制。原生 GQA 内核可以按查询头号直接索引 KV 头，免去显式扩展。
- **Tensor Parallel**：按头均分时先确认查询头数可被 TP 整除。以 32 个 Q 头、4 个 KV 头、TP=8 为例，每张卡计算连续 4 个 Q 头，每两张相邻卡分别保存一份相同的 KV 头，以服务同组 8 个 Q 头。复制会减少缓存节省量。Qwen2.5-7B 的 28 个 Q 头不满足这一 TP=8 的均分条件。

> **实现边界**：使用 `F.scaled_dot_product_attention(q, k, v, enable_gqa=True)` 时，传入尚未扩展的 K/V，要求 K、V 头数相同且能整除 Q 头数。设备和后端支持有限，可能仍会物化扩展。应验证掩码语义、全遮蔽行行为和峰值显存。

**常见追问**：单步 Decode 时，将同组 Q 头排为 (B, Hkv, group_size, d)，如何与 K 组成小矩阵乘并复用数据？为什么 group_size 很小时未必能提高 Tensor Core 利用率？

**核验资料**：[小红书面经原帖1](https://www.xiaohongshu.com/explore/6a6efa530000000028005c8c)；[小红书面经原帖2](https://www.xiaohongshu.com/explore/6aa38afc000000000b0028ba)

---

## 9. 手撕代码：使用 PyTorch 实现 GQA（Grouped-Query Attention），要求支持推理阶段的 KV Cache 增量更新（past_key_values）、Batch 与变长序列 Attention 计算？

> 原题 ID：`q6034`

**高频程度**：★★★★

**考察点**：支持 KV Cache 增量更新与变长序列（Padding Mask + 因果偏移掩码）的GQA 推理示例及缓存拷贝成本

**回答框架**：

1) 核心结论：推理分 Prefill 与 Decode 两阶段，通过 past_key_values 缓存历史 KV 避免重复计算，并结合 attention_mask 与因果偏置处理变长 Batch；2) 关键机制：拼接顺序、动态因果掩码构造（past_len 偏移）及五维广播实现 GQA 分组；3) 代码实现：完整可运行的 PyTorch 模块；4) 工程边界：变长 Padding 浪费与 Ragged/PagedAttention 演进。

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

        # 2) 五维广播计算 Attention Scores: (B, H_kv, G, S_new, S_total)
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
            pad_query = attention_mask[:, None, None, past_len:, None] == 0
            scores = scores.masked_fill(pad_mask | pad_query, float("-inf"))

        # 全遮蔽行没有概率分布。约定权重为零，并在 softmax 前消除未定义的梯度。
        empty = torch.isneginf(scores).all(dim=-1, keepdim=True)
        work = scores.float() if scores.dtype in (torch.float16, torch.bfloat16) else scores
        safe = work.masked_fill(empty, 0.0)
        attn = F.softmax(safe, dim=-1).masked_fill(empty, 0.0).to(q.dtype)
        out = torch.matmul(attn, v.unsqueeze(2))  # (B, H_kv, G, S_new, d)
        out = out.permute(0, 3, 1, 2, 4).contiguous().view(B, S_new, D)
        return self.o_proj(out), present_kv
```

**2. 关键设计与复杂度分析：**
- **复杂度对比**：相较于每步重算整个前缀，开启 KV Cache 后，单步 Decode 的两次注意力矩阵乘复杂度从 $O(B H_q S^2 d)$ 降至 $O(B H_q S d)$，历史 KV 的访存可能成为瓶颈（若每个 K/V 元素占 p 字节，单层完整历史的逻辑读取量为 `2 * B * H_kv * S_total * d * p` 字节。实际 HBM 流量还取决于缓存命中与重复读取）。
- **左填充（Left Padding）约定**：批量自回归生成时，Batch 内变长 Prompt 通常做左填充，使得所有样本最新生成的 Token 对齐在最右侧，配合 `position_ids` 偏移保证 RoPE 位置编号准确。

**加分项：**

- **缓存更新**：逐 token 解码时，已有长度为 $s$ 的缓存用 `torch.cat` 追加一次需复制 $O(s+1)$ 个位置。从长度 $P$ 的前缀生成 $S$ 步，累计为 $O(PS+S^2)$。预分配存储按位置写入或使用分页缓存可以避免重复复制整个前缀。动态形状和地址还会增加 CUDA Graph 重用难度。
- **广播边界**：五维写法省去了显式 `repeat_interleave`。后端为支持广播矩阵乘可能仍需临时转换布局。`attention_mask` 需覆盖全部历史及新增位置，返回的缓存含填充槽，下一步要继续维护完整掩码。
- **Ragged / Varlen 无填充计算**：用 `flash_attn_varlen_func` 时可沿 token 轴压紧有效位置，Q 形状为 `(total_q, H_q, d)`，K/V 为 `(total_k, H_kv, d)`。分别传入以 0 起始的累计长度 `cu_seqlens_q`、`cu_seqlens_k` 和各自最大长度，避免按批内最长样本补齐。块边缘仍可能存在空闲计算。

> **⚠️ 雷区：** 千万不要把 `repeat_interleave` 之后的 K/V 存进 `past_key_values`，否则 GQA 的显存压缩优势荡然无存；另外 Chunked Prefill 场景下 `past_len > 0` 且 `S_new > 1`，若直接用 `torch.tril(ones(S_new, S_total))` 会漏掉 `past_len` 的列偏移导致新 Token 看不到历史缓存！

**常见追问**：在 Continuous Batching（连续批处理）中，同一个 Batch 内既有处于 Prefill 阶段的请求又有处于 Decode 阶段的请求，如何统一组织它们的 KV Cache 与 Attention 计算？

**核验资料**：[小红书面经原帖1](https://www.xiaohongshu.com/explore/6af12bb8000000003501c13e)；[小红书面经原帖2](https://www.xiaohongshu.com/explore/6abb5bc7000000001b02e684)

---

## 10. 如何从零实现 K-Means，并验证空簇、收敛与初始化的影响？

> 原题 ID：`q6035`

**高频程度**：★★★

**考察点**：K-Means++ 的概率归一化、空簇处理、收敛边界与最终标签一致性

**回答框架**：

1) 写出簇内平方和，解释 Lloyd 交替优化。2) 实现 K-Means++ 初始化、最近中心分配、更新及空簇处理。3) 分析终止条件、最终标签和复杂度。4) 比较分块矩阵乘的速度与数值误差，说明选 K 和 IVF 粗量化。

**参考回答**：

**目标与假设**

K-Means 用 K 个质心表示 N 个 D 维样本，最小化各样本到所属质心的平方欧氏距离之和。固定质心时选最近者，固定分配时取簇内均值。下面用有限浮点输入，距离平方及求和应在 float64 可表示的范围内。若不同取值不足 K 个，允许重复中心和空簇。

$$\mathrm{SSE}=\sum_{i=1}^{N}\lVert x_i-\mu_{z_i}\rVert_2^2,\qquad z_i\in\{1,\ldots,K\}.$$

Lloyd 算法交替优化分配 $z_i$ 与质心 $\mu_j$，可类比硬分配的 EM。这里每个样本只选一个簇，普通高斯混合模型的 EM 则计算软责任度。K-Means++ 每轮以样本到已选中心的最近距离平方为权重抽样。

```python
import numpy as np

def kmeans(X, k, max_iters=100, tol=1e-4, seed=42):
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] == 0 or not np.isfinite(X).all():
        raise ValueError("expected a finite N by D matrix")
    n = len(X)
    if not 1 <= k <= n or max_iters < 1 or not 0 <= tol < np.inf:
        raise ValueError("invalid k, max_iters or tol")
    rng = np.random.default_rng(seed)
    centers = np.empty((k, X.shape[1]))
    centers[0] = X[rng.integers(n)]
    nearest = np.full(n, np.inf)
    for j in range(1, k):
        d2 = ((X - centers[j - 1]) ** 2).sum(axis=1)
        nearest = np.minimum(nearest, d2)
        total = nearest.sum()
        # 距离全为零时所有样本已经被覆盖，不能构造零和概率向量。
        index = rng.choice(n, p=nearest / total) if total > 0 else rng.integers(n)
        centers[j] = X[index]

    def assign(C):
        distances = np.empty((n, k))
        for j, c in enumerate(C):
            distances[:, j] = ((X - c) ** 2).sum(axis=1)
        labels = distances.argmin(axis=1)
        return labels, distances[np.arange(n), labels]

    for _ in range(max_iters):
        labels, d2 = assign(centers)
        updated = centers.copy()
        for j in range(k):
            members = X[labels == j]
            if len(members):
                updated[j] = members.mean(axis=0)
            else:
                index = d2.argmax()
                updated[j] = X[index]
                d2[index] = -1  # 本轮其余空簇不再选同一行
        shift = np.linalg.norm(updated - centers, axis=1).max()
        centers = updated
        if shift <= tol:
            break
    labels, d2 = assign(centers)
    return centers, labels, float(d2.sum())
```

**复杂度与验证**

增量维护最近距离使 K-Means++ 初始化为 O(NKD)。进行 T 次迭代的总时间为 O((T+1)NKD)，计入距离矩阵、样本临时副本和质心，额外空间为 O(NK+ND+KD)。大数据可分批计算最近中心，避免存整个距离矩阵。

Lloyd 迭代的目标值通常非增，但不保证全局最优。不同初始化可取多次运行中 SSE 最低的一组。提前停止时应按最终中心重新分配标签，此时各中心未必恰好等于新分组的均值。测试至少覆盖全相同样本、K=1、K=N、只迭代一次和含重复点的输入。

**工程优化与取舍**

对一个样本块 X 和中心矩阵 C，按平方距离展开可用 BLAS 的 GEMM 批量计算点积。

```python
d2 = ((X * X).sum(axis=1)[:, None] + (C * C).sum(axis=1)[None, :]
      - 2.0 * (X @ C.T))
np.maximum(d2, 0.0, out=d2)
labels = d2.argmin(axis=1)
```

- 分块大小为 B 时只需保留 $B\times K$ 个距离。大而接近的向量相减可能发生消去，截断只能去掉负值，无法恢复丢失的有效位。近距离候选可用原代码的差平方重算。
- 预处理要考虑各维单位和特征权重。标准化会改变距离含义，离群点也会拉偏均值。选择 K 可结合 SSE 肘部、轮廓系数、跨初始化稳定性与业务指标。
- Mini-Batch K-Means 用小批量增量更新，适合大数据。Elkan 用三角不等式跳过部分距离计算，代价是额外的界限存储。
- Faiss 的 IVF 可使用 K-Means 学习粗量化中心，按最近中心建立倒排列表。查询时通过 `nprobe` 控制扫描的列表数，评估召回率和延迟的取舍。

**常见追问**：在倒排向量索引中，聚类结果很不均衡会怎样影响检索延迟？

**核验资料**：[小红书面经原帖1](https://www.xiaohongshu.com/explore/6b28903f000000002a00de52)

---

## 11. 手撕代码：使用 NumPy 实现 RoPE 旋转位置编码；当模型训练长度为 2048、推理需外推到 8192 时，使用位置插值（Position Interpolation）补全实现，并说明两种做法的差别？

> 原题 ID：`q6036`

**高频程度**：★★★

**考察点**：RoPE 复数旋转位置编码的 NumPy 实现、Position Interpolation 线性位置缩放（2048->8192）及外推与插值的频率分布差异

**回答框架**：

1) 推导 RoPE 点积中的相对位置项。2) 固定训练和目标长度，用 NumPy 预计算角度表并按位置应用。3) 对比直接外推和静态 PI 的角度范围、局部分辨率与缓存一致性。4) 说明 NTK-Aware 与 YaRN 的取舍。

**参考回答**：

**回答：**

RoPE（Rotary Position Embedding）将特征维按两两配对视为复平面向量，对第 $m$ 个 Token 的第 $i$ 对分量施加角度为 $m \theta_i$（其中 $\theta_i = \text{base}^{-2i/d}$）的二维旋转，使点积中由旋转引入的位置项只取决于相对位移，$(R_m q)^\top (R_n k)=q^\top R_{n-m} k$。点积仍与内容向量有关。

当训练长度 $L=2048$ 需推理到 $L'=8192$ 时，位置插值（Position Interpolation, PI）将位置索引 $m$ 线性缩放为 $m' = m \cdot \frac{L}{L'} = \frac{m}{4}$，把超出训练分布的外推问题转化为落在 $[0, 2048)$ 内的插值问题。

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
    target_len: int = 8192,
):
    if seq_len <= 0 or head_dim <= 0 or head_dim % 2 or base <= 0:
        raise ValueError("invalid RoPE parameters")
    if use_pi and not (0 < train_len <= target_len and seq_len <= target_len):
        raise ValueError("invalid PI lengths")
    # 逆频率 theta_i = base^(-2i/d), shape: (head_dim // 2,)
    inv_freq = 1.0 / (base ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))
    positions = np.arange(seq_len, dtype=np.float32)

    # Position Interpolation: 将 [0, 8192) 线性压缩回训练区间 [0, 2048)
    if use_pi:
        scale = target_len / train_len  # 与本次计算的表长无关
        positions = positions / scale

    angles = np.outer(positions, inv_freq)  # (seq_len, head_dim // 2)
    return np.cos(angles), np.sin(angles)

def apply_rope(x, cos, sin, position_ids=None):
    """x: (B, H, S, D), 采用交错配对 (x_{2i}, x_{2i+1})"""
    B, H, S, D = x.shape
    if D % 2 or cos.shape != sin.shape or cos.shape[1] != D // 2:
        raise ValueError("incompatible RoPE table")
    if not np.issubdtype(x.dtype, np.floating):
        raise TypeError("expected floating point x")
    x_even = x[..., 0::2]
    x_odd  = x[..., 1::2]
    if position_ids is None:
        if S > len(cos):
            raise ValueError("table too short")
        cos, sin = cos[:S][None, None], sin[:S][None, None]
    else:
        ids = np.asarray(position_ids)  # (S,) 或 (B, S)
        if ids.shape not in ((S,), (B, S)) or not np.issubdtype(ids.dtype, np.integer):
            raise ValueError("invalid position_ids")
        if np.any(ids < 0) or np.any(ids >= len(cos)):
            raise ValueError("position beyond table")
        ids = np.broadcast_to(ids, (B, S))
        cos, sin = cos[ids][:, None], sin[ids][:, None]
    out = np.empty_like(x)
    out[..., 0::2] = x_even * cos - x_odd * sin
    out[..., 1::2] = x_even * sin + x_odd * cos
    return out

# 使用示例：推理长度 8192，训练长度 2048
cos_pi, sin_pi = precompute_rope_freqs(8192, 128, use_pi=True, target_len=8192)
# 缓存已有 2048 个位置，新 token 使用索引 2048
x = np.ones((1, 8, 1, 128), dtype=np.float32)
rotated = apply_rope(x, cos_pi, sin_pi, position_ids=[2048])
```

**2. 直接外推 vs 位置插值（PI）的核心差别：**
- **直接外推**：沿用原来的角速度，位置 $m\ge 2048$ 时部分低频分量进入训练时未覆盖的角度范围，长距离注意力可能退化。
- **静态 PI**：位置 8191 映射到 2047.75，所有频段的相邻位置相位差缩至原来的四分之一，近邻分辨率可能降低。需要用短文本和长文本分别验证，通常配合长文本微调。
- **复杂度分析**：预计算频率表时间与空间均为 $O(S \cdot D)$；应用旋转为纯逐元素操作，时间复杂度 $O(B H S D)$，不增加 Attention 矩阵复杂度。

**加分项：**

- 增大 `base` 的 NTK-Aware 方案对不同频率的缩放程度不同。YaRN 区分高频保留、中频过渡和低频插值，并调整注意力尺度。Llama 3.1 的 `llama3` 分段缩放也依赖波长，与 `yarn` 是两套不同的配置。

> **缓存一致性**：同一请求的 Q 和 K 必须使用一致的旋转规则。静态 PI 在短前缀阶段也用目标缩放倍率，分块时传入全局位置。若动态改变倍率，需要显式处理已缓存的 K，例如按新规则重新计算，避免与新 Q 错位。

**常见追问**：NTK-Aware RoPE 通过调大 base（如从 10000 增大到 500000）来扩展上下文，它在数学上是如何实现对高频和低频维度差异化缩放的？

**核验资料**：[小红书面经原帖1](https://www.xiaohongshu.com/explore/6b1935900000000028023f55)

---

## 12. 在 RoPE 的代码实现中，相邻两维配对（x[..., 0::2] 交错分组）与前后半分组（half-split）两种实现方式是否数学等价？

> 原题 ID：`q6037`

**高频程度**：★★★

**考察点**：RoPE 交错分组（interleaved）与前后半分组（half-split）的正交置换数学等价性及权重加载兼容性约束

**回答框架**：

1) 核心结论：从头训练时两者完全数学等价（差一个固定置换矩阵 P），但加载已训练权重时不可混用；2) 数学证明：利用置换矩阵 P 的正交性 P^T P = I 证明内积严格不变；3) 代码验证：PyTorch 给出两种实现及置换映射验证；4) 工程原因：按模型头数转换权重并匹配旋转内核的配对方式。

**参考回答**：

**回答：**

**在从头训练的数学表达能力上，两种实现完全等价；但在加载已训练好的模型权重做推理时，两者需要同步转换投影权重才能切换。** 本质上，交错分组（Llama 原版/RoFormer：`(x_0, x_1), (x_2, x_3)`）与前后半分组（Transformers 中的 Llama：`(x_0, x_{d/2}), (x_1, x_{d/2+1})`）只相差一个固定维度的**置换矩阵 $P$**，由于置换矩阵是正交矩阵（$P^\top P = I$），只要投影权重 $W_Q, W_K$ 的输出行按同一置换重排，两者算出的 Attention 分数在实数运算下相同。

**详细展开：**

**1. 数学等价性严格证明：**
设 $d$ 维向量 $x$ 在交错分组下的旋转矩阵为块对角阵 $R_{\text{inter}}(m)$，置换矩阵 $P$ 将交错排列映射到前后半排列：$x_{\text{half}} = P x_{\text{inter}}$，则前后半分组对应的旋转矩阵恰好为 $R_{\text{half}}(m) = P R_{\text{inter}}(m) P^\top$。
若令新投影权重为 $W'_Q = P W_Q, W'_K = P W_K$，则：
$$(R_{\text{half}}(m) q')^\top (R_{\text{half}}(n) k') = (P R_{\text{inter}}(m) P^\top P q)^\top (P R_{\text{inter}}(n) P^\top P k) = q^\top R_{\text{inter}}(m)^\top P^\top P R_{\text{inter}}(n) k = (R_{\text{inter}}(m) q)^\top (R_{\text{inter}}(n) k)$$
浮点实现改变了求和次序，即使数学上相同也可能有舍入误差。比较输出时要结合 dtype 和尺度选取容差，不能据此保证训练轨迹完全一致。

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

# 对 q、k 做同一置换后，在浮点容差内核对注意力分数。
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

- **内核布局**：half-split 的每个半段沿末维连续，交错布局可把相邻两项成对加载。FlashAttention 的 `apply_rotary_emb` 默认 `interleaved=False`，也能设为 True。性能取决于具体内核。
- **权重转换**：从交错切换到前后半布局时，完整旋转每个头，令 `W.view(h, head_dim // 2, 2, hidden).transpose(1, 2).reshape_as(W)` 重排输出行。GQA 的 Q 投影取 `h=n_heads`，K 投影取 `h=n_kv_heads`。若有偏置也要重排。部分旋转则只置换每头的旋转区间。

> **⚠️ 雷区：** 只切换配对方式而保留原来的权重排列，会把不同通道分到错误的旋转对，改变注意力分数。

**常见追问**：在写 CUDA/Triton 的 Fused RoPE Kernel 时，half-split 和 interleaved 两种布局下，线程如何映射寄存器读写才能同时实现 Global Memory 合并访存与零额外开销？

**核验资料**：[小红书面经原帖1](https://www.xiaohongshu.com/explore/6b1935900000000028023f55)

---

## 13. 如何用 CUDA 实现两个向量的外积？请给出 kernel 并解释线程映射。

> 原题 ID：`q6038`

**高频程度**：★★★

**考察点**：CUDA 向量外积（Outer Product）的 2D 网格划分、Shared Memory 缓存复用、float4 向量化写与 Memory-Bound 访存特性

**回答框架**：

1) 由输出大小估算 FP32 外积的算术强度上界。2) 给出线程到输出行列的映射。3) 块内共享输入，整组对齐时采用 float4，否则标量写回。4) 比较理想字节数、分块请求量和实测流量。

**参考回答**：

**回答：**

向量外积 $C_{M \times N} = a_M \otimes b_N$（即 $C[i][j] = a[i] \cdot b[j]$）总计算量仅 $MN$ 次乘法，而写入输出矩阵 $C$ 就需要 $4MN$ 字节（FP32），算术强度上限仅为 $0.25\text{ FLOP/Byte}$，是典型的极度 **Memory-Bound** 算子。

高性能实现的核心要点是：

- （1）让 `threadIdx.x` 对应连续列组，便于合并写回。
- （2）用 Shared Memory 缓存当前 Tile 对应的 `a_tile` 和 `b_tile`，消除同块内对 `a, b` 的重复全局访存；
- （3）每次处理四个连续列，对齐且完整时用 `float4` 写回。

**详细展开：**

**1. 高性能 CUDA 外积实现（Shared Memory 缓存 + float4 向量化写）：**
```cuda
#include <cuda_runtime.h>
#include <cstdint>
#define TILE_M 32
#define TILE_N 128  // 32 个线程，每个处理 4 列

__global__ void outer_product_vec4(const float* __restrict__ a,
                                   const float* __restrict__ b,
                                   float* __restrict__ c,
                                   size_t M, size_t N) {
    // 每个 Block 计算 TILE_M x TILE_N 子块，blockDim = (32, 8)
    __shared__ float s_a[TILE_M];
    __shared__ __align__(16) float s_b[TILE_N];

    size_t row_base = size_t(blockIdx.y) * TILE_M;
    size_t col_base = size_t(blockIdx.x) * TILE_N;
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
    size_t global_col = col_base + local_col;
    if (global_col >= N) return;

    // 边界全在 N 内且 16B 对齐时走 float4 向量化写
    bool aligned_vec4 = N - global_col >= 4 && (N % 4 == 0) &&
                        (reinterpret_cast<std::uintptr_t>(c) % 16 == 0);
    float4 b4 = aligned_vec4 ? *reinterpret_cast<float4*>(&s_b[local_col]) : make_float4(0, 0, 0, 0);

    #pragma unroll
    for (int r = threadIdx.y; r < TILE_M; r += blockDim.y) {
        size_t global_row = row_base + r;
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

// 假定各数组互不重叠，M*N 可安全寻址，网格满足设备限制。
void launch_outer(const float* a, const float* b, float* c, size_t M, size_t N) {
    if (!M || !N) return;
    dim3 block(32, 8);
    dim3 grid(1 + (N - 1) / TILE_N, 1 + (M - 1) / TILE_M);
    outer_product_vec4<<<grid, block>>>(a, b, c, M, N);
}
```

**2. 线程映射与访存**

| 维度 | 对应输出位置 |
|---|---|
| `blockIdx.y, blockIdx.x` | 子块左上角 `(32 * blockIdx.y, 128 * blockIdx.x)` |
| `threadIdx.y` | 块内行 `threadIdx.y + 8*t`，t 取 0 到 3 |
| `threadIdx.x` | 块内列 `4*threadIdx.x + k`，k 取 0 到 3 |

完整块每个线程计算 16 个结果，边缘块裁剪无效行列。每个块缓存 32 个 a 和 128 个 b，合计 640 B。相同行上的线程读同一 `s_a[r]`，可利用共享内存广播。

- 输出需 $MN$ 次乘法。每个输入只读一次、输出只写一次时，逻辑字节数为 $4(M+N+MN)$。
- 按代码的有效全局加载和存储请求计，a 的每个元素按列块数重复读取，b 则按行块数重复读取，总量为 $4(M\lceil N/128\rceil+N\lceil M/32\rceil+MN)$ 字节。实际显存流量还受缓存、对齐和事务粒度影响。

**加分项：**

- **在真实网络中优先算子融合**：对单样本列向量 $y=Wx$，权重梯度为 $(\partial L/\partial y)x^\top$，即输出梯度与输入激活的外积。多样本可直接用 GEMM 对这些外积求和，避免将每个样本的矩阵单独写回 HBM。
- **使用 `__ldg()` 只读缓存**：如果不用 Shared Memory，小向量 `a, b` 配合 `__ldg()` 走 Read-Only Texture/L1 缓存时，命中率取决于工作集大小和并发访问模式，但显式 Shared Memory 缓存可确保在 $M, N$ 极大时依然具备确定性的片上复用。

> **⚠️ 雷区：** 全局输出的首地址、每行步长和组内起始位置都需要满足向量对齐。共享内存的 `s_b` 也必须对齐。向量条件不满足时示例使用标量分支。

**常见追问**：如果外积的结果不是单独写回，而是要原地累加到已有矩阵 C += alpha * (a ⊗ b)（即 BLAS 的 GER 算子），访存流量和指令级优化策略会有什么变化？

**核验资料**：[小红书面经原帖1](https://www.xiaohongshu.com/explore/6b1e90ac000000001401a690)

---

## 14. 请使用 CUDA 手写实现一个全精度（FP32）的 LayerNorm 算子？

> 原题 ID：`q6039`

**高频程度**：★★★

**考察点**：FP32 LayerNorm CUDA Kernel 的单趟 Welford / 两趟归约、Warp Shuffle + Shared Memory 层次归约与 float4 向量化访存

**回答框架**：

1) 核心结论：LayerNorm 按行归约均值与方差，是典型 Memory-Bound 算子，高性能实现采用“1 Block 管 1 行 + 标量合并加载 + Warp Shuffle/Shared Memory 层次归约”；2) 数值稳定：对比朴素 E[x^2]-E[x]^2 与 Welford 在线算法精度差异；3) 代码实现：给出完整 FP32 CUDA Kernel；4) 讨论启动约束、H 尺寸适配与 float4 优化。

**参考回答**：

**回答：**

FP32 LayerNorm 对输入矩阵 `[N, H]` 的每一行独立计算均值 $\mu$、方差 $\sigma^2$ 并执行仿射变换 $y_i = \gamma_i \frac{x_i - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta_i$。

示例用一维网格，一个线程块负责一行。相邻线程读取相邻 FP32 标量，用 Welford 递推局部统计量。经 Warp 洗牌和共享内存两级归约后获得整行统计量，第二次读输入时完成归一化和仿射变换。

**详细展开：**

**1. FP32 LayerNorm CUDA Kernel 实现（Welford 归约 + Warp/Block 两级合并）：**
```cuda
#include <cuda_runtime.h>
#include <math.h>

struct WelfordData {
    float mean;
    float m2;     // sum of squared diffs
    int count;
};

__device__ __forceinline__ WelfordData welford_combine(WelfordData a, WelfordData b) {
    if (b.count == 0) return a;
    if (a.count == 0) return b;
    int new_count = a.count + b.count;
    float delta = b.mean - a.mean;
    float weight = float(b.count) / float(new_count);
    float new_mean = a.mean + delta * weight;
    float new_m2 = a.m2 + b.m2 + delta * delta * (float(a.count) * weight);
    return {new_mean, new_m2, new_count};
}

__device__ __forceinline__ WelfordData warp_reduce_welford(WelfordData val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        WelfordData other;
        other.mean  = __shfl_down_sync(0xffffffff, val.mean, offset);
        other.m2    = __shfl_down_sync(0xffffffff, val.m2, offset);
        other.count = __shfl_down_sync(0xffffffff, val.count, offset);
        if ((threadIdx.x & 31) + offset < 32) val = welford_combine(val, other);
    }
    return val;
}

__global__ void layernorm_fp32_kernel(const float* __restrict__ x,
                                      const float* __restrict__ gamma,
                                      const float* __restrict__ beta,
                                      float* __restrict__ y,
                                      int H, float eps) {
    size_t row = blockIdx.x;
    const float* row_x = x + row * H;
    float* row_y = y + row * H;

    // 1) 线程内 Welford 局部归约（步长 blockDim.x 保证合并读）
    WelfordData local = {0.0f, 0.0f, 0};
    for (size_t col = threadIdx.x; col < size_t(H); col += blockDim.x) {
        float v = row_x[col];
        ++local.count;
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

    int num_warps = blockDim.x / 32;
    WelfordData block_res = (threadIdx.x < num_warps) ? smem[lane] : WelfordData{0.0f, 0.0f, 0};
    if (wid == 0) {
        block_res = warp_reduce_welford(block_res);
        if (lane == 0) smem[0] = block_res;
    }
    __syncthreads();

    float mean = smem[0].mean;
    float inv_std = rsqrtf(smem[0].m2 / (float)H + eps);

    // 3) 归一化并乘加 gamma/beta 写回
    for (size_t col = threadIdx.x; col < size_t(H); col += blockDim.x) {
        float norm = (row_x[col] - mean) * inv_std;
        row_y[col] = norm * gamma[col] + beta[col];
    }
}

cudaError_t launch_layernorm(const float* x, const float* gamma, const float* beta,
                             float* y, int N, int H, float eps, int threads = 256) {
    if (N < 0 || H <= 0 || !isfinite(eps) || eps <= 0 ||
        threads < 32 || threads > 1024 || threads % 32 != 0)
        return cudaErrorInvalidValue;
    if (!N) return cudaSuccess;
    layernorm_fp32_kernel<<<N, threads>>>(x, gamma, beta, y, H, eps);
    return cudaGetLastError();
}
```

调用方保证 x、y 为有效的连续 N×H 设备数组，gamma、beta 各含 H 个元素，数组不重叠且满足设备资源限制。满掩码要求完整 Warp，无数据的线程也以计数零参加。计数用 int 表示，合并时先算浮点权重以避免整数乘法溢出。很大的 H 仍会在转换为 FP32 计算权重时产生舍入误差。

**2. 关键细节与复杂度分析：**
- **为什么用 Welford 而非 $E[x^2] - E[x]^2$？** 当输入均值很大、方差很小时（如 $x \approx 10^4 + \mathcal{N}(0, 1)$），$E[x^2]$ 与 $(E[x])^2$ 在 FP32 下相减会发生严重灾难性抵消（Catastrophic Cancellation）甚至算出负方差；Welford 全程基于差值递推，能缓解抵消，单趟即可求得均值和方差，但极端输入仍可能使 FP32 中间结果溢出。
- **访存与复杂度**：固定线程块大小时，总工作量 $O(NH)$。示例每个元素需读两次输入、读各一次缩放与偏置并写一次输出，逻辑流量为 $20NH$ 字节，实际 HBM 流量受缓存影响；当 $H$ 较小（如 $H \le 4096$）时，可将 `row_x` 缓存在寄存器或 Shared Memory 中，将全局内存读从 2 趟降为 1 趟（总访存仅读 $x, \gamma, \beta$ + 写 $y$）。

**加分项：**

- **向量化分发**：若 H 是 4 的倍数且各参与指针按 16 字节对齐，可使用 `float4` 路径，否则保留标量版本。小行可试用一 Warp 一行，大行则比较先缓存和二次读取的性能。
- **倒平方根**：`rsqrtf` 计算单精度倒平方根，`__frsqrt_rn` 明确指定最近偶数舍入，PTX `rsqrt.approx.f32` 提供近似值。不能从函数名推断只需一个周期。特殊函数单元吞吐量和单条指令延迟是不同指标，应按目标架构检查生成指令并实测。

> **⚠️ 雷区：** 面试时写两级归约最容易在第二次归约时漏掉 `if (threadIdx.x < num_warps)` 边界清零，导致未参与计算的 lane 把垃圾值混入 Welford 合并；另外 LayerNorm 的方差必须除以 `H`（有偏方差 `unbiased=False`），切勿误除以 `H - 1`。

**常见追问**：在 Transformer 训练中，LayerNorm 的反向传播（Backward）需要同时计算 dx、dgamma 和 dbeta，如何在 CUDA 中避免所有行对 dgamma/dbeta 做 atomicAdd 引发的严重原子竞争？

**核验资料**：[小红书面经原帖1](https://www.xiaohongshu.com/explore/6b115df2000000000202fab0)

---

## 15. 给定一个真实 Query，如果要用代码实现 GRPO 强化学习训练全流程，你会如何组织 Rollout、Reward、Logprob、Advantage、Loss 计算与参数 Update？

> 原题 ID：`q6040`

**高频程度**：★★★

**考察点**：GRPO（Group Relative Policy Optimization）端到端工程流水线：无 Critic 组内归一化优势、KL 散度估计与 PPO-Clip 迭代更新

**回答框架**：

1) 解释用组内奖励构造优势，省去独立 Critic 及其优化器和激活开销。2) 串联采样、奖励、旧策略和参考策略打分、优势、裁剪损失与参数更新。3) 给出带 Rollout 接口的 PyTorch 训练骨架。4) 讨论 KL 估计偏差、长度归一化和引擎同步。

**参考回答**：

**回答：**

GRPO（Group Relative Policy Optimization，DeepSeek-R1 核心算法）通过**去掉独立的 Critic 价值网络**大幅降低 RLHF 显存与训练复杂度：给定一个真实 Query $q$，用当前策略采样一组 $G$ 条完整回答 $\{o_1, \dots, o_G\}$，经规则/模型打分得到奖励 $\{r_1, \dots, r_G\}$，直接在组内做 Z-score 标准化得到优势值 $A_i = \frac{r_i - \text{mean}(r)}{\text{std}(r) + \epsilon}$，再用 PPO-Clip 策略梯度损失加采样估算的 KL 惩罚项多轮更新策略参数。

**详细展开：**

**1. GRPO 单步训练全流程代码组织（PyTorch 核心骨架）：**

示例只处理一个未填充、非空的 prompt（形状 `[1,P]`）。调用方提供 `rollout(model, prompts)` 和 `reward_fn(ids, prompt_len, mask)`。前者按模型原分布采样，返回含前缀的序列和仅回答部分的布尔掩码。每条回答至少含一个有效 token，包含首个 EOS，之后在右侧填充合法词表 ID。奖励函数忽略填充并返回同设备的 G 个有限分数。假设模型为严格因果解码器，右侧填充不会影响之前的有效位置。
```python
import torch
import torch.nn.functional as F

def compute_token_logprobs(model, input_ids: torch.Tensor, prompt_len: int) -> torch.Tensor:
    """计算生成段每个 token 的 log p(a_t | s_t), shape: (G, resp_len)"""
    logits = model(input_ids).logits[:, prompt_len - 1 : -1, :]   # 对齐 next-token 预测
    target = input_ids[:, prompt_len:]
    log_probs = F.log_softmax(logits.float(), dim=-1)
    return log_probs.gather(dim=-1, index=target.unsqueeze(-1)).squeeze(-1)

def grpo_train_step(policy_model, ref_model, optimizer, prompt_ids, rollout, reward_fn,
                    group_size: int = 8, mu_epochs: int = 2, clip_eps: float = 0.2, beta_kl: float = 0.04):
    prompt_len = prompt_ids.size(1)

    if group_size < 2 or mu_epochs < 1 or prompt_ids.shape[0] != 1 or prompt_len < 1:
        raise ValueError("invalid group, epochs or prompt")
    # 关闭 dropout，eval() 仍允许梯度。ref_model 为独立、冻结的参考模型。
    ref_model.eval()
    policy_model.eval()
    with torch.no_grad():
        expanded_prompts = prompt_ids.repeat(group_size, 1)
        full_ids, resp_mask = rollout(policy_model, expanded_prompts)  # 自定义采样接口

        if (full_ids.ndim != 2 or full_ids.shape[0] != group_size
                or resp_mask.shape != full_ids[:, prompt_len:].shape
                or resp_mask.dtype != torch.bool or not resp_mask.any(dim=1).all()):
            raise ValueError("expected at least one valid response token per sample")

        # 2) Reward 阶段：规则校验（如数学/代码单测）或 RM 打分 -> (G,)
        rewards = reward_fn(full_ids, prompt_len, resp_mask).float()

        if rewards.shape != (group_size,) or not torch.isfinite(rewards).all():
            raise ValueError("expected one finite scalar reward per sample")

        # 3) Logprob 阶段：一次性缓存采样策略 old_logp 与参考策略 ref_logp
        old_logp = compute_token_logprobs(policy_model, full_ids, prompt_len)    # (G, resp_len)
        ref_logp = compute_token_logprobs(ref_model, full_ids, prompt_len)       # (G, resp_len)

        # 4) Advantage 阶段：组内相对归一化，广播到该轨迹所有有效 token
        adv = (rewards - rewards.mean()) / (rewards.std(unbiased=False) + 1e-8)  # (G,)
        adv = adv.unsqueeze(-1)                                                  # (G, 1)

    # 5) Loss 与 Update 阶段：对同一批 Rollout 数据执行 mu 轮 PPO-Clip 更新
    for _ in range(mu_epochs):
        new_logp = compute_token_logprobs(policy_model, full_ids, prompt_len)
        log_ratio = (new_logp - old_logp).masked_fill(~resp_mask, 0)
        delta = (ref_logp - new_logp).masked_fill(~resp_mask, 0)
        if not (torch.isfinite(log_ratio).all() and torch.isfinite(delta).all()):
            raise FloatingPointError("non-finite log probability difference")
        ratio = torch.exp(log_ratio.clamp(-20, 20))
        surr1 = ratio * adv
        surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
        pg_loss = -torch.minimum(surr1, surr2)

        # 指数的数值保护与 PPO 的策略裁剪用途不同
        z = delta.clamp(-20, 20)
        kl_div = torch.expm1(z) - z

        # 仅在有效生成 token（mask=1）上求均值，避免 padding 污染
        token_loss = (pg_loss + beta_kl * kl_div) * resp_mask
        loss = (token_loss.sum(dim=1) / resp_mask.sum(dim=1).clamp(min=1)).mean()

        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite loss")
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy_model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
    return float(loss.item())
```

**2. 关键工程与算法细节：**
- **策略概率**：旧策略在采样期间固定，旧策略与参考策略打分均不建图。若生成使用温度或截断重采样，需按实际行为分布记录概率并检查支持集，不能直接把原始 logits 当作同一分布。每次更新后重新计算当前策略概率。
- **KL 估计**：对固定上下文，令 $p$ 为当前策略，$q$ 为参考策略，$z=\log q(a)-\log p(a)$。若二者具有相同支持集，且 $a\sim p$，则 $E_p[e^z]=1$，故 $e^z-1-z$ 非负且期望为 $D_{\mathrm{KL}}(p\|q)$。这是单个采样动作的 k3 估计，未对整个词表求和。复用旧策略样本做多轮更新后通常已偏离当前分布。估计值无偏也不意味着固定样本直接求导能获得无偏梯度。代码中的 ±20 仅为防止指数溢出的示例保护，触发时也会改变目标和梯度，应监控并排查异常批次。
- **掩码和奖励**：由 prompt 最后一项的 logits 预测首个回答 token。回答等分时组内优势为零，策略优势项没有梯度，但 KL 惩罚仍可能产生梯度。

**工程取舍**

- 长序列和大词表下可按 token 分块处理输出投影与 log-sum-exp，或使用融合的选择性 log-softmax。先构造完整 FP32 概率表再 gather 无法省下这部分峰值显存。分离采样与训练引擎时应同步模型版本并记录实际采样策略。
- 上面按每条回答的有效长度先平均，再对组内回答取平均。DAPO 按批次有效 token 总数归一化，并引入非对称裁剪和动态采样。Dr. GRPO 去掉组内标准差缩放，保留减组均值，并用固定长度常数（例如最大生成长度）替代每条回答的实际长度。

**常见追问**：在千卡规模的 GRPO 训练中，同一组 G 条 Rollout 回答长度差异极大（长尾效应），如何解决推理侧的 GPU 空等气泡问题？

**核验资料**：[小红书面经原帖1](https://www.xiaohongshu.com/explore/6b03a52b00000000160319d1)

---

## 16. 手撕工程题：请编码实现一个深度学习计算图离线图优化的核心算法流程（例如基于拓扑排序遍历计算图并执行图优化 Pass）？

> 原题 ID：`q6041`

**高频程度**：★★★

**考察点**：DAG 输入校验、Kahn 排序、Linear + ReLU 融合的使用关系、反向可达性与死代码消除

**回答框架**：

1) 用无副作用 DAG 表示算子、输入与输出。2) 以 Kahn 算法验证拓扑序，收集 Linear + ReLU 模式并批量改写。3) 从输出反向标记并清理死节点，迭代到不再变更或达到上限。4) 讨论常量折叠和 Conv + BN 作为扩展。

**参考回答**：

**回答：**

以下示例只处理无环、无副作用、每个节点只有一个输出的计算图。先验证输入输出并按拓扑序收集融合候选，再批量把 Linear 与唯一的 ReLU 消费者合并，最后从图输出反向遍历保留所有可达的依赖。常量折叠和 Conv + BN 是可扩展的 Pass。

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
        if node.name in self.nodes:
            raise ValueError(f"duplicate node: {node.name}")
        self.nodes[node.name] = node

    def build_users(self) -> dict[str, list[str]]:
        if not self.outputs or not set(self.outputs).issubset(self.nodes):
            raise ValueError("missing or unknown graph output")
        users = {name: [] for name in self.nodes}
        for n in self.nodes.values():
            for inp in n.inputs:
                if inp not in users:
                    raise ValueError(f"unknown input: {inp}")
                users[inp].append(n.name)
        return users

    def topo_sort(self) -> list[str]:
        """Kahn 算法拓扑排序，同时检测非法环路"""
        users = self.build_users()
        in_deg = {name: len(n.inputs) for name, n in self.nodes.items()}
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
    matches = []
    outputs = set(g.outputs)
    users = g.build_users()
    for name in g.topo_sort():
        if name not in g.nodes:
            continue
        node = g.nodes[name]
        if node.op == "ReLU" and len(node.inputs) == 1:
            prev_name = node.inputs[0]
            prev = g.nodes.get(prev_name)
            # 安全条件：prev 必须是 Linear 且仅被当前 ReLU 消费（且本身非图输出）
            if prev and prev.op == "Linear" and len(users[prev_name]) == 1 and prev_name not in outputs:
                matches.append((prev, node))
    # Linear 和 ReLU 角色互斥，选中的匹配互不重叠。
    # 改写后不再查询旧 users，后续 Pass 会按新图重建。
    for prev, node in matches:
        node.op = "LinearReLU"
        node.inputs = list(prev.inputs)
        node.attrs = {"linear": prev.attrs.copy(), "relu": node.attrs.copy()}
        del g.nodes[prev.name]
    return bool(matches)

def dce_pass(g: Graph) -> bool:
    """从 graph.outputs 反向 BFS 标记活跃节点，清除所有死节点"""
    g.build_users()  # 预检所有输出和依赖，发现悬空引用立即报错
    alive = set(g.outputs)
    q = deque(g.outputs)
    while q:
        cur = q.popleft()
        for inp in g.nodes[cur].inputs:
            if inp not in alive:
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

g = Graph()
for n in [Node("x", "Input"), Node("fc", "Linear", ["x"]),
          Node("y", "ReLU", ["fc"]), Node("unused", "ReLU", ["x"])]:
    g.add_node(n)
g.outputs = ["y"]
run_pass_manager(g)
assert g.topo_sort() == ["x", "y"] and g.nodes["y"].op == "LinearReLU"
```

**2. 复杂度与安全约束分析：**
- **复杂度**：假定节点属性大小有界，单轮 Kahn 排序、模式匹配和 DCE 均为 $O(|V|+|E|)$，最多运行 `max_rounds` 轮。示例只验证结构。实际后端还要能解释融合节点的属性并对照融合前后的数值结果。涉及状态更新或 I/O 时应把副作用节点也视为存活根。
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

LSTM（Long Short-Term Memory）在普通 RNN 的隐藏状态 $h_t$ 之外引入了独立的**细胞状态 $c_t$**，并通过**遗忘门 $f_t$、输入门 $i_t$、候选记忆 $g_t$ 和输出门 $o_t$** 这三道门和一个候选值精细控制信息的保留、写入与暴露。

细胞状态按 $c_t=f_t\odot c_{t-1}+i_t\odot g_t$ 更新。固定门值和候选值时，直通路径的局部雅可比矩阵为 $\mathrm{diag}(f_t)$。遗忘门接近 1 有助于保持这条路径上的梯度。完整梯度还会经过 $h_{t-1}$ 影响各门和候选值的间接路径，长程梯度仍可能衰减。

**详细展开：**

**1. 核心前向公式：**
- 合并投影（工程优化，将 8 次小 GEMM 合并为 2 次大 GEMM）：
  $$[a_i, a_f, a_g, a_o] = W_{ih} x_t + b_{ih} + W_{hh} h_{t-1} + b_{hh}$$
- 门控激活与状态更新：
  $$i_t=\sigma(a_i),\quad f_t=\sigma(a_f),\quad g_t=\tanh(a_g),\quad o_t=\sigma(a_o)$$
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
        if T == 0:
            return x.new_empty(B, 0, self.hidden_size), (h, c)
        outputs = []
        for t in range(T):
            h, c = self.cell(x[:, t, :], (h, c))
            outputs.append(h)
        return torch.stack(outputs, dim=1), (h, c)
```

**3. 复杂度分析：**
- 单层参数量 $4 H (D + H + 2)$；前向时间复杂度 $O(T B H (D + H))$，因 $h_t$ 强依赖 $h_{t-1}$，隐藏状态递推需按时间步串行执行；空间复杂度 $O(B T H)$（反向传播需缓存每步门控激活值）。

**加分项：**

- **跨步投影**：输入侧可以把 `(B,T,D)` 展平为 `(B*T,D)`，一次性计算全部输入投影，再逐步计算循环投影及门控。可减少内核启动次数，收益依赖形状、可用显存和后端。
- **与 PyTorch 对齐**：对应单层、单向、无投影的 `nn.LSTM(batch_first=True)`。两份偏置分别对应 `bias_ih_l0` 和 `bias_hh_l0`，相加才是有效偏置。遗忘门总偏置初始化为 1 是此示例的选择。比较时要拷贝相同权重和偏置，框架状态形状为 `(1,B,H)`，示例省略首维。空序列返回初始状态是本示例的约定。

> **⚠️ 雷区：** 加法路径可以缓解梯度消失，无法保证没有梯度爆炸。可根据梯度范数监控决定是否使用梯度裁剪。

**常见追问**：既然 LSTM 因时间步串行依赖无法像 Transformer 那样并行训练，为什么近年来的 Mamba（SSM）和 RWKV 等线性 RNN 架构又能重新实现训练并行？

**核验资料**：[小红书面经原帖1](https://www.xiaohongshu.com/explore/6af9c91c00000000220394e4)

---

## 18. 如何用 CUDA 实现 N×C 矩阵的逐行 Softmax？以 C=4096 为例，结合 warp 内 shuffle 和 warp 间共享内存完成归约。

> 原题 ID：`q6043`

**高频程度**：★★★

**考察点**：按行 Safe Softmax CUDA Kernel 的 1 Block 管 1 行映射、Warp Shuffle + Shared Memory 两级归约与在线/寄存器优化

**回答框架**：

每块负责一行，warp 内用 shuffle，warp 间用共享内存和屏障。比较三次读入、片上缓存和在线归约的流量，说明参与线程、对齐和精度边界。

**参考回答**：

**回答：**

对 $N \times C$（如 $C=4096$）矩阵按行计算 Softmax 时，每个 Block 负责矩阵的一行（共启动 $N$ 个 Block，采用一维 grid 和一维 block，每 Block 配 128、256 或 512 个线程，使用完整 warp。假设 C > 0 且输入有限），每线程按步长 `blockDim.x` 合并读取多个列元素。行内求最大值 $m$ 和求指数和 $S$ 均采用**层次归约**：第一级在 Warp 内通过 `__shfl_down_sync` 直接在寄存器间蝶形归约（无需共享内存，参与线程仍须遵守 shuffle 掩码约定），第二级由各 Warp 的 lane 0 写入 Shared Memory，同步后交给 Warp 0 做最终归约并将结果广播给整个 Block。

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
    const float* row_x = x + (size_t)row * C;
    float* row_y = y + (size_t)row * C;

    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int num_warps = (blockDim.x + 31) >> 5;
    __shared__ float smem[32];  // 最多 1024 线程 -> 32 Warps

    // Step 1: 求行最大值 row_max（线程局部 -> Warp -> Block）
    float max_val = -FLT_MAX;
    for (size_t col = tid; col < size_t(C); col += blockDim.x) {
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
    __syncthreads();  // 所有 warp 已读出行最大值，才允许覆写 smem[0]

    // Step 2: 求行指数和 row_sum（同样两级归约）
    float sum_val = 0.0f;
    for (size_t col = tid; col < size_t(C); col += blockDim.x) {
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
    for (size_t col = tid; col < size_t(C); col += blockDim.x) {
        row_y[col] = __expf(row_x[col] - row_max) * inv_sum;
    }
}
```

**2. 访存与复杂度分析（以 C=4096, FP32 为例）：**
- **访存与同步**：上面代码每个元素有三次输入读取、一次输出写入，4096 列 FP32 的每行逻辑流量为 64 KiB。`smem[32]` 只暂存归约结果。若另用寄存器或共享内存缓存全行，理想情况下可减到 32 KiB，代价是占用更多片上资源。真实 HBM 流量需结合缓存测量。
- **时间/空间复杂度**：总工作量 O(NC)，每个线程遍历约 ceil(C / blockDim.x) 列，单块含局部扫描的并行深度为 $O(\lceil C/P\rceil + \log_2 P)$，其中 $P$ 为每块线程数。

**加分项：**

- **Online Softmax 单趟归约**：无数据的线程使用空状态 `(-inf, 0)`；只要一侧的 d 为 0，直接返回另一侧，避免两个空状态相减得到 NaN。两侧都非空时，将 `(m_a, d_a)` 与 `(m_b, d_b)` 合并为 `m = max(m_a, m_b), d = d_a * exp(m_a - m) + d_b * exp(m_b - m)`，只需 1 次 Warp+Block 归约即可同时算出 `row_max` 和 `row_sum`，减少跨 warp 归约阶段，所需屏障数取决于暂存布局，且在 `C` 超大放不下 Shared Memory 时也能少做一次逻辑输入读取。
- **向量化和指数精度**。若使用 float4，相关输入和输出指针都需满足 16 B 对齐。连续布局下 C=4096 是 4 的倍数，能维持各行对齐。切片或带步长的视图还要核对首地址、行步长和尾部。向量化可减少访存指令，不保证运行时间按比例降低。示例使用的 __expf 是快速近似函数，可能比 expf 误差更大。应结合输入范围与参考答案检验概率误差，有更高精度要求时可改用 expf。

**同步与归约边界**

1. 本实现用完整 warp 做固定偏移归约。掩码指定且尚未退出的线程须用同一掩码执行对应的 shuffle。读取未参与的源 lane 得到未定义值。若尾 warp 不满，不能直接复用这套全掩码代码，只换掩码也不能使无效的源 lane 变得有效。
2. 第二级归约时 warp 0 本身是完整的，只有前 num_warps 个 lane 有部分结果。其余 lane 同样参与，最大值归约填 -FLT_MAX（假定有限输入），求和归约填 0。
3. 在所有 warp 读完行最大值后才可复用 smem。保留读取 row_max 后的块级屏障以避免读后写竞争。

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

为了使增量解码与完整前向传播在浮点容差内一致，核心要点在于：当 `S_new > 1`（Prefill 或多 Token 增量输入）时，必须根据历史长度 `S_past` 构造带偏移的因果掩码，确保新输入中索引为 `i` 的 Token 可见全部历史 Token 及本段索引 0 到 i 的新 Token（含自身），而单步 Decode（`S_new == 1`）时无需因果掩码。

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
        if d_model <= 0 or num_heads <= 0 or d_model % num_heads:
            raise ValueError("positive d_model divisible by positive num_heads required")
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
        if x.ndim != 3 or x.size(1) == 0 or x.size(-1) != self.d_model:
            raise ValueError("expected (B, S_new > 0, d_model)")
        B, S_new, D = x.shape
        # 投影并变形为 (B, num_heads, S_new, head_dim)
        q = self.q_proj(x).view(B, S_new, self.num_heads, self.head_dim).transpose(1, 2)
        k_new = self.k_proj(x).view(B, S_new, self.num_heads, self.head_dim).transpose(1, 2)
        v_new = self.v_proj(x).view(B, S_new, self.num_heads, self.head_dim).transpose(1, 2)

        # 沿序列维 dim=2 拼接前序 KV Cache
        if cache is not None:
            if not isinstance(cache, tuple) or len(cache) != 2:
                raise ValueError("expected (K, V)")
            k_past, v_past = cache
            for past, new in ((k_past, k_new), (v_past, v_new)):
                if (not isinstance(past, torch.Tensor) or past.ndim != 4
                        or past.shape[:2] != (B, self.num_heads)
                        or past.size(-1) != self.head_dim
                        or past.device != new.device or past.dtype != new.dtype):
                    raise ValueError("incompatible KV cache")
            if k_past.size(2) != v_past.size(2):
                raise ValueError("cached K and V lengths differ")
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

        work = scores.float() if scores.dtype in (torch.float16, torch.bfloat16) else scores
        attn = F.softmax(work, dim=-1).to(q.dtype)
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
    # 已有前缀，再输入长度 3 的块，检验带历史偏移的因果掩码
    out_chunk, cache9 = attn(x[:, 6:9, :], cache=cache)
    torch.testing.assert_close(out_chunk, full_out[:, 6:9, :], atol=1e-5, rtol=1e-5)
    assert cache9[0].shape == cache9[1].shape == (2, 4, 9, 16)
    # 保留长度 6 的原始缓存，独立校验逐 token 解码
    outs = [out_prefill]
    for t in range(6, 10):
        out_step, cache = attn(x[:, t:t+1, :], cache=cache)
        outs.append(out_step)
    inc_out = torch.cat(outs, dim=1)
    torch.testing.assert_close(full_out, inc_out, atol=1e-5, rtol=1e-5)

verify_consistency()
```

**2. 复杂度分析：**
- 固定批量，考虑标准多头注意力的一层。设模型宽度 d，自回归地从空前缀逐步生成至长度 T。每步无缓存地重算长度 t 的完整前缀时，注意力矩阵乘为 O(t²d)，Q/K/V/O 投影为 O(td²)，求和为 O(T³d + T²d²)。使用缓存后每步只处理新 token，求和为 O(T²d + Td²)。T 较短、d 较大时，投影开销不容忽略。一次性训练前向、已有长提示词及批量增量输入须按各自的查询和键长度另算。
- 示例每步 torch.cat 都会构造新的连续结果，逐 token 生成时额外搬运量合计 O(T²d)。推理服务可预分配缓存并按位置写入，或用分页缓存配合支持分页的注意力内核，避免逐步复制完整历史。单层单样本 KV Cache 显存占用为 $2 \times T \times d_{\text{model}} \times \text{sizeof}(\text{dtype})$。

**加分项：**

- **RoPE 位置编码与 KV Cache 的先后顺序**：在引入 RoPE 的现代 LLM 中，常见做法是先对 `k_new` 施加对应绝对位置 `[S_past, S_total)` 的旋转编码，**再存入 KV Cache**；如果把未旋转的 K 存进缓存，每步 Decode 都要重算整条历史序列的旋转。
- **为什么增量与全量仍可能有微小误差？** 由于 GPU GEMM（cuBLAS）在不同 Batch/M 维度（`S_new=10` vs `S_new=1`）会分发不同的分块算法，浮点加法不满足严格结合律，因此在单元测试中应使用 `torch.allclose(..., atol=1e-5)` 而非 `torch.equal`。

> **⚠️ 雷区：** 切忌在 `S_new > 1` 且 `cache is not None`（如 Chunked Prefill 或投机解码验证）时直接用 `torch.triu(ones(S_new, S_total), diagonal=1)`，因为没有加上 `diagonal=S_past + 1` 的偏移会把合法的历史 Token 也错掩成 `-inf`，导致增量结果与全量前向不一致。

**常见追问**：在 FP16/BF16 推理中，KV Cache 往往成为显存容量的第一瓶颈，KV Cache INT8/FP8 量化（如 Per-Token 或 Per-Channel 量化）具体该如何设计反量化时机？

**核验资料**：[小红书面经原帖1](https://www.xiaohongshu.com/explore/6addd8e70000000024039f22)

---

## 20. 手撕代码：实现 MoE（混合专家）层的核心计算流程，包括 Router 路由打分、Top-K Expert 选择、各 Expert 前向计算与加权结果合并？

> 原题 ID：`q6045`

**高频程度**：★★★

**考察点**：稀疏 MoE 层的 Router 路由打分、Top-K 选择、归一化门控权重与按 Expert 分发聚合的工程实现及负载均衡

**回答框架**：

用通用 Softmax 路由演示 Top-K 分发、专家前向、按索引聚合与辅助损失。单独计算路由和 FFN 开销，比较 Grouped GEMM 和 DeepSeek-V3 的打分与均衡策略。

**参考回答**：

**回答：**

稀疏 MoE（Mixture of Experts）层由一个轻量线性 Router 和 $E$ 个独立 FFN Expert 组成：对每个 Token $x$，Router 输出 $E$ 维 logits 并选出得分最高的 Top-K 个 Expert（典型如 $E=8, K=2$ 或 DeepSeek-V3 的 $E=256, K=8$），仅将 Token 分发给被选中的 Expert 做前向计算，最后按归一化后的门控权重加权聚合输出。

其核心价值是在大幅扩充模型参数容量的同时，让每个 Token 仅经过 E 个等规模路由专家中的 K 个。这个比例只描述专家 FFN 部分，不包含路由、共享专家和通信。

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
        if not 1 <= top_k <= num_experts:
            raise ValueError("expected 1 <= top_k <= num_experts")
        self.num_experts = num_experts
        self.top_k = top_k
        self.router = nn.Linear(d_model, num_experts, bias=False)
        self.experts = nn.ModuleList([ExpertFFN(d_model, d_ff) for _ in range(num_experts)])

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, S, D = x.shape
        if B == 0 or S == 0 or D != self.router.in_features:
            raise ValueError("expected nonempty (B, S, d_model)")
        tokens = x.reshape(-1, D)                          # (T, D), T = B * S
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
            out.index_add_(0, tok_idx, expert_out.to(out.dtype))

        # 3) Switch 风格的负载均衡辅助损失，按全部 Top-K 分配计数: E * sum(f_i * P_i)
        one_hot = F.one_hot(topk_idx, num_classes=self.num_experts).float().mean(dim=1)  # (T, E)
        f_i = one_hot.mean(dim=0)                       # 各专家实际分配比例
        p_i = probs.mean(dim=0)                         # 各专家平均路由概率
        aux_loss = self.num_experts * torch.sum(f_i * p_i)

        return out.view(B, S, D), aux_loss
```

**2. 关键设计与复杂度分析：**
- **计算量**。设 T=B×S、模型宽度 D、专家中间宽度 d_ff。Router 线性打分需 O(TED)，被选专家 FFN 需 O(TKDd_ff)，参数量约为 O(ED + EDd_ff)。相对对所有专家都做一次 FFN，专家计算的理想比例是 K/E。还需计入 Top-K、分发、聚合及通信。此教学代码会按专家反复扫描路由结果，辅助损失还会显式生成形状 [T,K,E] 的 one-hot 张量。
- **负载均衡**。f_i 是专家 i 的分配次数除以 TK，p_i 是全体 token 对该专家的平均路由概率。辅助项鼓励负载分散，训练时通常乘一个调节系数再加到主损失上。离散索引不能直接反传，梯度经概率分支传递。K=1 时选中项单独归一化恒为 1，主损失不能通过这个常数权重训练 Router，需结合训练目标设计门控。
- **工程优化**。单参数 torch.where 等价于 nonzero(..., as_tuple=True)，CUDA 上可能引起主机和设备同步。逐专家小 kernel 还有调度开销。可按专家重排 token、用 Grouped GEMM 处理多组矩阵乘，再按原索引还原。跨卡分配还涉及 All-to-All 的流量与负载均衡。不同路由贡献需累加到同一 token。示例使用 index_add_ 并将源和目标类型对齐，避免混合精度下类型不符。
- **DeepSeek-V3 对照**。上面代码展示通用 Top-K Softmax。DeepSeek-V3 对路由专家用 Sigmoid 产生亲和度，选择时加入按负载调整的专家偏置，实际门控使用未加偏置的选中分数再归一化。偏置负责主要的批级均衡，模型还保留系数为 0.0001 的序列级辅助损失，用于抑制单序列内的极端不均衡。

**常见追问**：在多机多卡 Expert Parallelism（EP）部署 MoE 时，All-to-All 通信为什么容易成为性能瓶颈，DeepSeek-V3 是如何通过 DualPipe 实现通信与计算重叠的？

**核验资料**：[小红书面经原帖1](https://www.xiaohongshu.com/explore/6ad99bac000000002c010b80)

---

## 21. 请手撕实现 RMSNorm（Root Mean Square Layer Normalization）算子？

> 原题 ID：`q6046`

**高频程度**：★★★

**考察点**：解释 RMSNorm 的均方根归一化与缩放，说明混合精度实现和融合时的计算、访存取舍。

**回答框架**：

给出均方根公式与逐特征缩放参数，演示低精度输入下的 FP32 归约、rsqrt 和输出转换，再比较 LayerNorm 的统计量与实际访存条件。

**参考回答**：

**回答：**

RMSNorm（Root Mean Square Layer Normalization）认为 LayerNorm 的核心收益来自**缩放不变性（Re-scaling Invariance）**而非平移不变性（Re-centering），因此彻底省去计算均值 $\mu$ 和减去均值的步骤，直接用特征维的均方根 $\text{RMS}(x) = \sqrt{\frac{1}{H} \sum_{i=1}^H x_i^2 + \epsilon}$ 归一化，并仅保留可学习的缩放参数 $\gamma$（无偏置 $\beta$）。

相比通常的 LayerNorm，它不需要减均值，只需维护平方和统计量。这减少了部分算术和归约状态，是否加速、训练质量如何取决于模型与实现，需要同条件测量。引入正的 eps 后，对正比例缩放的不变性也只是近似的。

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
        if x.ndim < 1 or x.size(-1) != self.weight.numel() or x.size(-1) == 0:
            raise ValueError("expected a nonempty last dimension matching hidden_size")
        # FP16/BF16 升到 FP32，再做平方与归约。FP64 保持原精度
        work = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        mean_sq = work.pow(2).mean(dim=-1, keepdim=True)
        # 使用 rsqrt 一步完成 1/sqrt，舍入误差与性能依后端而定
        x_norm = work * torch.rsqrt(mean_sq + self.eps)
        return (x_norm * self.weight.to(work.dtype)).to(orig_dtype)
```

**2. 复杂度与工程取舍**

- 设 N 为各前缀维度的乘积，H 为特征维度，时间 O(NH)。示例包含 H 个可学习缩放值，带缩放与偏移的 LayerNorm 有 2H 个参数。
- 朴素多趟实现可能为求均值而额外读取输入。但若一行能留在片上，融合后的 LayerNorm 与 RMSNorm 都可做到激活读一次、结果写一次。LayerNorm 可合并均值与方差统计，RMSNorm 主要省去中心化及部分统计运算。与残差加法融合还可减少中间张量往返，具体字节数取决于是否另需写出残差。
- 示例显式使用 `eps=1e-6`。PyTorch 的 `nn.RMSNorm(eps=None)` 按计算类型选择机器精度，FP16、BF16 和 FP32 输入使用 FP32 的 eps，FP64 使用 FP64 的 eps。与官方算子比对时，应显式统一 eps、权重和计算类型。
- 若权重保持 FP32，先把归一化值转回 FP16 后再相乘可能得到 FP32 输出。本例先在工作精度相乘，再统一转回输入类型。

> **⚠️ 雷区：** 切忌在 FP16 下直接 `x.pow(2).mean(-1)`——当激活值中存在 Outlier（如 $|x| > 256$）时，FP16 平方瞬间超过 65504 变成 `inf`，可能使该行的逆均方根变成 0，导致有限输入被压成 0。若输入本身包含无穷，还可能发生 `inf * 0` 产生 NaN；低精度输入可先转 FP32 计算再转回原 dtype。

**常见追问**：在 Pre-Norm Transformer 架构中，如何将上一层的 Residual Add 与下一层的 RMSNorm 融合为一个 FusedAddRMSNorm CUDA/Triton Kernel，它能节省多少 HBM 访存量？

**核验资料**：[小红书面经原帖1](https://www.xiaohongshu.com/explore/6ad6db5a000000002f03a30b)

---

## 22. 如何根据一个 warp 中各活跃线程的共享内存读取地址，计算 bank conflict 的冲突度和额外服务轮数？

> 原题 ID：`q6047`

**高频程度**：★★★

**考察点**：CUDA Shared Memory 32-Bank 映射规则、Broadcast 广播豁免机制及 Warp 访存 Bank Conflict 精确统计实现

**回答框架**：

限定单条 32 位对齐读，对每个 bank 的不同字地址去重，计算最大冲突度并用三个例子验证。

**参考回答**：

先限定模型为一次 warp 内的标量读，最多 32 个活跃 lane，每个读取一个 4 字节对齐的 32 位字。假定有 32 个 bank，连续字依次映射到这些 bank。字节地址 a 对应字编号 a/4 和 bank 编号 (a/4)%32。同一字被多个 lane 读取时可以广播，只计一次。

```cpp
#include <algorithm>
#include <array>
#include <cstdint>
#include <set>
#include <stdexcept>
#include <vector>

struct Stats {
    unsigned max_way;
    unsigned extra_rounds;
};

Stats bank_conflicts(const std::vector<std::uint64_t>& addresses) {
    if (addresses.size() > 32) throw std::invalid_argument("warp size");
    std::array<std::set<std::uint64_t>, 32> words;
    unsigned ways = 0;
    for (auto a : addresses) {
        if (a % 4 != 0) throw std::invalid_argument("alignment");
        auto word = a / 4;
        auto& bank = words[word % 32];
        bank.insert(word);
        ways = std::max(ways, static_cast<unsigned>(bank.size()));
    }
    return {ways, ways ? ways - 1 : 0};
}
```

不同 bank 可并行服务，取各 bank 中不同字的最大个数。空输入返回 0 和 0。32 个 lane 全读地址 0，或依次读 0、4、8 到 124，都是 1 路、无额外轮次。依次读 0、128、256 到 3968，全落在 bank 0 的不同字上，是 32 路冲突，模型下多 31 轮。按 W 个活跃 lane 计，使用有序集合的时间上界为 O(W log W)，空间 O(W)。

额外轮数不能直接换算为多出的时钟周期。若统计所有 bank 的超额字数之和，得到的是另一种口径。同址并发写也不能照搬读广播的正确性结论。

**宽访问的区别**。对于 LDS.64 或 LDS.128，每个 lane 一次读 8 B 或 16 B。以每个服务批次最多覆盖 32 个 4 B bank、32 个 lane 连续读取不同数据为例，总量分别是 256 B 和 512 B，即使无额外冲突也至少需要 2 和 4 个批次。分析时应先看实际指令和硬件如何拆分请求，再在各批次内部检查不同字是否挤到同一 bank。不能把天然拆分的批次都算成冲突，也不能简单将公式中的 4 改成 8 或 16。ldmatrix 还需要考虑线程与矩阵行的地址对应关系，可对照 Nsight Compute 的实际与理想 wavefront 数。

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

- 不调用 `nn.Linear` 手撕全连接层 `SimpleLinear` 的核心要点有三：（1）继承 `nn.Module` 并用 `nn.Parameter` 封装权重 `weight`（形状 `(out_features, in_features)`，与 PyTorch 官方保持一致）与可选偏置 `bias`（形状 `(out_features,)`），使其自动具备 `requires_grad=True` 并被 `model.parameters()` 和 `state_dict()` 追踪；
- （2）按 PyTorch 默认取值设置 **Kaiming Uniform**，偏置采用相应的均匀分布；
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
            fan_in = self.in_features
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
- **为什么权重存成 `(out_features, in_features)` 而不是 `(in_features, out_features)`？** 连续行主序 W 的每一行对应一个输出神经元的全部输入权重。设 X 为 M×K，W 为 N×K，行主序表达式是 Y = X @ W.T。若用传统列主序 cuBLAS GEMM 直接解释同一批连续缓冲区，X_cm 为 K×M，W_cm 为 K×N，输出 Y_cm 为 N×M。此时计算的是 Y_cm = W_cm.T @ X_cm，应先传 W 指针再传 X，分别用 CUBLAS_OP_T 和 CUBLAS_OP_N，m=N、n=M、k=K，lda=K、ldb=K、ldc=N。这个映射只对应上述布局和接口，不能反推 PyTorch 总会调用同一条后端路径。
- **复杂度分析**：设输入形状 `(N, D_in)`，前向 FLOPs 为 $2 N D_{\text{in}} D_{\text{out}}$，带偏置的参数量 $D_{\text{in}} D_{\text{out}} + D_{\text{out}}$。禁用偏置则去掉最后一项。

**加分项：**

- **手写反向传播（`autograd.Function`）要点**：若面试官进一步追问不靠 autograd 手写 backward，给定上游梯度 `grad_out`（形状 `(N, D_out)`）：`grad_x = grad_out @ weight`、`grad_w = grad_out.t() @ x`、`grad_b = grad_out.sum(dim=0)`，注意高维输入需先把前缀维展平为 2D 再做 `grad_w` 累加，偏置梯度也要对所有前缀维求和。
- **初始化范围**：记 $K=\text{fan\_in}>0$。Kaiming Uniform 默认按 Leaky ReLU 计算增益，取 $a=\sqrt 5$ 时，$g=\sqrt{2/(1+a^2)}=1/\sqrt3$。均匀分布半宽为 $\sqrt3\,g/\sqrt K=1/\sqrt K$。偏置直接使用此半宽。这里的 a 是初始化参数，并未给线性层添加激活函数。
- **初始化方差控制**：若输入分量与权重相互独立、零均值且同方差，输出的方差随输入维数和权重方差的乘积增大。按输入维数的平方根缩放初始权重有助于控制这一增长，实际还要看激活函数与网络结构。

> **⚠️ 雷区：** 切忌在 `reset_parameters` 中漏掉 `no_grad` 上下文而直接做原地算术修改（`nn.init.*` 内部已自带 `with torch.no_grad():`，但如果你手写 `self.weight.uniform_(...)` 却没包 `torch.no_grad()`，PyTorch 会直接报错 `a leaf Variable that requires grad is being used in an in-place operation`）；也不要用 `torch.mm` 替代 `torch.matmul`，因为 `torch.mm` 仅支持 2D 张量，遇到 Transformer 的 3D 输入 `(B, S, D)` 会直接报错。

**常见追问**：在 Transformer 中，很多 Linear 层（如 QKV、FFN）为什么习惯设置 bias=False，以及 `torch.addmm` 相比分开算 `matmul + bias` 在性能上有什么优势？

**核验资料**：[小红书面经原帖1](https://www.xiaohongshu.com/explore/6aa38afc000000000b0028ba)

---

## 24. 手撕 PyTorch：请实现 LayerNorm 算子（沿最后一维归一化，含可学习参数 gamma、beta 与数值稳定项 eps），并注意方差计算中 unbiased=False 的处理？

> 原题 ID：`q6049`

**高频程度**：★★★

**考察点**：PyTorch LayerNorm 沿最后一维归一化实现、有偏方差 unbiased=False 的统计定义及 FP32 精度保护

**回答框架**：

对每个末维长度 H 的向量计算均值和以 H 为分母的方差，用 gamma、beta 做仿射变换。说明 correction=0 与 unbiased=False 的对应关系、H=1 的处理及与 BatchNorm 的差别。

**参考回答**：

**回答：**

本题将 `normalized_shape` 设为整数 H，PyTorch 的 `LayerNorm` 对每个长度为 H 的末维向量独立计算均值 $\mu$ 和**总体方差（有偏方差，即 `unbiased=False`，分母为 $H$）** $\sigma^2 = \frac{1}{H} \sum_{i=1}^H (x_i - \mu)^2$，再执行标准化与逐特征可学习仿射变换 $y = \gamma \cdot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta$。

PyTorch 2.0 起，`torch.var` 的参数写作 `correction=0`，等价于题目中的 `unbiased=False`。若使用默认的 `correction=1`，分母变为 H−1，H=1 时方差为 NaN。若 `normalized_shape` 包含多个维度，官方 LayerNorm 实际沿对应的全部末尾维度共同归一化。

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
        if x.ndim < 1 or x.size(-1) != self.normalized_shape or x.size(-1) == 0:
            raise ValueError("expected last dimension H > 0")
        work = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        # PyTorch 2.x 中 correction=0 表示用 H 作分母
        var, mean = torch.var_mean(work, dim=-1, correction=0, keepdim=True)
        x_norm = (work - mean) * torch.rsqrt(var + self.eps)
        out = x_norm * self.gamma.to(work.dtype) + self.beta.to(work.dtype)
        return out.to(x.dtype)
```

**2. 统计定义与边界**

LayerNorm 对当前向量的特征做标准化，所需的是以 H 为分母的二阶中心矩。H=4 时，改用 H−1 会让非零方差乘以 4/3。H=1 时，正确的方差为 0，若 eps 为正则输出为 beta。要将 eps 放在根号内，保证与官方定义一致，并避免方差为 0 时在求导路径中直接计算对零开平方的导数。

设 N 为最后一维之前各维长度的乘积。时间为 O(NH)，本例未融合的中间张量占 O(NH)，参数量为 2H。var_mean 一次返回方差和均值，浮点归约顺序可能让实现与官方结果出现微小差异。

**3. 与 BatchNorm 对比**

- 本题的 LayerNorm 独立处理每个向量。输入为 [B, S, H] 时按每个 token 的 H 个特征求统计量，训练与推理都使用当前向量的统计量，不维护运行均值或方差。
- BatchNorm2d 对 [N, C, H, W] 的每个通道沿 N、H、W 统计。训练时受同一批次其他样本影响，默认更新 running_mean 和 running_var，评估时复用运行统计量。若关闭 track_running_stats，评估时也用批统计量。前者适合逐 token 特征归一化，后者常用于卷积特征图。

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

引入缩放因子 $\frac{1}{\sqrt{d_k}}$ 的根本原因是：假设 $Q, K$ 各维独立同分布且均值为 0、方差为 1，则点积 $q \cdot k = \sum_{i=1}^{d_k} q_i k_i$ 的方差为 $d_k$；当 $d_k$ 较大（如 128）时，点积数值绝对值过大，可能把 Softmax 推入极度饱和的 One-Hot 区域，导致反向传播梯度趋近于 0，除以 $\sqrt{d_k}$ 恰好将点积方差拉回 1。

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

    if d_k == 0 or S_k == 0:
        raise ValueError("expected nonempty key and feature dimensions")
    # 掩码需能广播到分数张量。对 (B,H,Sq,Sk)，批量掩码 (B,Sq,Sk) 应先插入头轴。
    # 1) 缩放点积: (..., S_q, d_k) @ (..., d_k, S_k) -> (..., S_q, S_k)
    # 使用 transpose(-2, -1) 兼容任意前缀维（3D/4D/5D）
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)

    # 2) 本教学函数允许叠加两个掩码；官方 SDPA 的参数契约不同
    # 与 SDPA 的左上对齐一致。若 Q 是 KV 尾部的新块，需改用带偏移的自定义掩码。
    if is_causal:
        causal_mask = torch.ones((S_q, S_k), dtype=torch.bool, device=q.device).tril()
        scores = scores.masked_fill(~causal_mask, float("-inf"))
    if attn_mask is not None:
        if attn_mask.dtype == torch.bool:
            scores = scores.masked_fill(~attn_mask, float("-inf"))
        elif attn_mask.is_floating_point():
            scores = scores + attn_mask  # 加性掩码，仅含有限值或 -inf
        else:
            raise TypeError("expected a boolean or floating point mask")

    # 3) FP32 数值稳定 Softmax，并处理全 -inf 行防 NaN
    # 全遮蔽行没有概率分布。约定权重为零，并在 softmax 前消除未定义的梯度。
    empty = torch.isneginf(scores).all(dim=-1, keepdim=True)
    work = scores.float() if scores.dtype in (torch.float16, torch.bfloat16) else scores
    safe = work.masked_fill(empty, 0.0)
    attn_weights = F.softmax(safe, dim=-1).masked_fill(empty, 0.0).to(q.dtype)
    if dropout_p > 0.0 and training:
        attn_weights = F.dropout(attn_weights, p=dropout_p, training=True)

    # 4) 加权聚合 V: (..., S_q, S_k) @ (..., S_k, d_v) -> (..., S_q, d_v)
    out = torch.matmul(attn_weights, v)
    return out, attn_weights
```

**接口差异**。示例按顺序叠加掩码，返回输出与注意力权重。PyTorch 官方 `F.scaled_dot_product_attention` 文档规定不能同时传入 attn_mask 并设置 is_causal=True。需要两种约束时，先合并成一个可广播的显式掩码并关闭 is_causal。官方函数只返回输出，评估时需显式将 dropout_p 设为 0。

**2. 复杂度分析与显存瓶颈：**
- **时间复杂度**：$O(B H S_q S_k (d_k + d_v))$，固定 B、H，且 d_k 和 d_v 都与 d 同阶、$S_q = S_k = S$ 时为 $O(S^2 d)$。
- **空间复杂度**：标准实现需在 HBM 中显式物化 $S_q \times S_k$ 的 `scores` 和 `attn_weights` 矩阵，这部分空间为 O(B H S_q S_k)，等长时为 $O(B H S^2)$，长序列下可能成为瓶颈。

**加分项：**

- **从标准 SDPA 到 FlashAttention**：FlashAttention 通过对 Q/K/V 分块（Tiling）载入 SRAM，结合 Online Softmax 在片上直接完成 `QK^T -> Softmax -> PV` 融合，不将 $S \times S$ 矩阵写回 HBM，在无需返回完整注意力矩阵且其他维度固定的等长场景下，将相关显存复杂度从 $O(S^2)$ 降至 $O(S)$，且大幅减少 HBM 访存量。
- **先缩放 Q 还是先算点积再缩放？** `q = q * (1.0 / math.sqrt(d_k))` 再算 `q @ k.transpose(-2, -1)` 可把缩放复杂度从 $O(S^2)$ 降到 $O(S d_k)$，且在 FP16 下可降低溢出风险，但不能兜住任意输入。若 Q 是长度 S_k 缓存末尾的 S_q 个位置，因果条件为 `j <= i + S_k - S_q`，此时应传入该布尔掩码并关闭示例中的 `is_causal`。

> **⚠️ 雷区：** 面试手撕时容易用 `k.transpose(1, 2)` 硬编码维度，遇到 4D `(B, H, S, d)` 直接维度错乱，务必用 `k.transpose(-2, -1)`；另外 Mask 必须在 **Softmax 之前**填充 `-inf`（绝不是填充 `0`，因为 $e^0 = 1$ 会分走注意力权重），且 Dropout 必须加在 Softmax 之后的 `attn_weights` 上。

**常见追问**：在 FlashAttention 中，为什么不能直接对每个 K/V 分块独立做标准 Softmax 再拼接结果，Online Softmax 是如何修正历史分块输出的？

**核验资料**：[小红书面经原帖1](https://www.xiaohongshu.com/explore/6aa38afc000000000b0028ba)

---

## 26. 请用 PyTorch 实现 BatchNorm 的训练与评估逻辑，原地更新 running_mean 和 running_var，并说明推理时通常为何使用运行统计量、何时仍用批统计量？

> 原题 ID：`q6051`

**高频程度**：★★★

**考察点**：按通道归约，区分训练归一化和缓冲区更新的方差估计量、评估模式的默认行为和例外。

**回答框架**：

解释通道统计和训练、评估的差异，实现支持 (N,C) 和 (N,C,H,W) 的简化模块，在 no_grad 下原地更新缓冲区，说明有效样本数、卷积折叠与同步批归一化。

**参考回答**：

**回答：**

BatchNorm 对每个特征通道 $C$ 沿 Batch（及 2D 特征图的 $H, W$）维度归一化。**训练模式**下使用当前 Mini-batch 的均值 $\mu_B$ 和有偏方差 $\sigma_B^2$ 做归一化，同时在 `torch.no_grad()` 下用指数移动平均（EMA）原地更新 `running_mean` 与 `running_var`（避免把历史计算图挂进当前步导致显存泄漏）；**默认评估模式**下则冻结并使用累积好的 `running_mean / running_var`。

默认开启 running stats 时，推理使用已积累的统计量以避免同批其他样本影响结果。若明确配置 `track_running_stats=False`，PyTorch 在评估时也使用批统计量。下例实现默认路径。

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
        if x.dim() not in (2, 4):
            raise ValueError("expected (N,C) or (N,C,H,W)")
        if x.size(1) == 0 or x.size(1) != self.gamma.numel():
            raise ValueError("expected positive C matching num_features")
        work = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        reduce_dims = (0,) if x.dim() == 2 else (0, 2, 3)
        view_shape = (1, -1) if x.dim() == 2 else (1, -1, 1, 1)

        if self.training:
            m = x.numel() // x.size(1)
            if m <= 1:
                raise ValueError("training requires more than one value per channel")
            # PyTorch 2.x：correction=0 等价于 unbiased=False
            var_biased, mean = torch.var_mean(work, dim=reduce_dims, correction=0)

            with torch.no_grad():
                # 与 correction=1 相同的分母，仅用于更新运行统计
                var_unbiased = var_biased * (m / (m - 1))
                # 原地更新（detach 避免梯度图追踪与历史计算图显存泄漏）
                self.running_mean.mul_(1.0 - self.momentum).add_(mean.detach(), alpha=self.momentum)
                self.running_var.mul_(1.0 - self.momentum).add_(var_unbiased.detach(), alpha=self.momentum)

            use_mean = mean.view(view_shape)
            use_var = var_biased.view(view_shape)
        else:
            use_mean = self.running_mean.view(view_shape)
            use_var = self.running_var.view(view_shape)

        x_norm = (work - use_mean) * torch.rsqrt(use_var + self.eps)
        return (x_norm * self.gamma.view(view_shape) + self.beta.view(view_shape)).to(x.dtype)
```

**2. 为什么推理阶段通常使用运行统计量？**
- **样本数边界**：对于 (N,C)，N=1 时无法估计无偏方差，训练模式会拒绝该输入。对于 (N,C,H,W)，统计量沿 N、H、W 计算，N=1 且 H×W>1 时仍可计算。若 N×H×W=1，例如 (1,C,1,1)，训练同样会报错。本教学实现也主动拒绝训练时每通道没有值的空批次。使用运行统计量的评估路径允许每个通道只有一个值。
- **破坏预测确定性与独立性**：同一张图片与不同图片拼成 Batch 推理若使用当前批统计量，结果可能随同批样本改变。
- **小 Batch 统计噪声**：推理时 Batch 通常较小或非 i.i.d.（如连续几帧相似视频），当前批统计量可能明显偏离训练期分布，影响输出质量。
- **复杂度分析**：时间复杂度 $O(N C H W)$，参数量 $2C$，缓冲区 $2C$。

**加分项：**

- **推理期 Conv + BN 算子折叠（Folding）**：由于推理时 `running_mean / running_var` 均为常量，BN 退化为纯线性仿射变换，部署编译器（TensorRT / ONNX Runtime）可将 BN 的缩放与偏置直接吸收到前一层卷积核 $W' = \frac{\gamma}{\sqrt{\sigma^2 + \epsilon}} W$ 与 $b' = \frac{\gamma (b - \mu)}{\sqrt{\sigma^2 + \epsilon}} + \beta$ 中，从而省去独立的 BN 运算。
- **多卡小批次下的 SyncBatchNorm**。训练时合并各卡的统计量应按有效元素数加权，直接平均各卡方差还会漏掉局部均值之间的差异。PyTorch 的实现会汇集各卡的均值、逆标准差和计数，再合并成全局统计。数学上也可合并计数、和及平方和，但直接用平方均值减去均值平方，在低精度下可能出现严重相消。

**常见错误**。缓冲区应通过 register_buffer 注册，随模块迁移并保存。计算输出时使用的批均值和方差要保留梯度，更新运行统计时则用 no_grad 和已分离的值。直接把依赖历史图的新表达式赋给缓冲区，或在梯度跟踪开启时用带梯度的统计量更新，都可能意外保留计算图。训练归一化方差以 m 为分母，运行方差更新使用 m−1。

**常见追问**：在部署推理优化中，请推导出将 Conv2d 和 BatchNorm2d 融合为单个等效 Conv2d 的新权重 W_fused 和新偏置 b_fused 的精确数学公式？

**核验资料**：[小红书面经原帖1](https://www.xiaohongshu.com/explore/6aa38afc000000000b0028ba)

---

## 27. 手撕 CUDA 编程：如何使用 CUDA 实现高效向量乘法（含向量化合并访存与点积归约优化）？

> 原题 ID：`q6052`

**高频程度**：★★★

**考察点**：CUDA 向量乘法（逐元素哈达玛积与内积点积）的 float4 向量化合并访存、Grid-Stride Loop 与 Warp Shuffle/Shared Memory 归约优化

**回答框架**：

分别计算逐元素乘与点积的逻辑流量和算术强度，给出对齐时的 float4 路径及标量回退，再说明网格跨步、两级归约、原子开销和测时条件。

**参考回答**：

**回答：** CUDA 向量乘法包括逐元素乘 $c_i = a_i b_i$ 和点积 $s = \sum_i a_i b_i$。按 FP32 估算逻辑流量，逐元素乘每项 1 FLOP、2 读 1 写共 12 B，算术强度为 $1/12 \approx 0.083$ FLOP/B。点积按每项乘加约 2 FLOPs、两次读取共 8 B 计算，忽略块间归约开销约为 $2/8 = 0.25$ FLOP/B。大向量通常受内存带宽限制。

**启动约定**。两段代码使用一维 grid 和 block，示例可用每块 256 线程。点积要求块大小是 32 的正整数倍，且不超过 1024 和设备及该 kernel 的限制。所有线程都到达归约，即使没有分到元素也贡献 0。输入输出为连续且满足 float 自然对齐的有效设备缓冲区，输出不与输入重叠。点积启动前在同一流将 out 的一个 float 清零。N 为 0 时可直接跳过启动，点积结果为零。

**1. CUDA 实现一：float4 向量化逐元素向量乘（含尾部处理）：**
```cuda
#include <cuda_runtime.h>
#include <cstdint>

__global__ void vec_mul_vec4(const float* __restrict__ a,
                             const float* __restrict__ b,
                             float* __restrict__ c, size_t N) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = size_t(gridDim.x) * blockDim.x;
    bool aligned = ((reinterpret_cast<std::uintptr_t>(a) |
                     reinterpret_cast<std::uintptr_t>(b) |
                     reinterpret_cast<std::uintptr_t>(c)) & 15u) == 0;
    size_t n_vec = aligned ? N / 4 : 0;

    const float4* a4 = reinterpret_cast<const float4*>(a);
    const float4* b4 = reinterpret_cast<const float4*>(b);
    float4* c4 = reinterpret_cast<float4*>(c);

    // 主循环：128-bit 合并读写，单条 LDG.E.128 / STG.E.128 吞吐 4 个 float
    for (size_t i = idx; i < n_vec; i += stride) {
        float4 va = a4[i];
        float4 vb = b4[i];
        c4[i] = make_float4(va.x * vb.x, va.y * vb.y, va.z * vb.z, va.w * vb.w);
    }
    // 对齐时仅处理尾部，否则全部按标量处理
    size_t tail_start = n_vec * 4;
    for (size_t i = tail_start + idx; i < N; i += stride) {
        c[i] = a[i] * b[i];
    }
}
```

**2. CUDA 实现二：float4 + Warp Shuffle + Shared Memory 高性能向量点积：**
```cuda
#include <cuda_runtime.h>
#include <cstdint>

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        v += __shfl_down_sync(0xffffffff, v, offset);
    return v;
}

__global__ void vec_dot_vec4(const float* __restrict__ a,
                             const float* __restrict__ b,
                             float* __restrict__ out, size_t N) {
    // 启动约定：一维 grid 和 block，blockDim.x 为 32 的倍数且不超过 1024
    int tid = threadIdx.x;
    size_t idx = size_t(blockIdx.x) * blockDim.x + tid;
    size_t stride = size_t(gridDim.x) * blockDim.x;
    bool aligned = ((reinterpret_cast<std::uintptr_t>(a) |
                     reinterpret_cast<std::uintptr_t>(b)) & 15u) == 0;
    size_t n_vec = aligned ? N / 4 : 0;

    const float4* a4 = reinterpret_cast<const float4*>(a);
    const float4* b4 = reinterpret_cast<const float4*>(b);

    // 1) 线程私有寄存器累加（避免同步，最大化 ILP）
    float sum = 0.0f;
    for (size_t i = idx; i < n_vec; i += stride) {
        float4 va = a4[i];
        float4 vb = b4[i];
        sum += va.x * vb.x + va.y * vb.y + va.z * vb.z + va.w * vb.w;
    }
    size_t tail_start = n_vec * 4;
    for (size_t i = tail_start + idx; i < N; i += stride) {
        sum += a[i] * b[i];
    }

    // 2) Warp 内寄存器归约 -> Shared Memory -> Warp 0 汇总
    sum = warp_reduce_sum(sum);
    __shared__ float smem[32];
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) smem[wid] = sum;
    __syncthreads();

    int num_warps = blockDim.x / 32;
    sum = (tid < num_warps) ? smem[lane] : 0.0f;
    if (wid == 0) {
        sum = warp_reduce_sum(sum);
        // 3) 每个 Block 仅做 1 次全局 atomicAdd，不同 Block 之间仍可能竞争
        if (lane == 0) atomicAdd(out, sum);
    }
}
```

**3. 性能与边界**

- 向量化路径检查所有需要按 float4 访问的指针是否 16 B 对齐。若任一指针不符合，n_vec 为零，标量循环覆盖全部元素。连续线程读取相邻向量有助于合并访问，向量化还可减少指令数量，但不会减少必需的数据字节数。
- 每个 warp 使用全掩码进行 shuffle，要求相关未退出线程用相同掩码执行指令，且读取的源 lane 必须参与。这套固定偏移的归约不能直接处理残缺的 warp。第二级归约中 warp 0 的全部线程参与，无对应结果的 lane 填 0。
- 设总线程数为 P，单线程处理约 O(N/P + 1) 个元素，含每块归约的工作量为 O(N + P)。逐元素乘逻辑流量为 12N 字节，点积读取 8N 字节，另有每块一次的全局原子累加。小向量可能受启动开销限制，块数过多时原子竞争也可能成为瓶颈。用 CUDA 事件测时，以逻辑字节数除以时间计算有效带宽，同时核对缓存命中、DRAM 流量和设备配置，不套用固定峰值比例。
- 不同块的浮点原子加顺序不固定，结果末位可能有差异。若同一配置要求可复现，可先将部分和写入各块专属位置，再按固定归约树合并。

**常见追问**：在点积归约中，如果把 `gridDim.x` 设为 SM 数量的 2~4 倍（配合 Grid-Stride Loop）相比直接按 `(N + blockDim - 1) / blockDim` 启动数万个 Block，在性能和调度开销上有什么区别？

**核验资料**：[小红书面经原帖1](https://www.xiaohongshu.com/explore/6a61dc310000000001002466)

---

## 28. 请使用 CUDA、Triton 或 TileLang 手写实现一个量化矩阵乘（Quantized GEMM）算子？

> 原题 ID：`q6053`

**高频程度**：★★★

**考察点**：量化矩阵乘（W4A16/W8A16 或 W8A8 Quantized GEMM）的 Triton 分块实现：块内反量化、Scale 广播、FP32 累加与 HBM 带宽压缩

**回答框架**：

定义对称分组 W8A16 的权重、缩放表与激活形状，区分对齐块和跨量化组的 K 块。手写 Triton 内核与启动包装，计算含缩放表的逻辑流量，再比较 W8A8 缩放条件和 Split-K 的代价。

**参考回答**：

**回答：** 以对称分组 W8A16 为例，A 是形状 [M, K] 的 FP16 或 BF16 激活，Bq 是 [K, N] 的 INT8 权重，S 是 [ceil(K/G), N] 的浮点缩放表。令 G 为沿 K 维的量化组大小，反量化公式为 `B[k, n] = Bq[k, n] * S[k // G, n]`。权重分块载入后在片上反量化到激活类型，做矩阵乘并用 FP32 累加，避免把完整的反量化权重写回显存。W4A16 还需要先解包 4 位权重，非对称量化需额外处理零点。

**1. Triton 分组 W8A16 实现**

这里假定设备和 Triton 后端支持所选数据类型与分块，张量尺寸和步长乘积不超出索引范围。启动包装函数使用固定的 2 的幂分块。代码中的最小块限制是本实现的约束，实际可用配置还要看后端和设备资源。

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
    tl.static_assert(GROUP_SIZE_K > 0)
    tl.static_assert(BLOCK_M >= 16 and BLOCK_N >= 16 and BLOCK_K >= 16)
    # 2D Grid 映射输出矩阵 C 的 (BLOCK_M, BLOCK_N) 子块
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_q_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    # 采用 FP32 累加以降低舍入误差
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k in range(0, K, BLOCK_K):
        k_mask = (k + offs_k) < K
        # 1) 加载 FP16 或 BF16 激活 A_tile 与 INT8 权重 B_q_tile
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & k_mask[None, :], other=0.0)
        b_q = tl.load(b_ptrs, mask=k_mask[:, None] & (offs_n[None, :] < N), other=0)

        # 2) 量化组与 K 块对齐时按列读取；否则按真实 K 索引取组
        if GROUP_SIZE_K % BLOCK_K == 0:
            group_id = k // GROUP_SIZE_K
            sp = b_scale_ptr + group_id * stride_sk + offs_n * stride_sn
            scales = tl.load(sp, mask=offs_n < N, other=0.0)
            deq = b_q.to(tl.float32) * scales[None, :].to(tl.float32)
        else:
            groups = (k + offs_k) // GROUP_SIZE_K
            sp = b_scale_ptr + groups[:, None] * stride_sk + offs_n[None, :] * stride_sn
            valid = k_mask[:, None] & (offs_n[None, :] < N)
            scales_2d = tl.load(sp, mask=valid, other=0.0)
            deq = b_q.to(tl.float32) * scales_2d.to(tl.float32)

        # 3) 两个乘数使用相同的激活类型，累加器为 FP32
        acc = tl.dot(a, deq.to(a.dtype), acc)

        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))

def w8a16_gemm(a, bq, scales, group_size):
    if type(group_size) is not int or group_size <= 0:
        raise ValueError("group_size must be a positive integer")
    if a.ndim != 2 or bq.ndim != 2 or scales.ndim != 2:
        raise ValueError("expected 2D tensors")
    m, k = a.shape
    n = bq.size(1)
    if min(m, n, k) <= 0 or bq.size(0) != k:
        raise ValueError("incompatible or empty matrices")
    if scales.shape != ((k + group_size - 1) // group_size, n):
        raise ValueError("bad scale shape")
    if not a.is_cuda or a.device != bq.device or a.device != scales.device:
        raise ValueError("expected a common GPU")
    if a.dtype not in (torch.float16, torch.bfloat16) or bq.dtype != torch.int8:
        raise TypeError("expected fp16/bf16 activations and int8 weights")
    if scales.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("expected floating scales")
    with torch.cuda.device(a.device):
        c = torch.empty((m, n), device=a.device, dtype=a.dtype)
        bm, bn, bk = 32, 128, 64
        grid = (triton.cdiv(m, bm), triton.cdiv(n, bn))
        w8a16_gemm_kernel[grid](
            a, bq, scales, c, m, n, k,
            *a.stride(), *bq.stride(), *scales.stride(), *c.stride(),
            GROUP_SIZE_K=group_size, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk,
        )
    return c
```

**2. 正确性与流量估算**

- 当 G 是 BLOCK_K 的整数倍，每块只用一行缩放表。若 G=96、BLOCK_K=64，第二块的 k=64…95 属于第 0 组，而 k=96…127 属于第 1 组。同一块只用起始组会算错，通用分支按每个 k 的组号取值，并屏蔽越界行列。可用不同组的不同缩放值与逐行反量化后的矩阵乘作对照，覆盖 G 小于块宽及尾块不满的情况。
- 设 M=16，N=K=4096，G=128，激活、输出和缩放都按 2 B 计。仅权重的 FP16、INT8、打包 INT4 大小分别是 32、16、8 MiB。A 和 C 各 128 KiB，量化时的缩放表为 256 KiB。假定每份数据仅读写一次，不计零点、填充和临时缓冲，逻辑流量分别为 32.25、16.5、8.5 MiB。若只统计约 2MNK 的矩阵乘 FLOPs，W8A16 和 W4A16 的算术强度约为基线的 1.95 倍和 3.79 倍。重复加载、缓存和反量化成本都会影响实测性能。

**3. 进一步优化**

- W8A8 还量化激活。以支持 INT8 的 NVIDIA 硬件为例，可选用 `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` 这一类指令做 INT32 累加。若对固定输出位置，激活与权重的缩放乘积沿 K 不变，可在输出阶段统一缩放。若随 K 分组变化，应分组处理部分和，再缩放并合并。相对 FP16 或 BF16 的峰值和实测收益取决于具体硬件和实现。
- 上例 M 很小，按 32×128 切输出只有 32 个程序块。在并行度不足时可用 Split-K 将 K 拆分给多个程序块，各自计算部分和，再归约写回。要权衡中间结果读写、原子竞争及舍入顺序的变化。较大的矩阵也可以用分组调度改善 L2 复用。

**常见追问**：在 W4A16（如 AWQ / GPTQ）的高性能 CUDA 实现（如 Marlin Kernel）中，为什么要对权重做离线布局重排（Weight Repacking / Interleaving），不重排会产生什么指令瓶颈？

**核验资料**：[小红书面经原帖1](https://www.xiaohongshu.com/explore/6a50bae7000000000803e7a3)

---

## 29. 如何写一个支持 PyTorch 广播语义和非连续输入的四维 CUDA 逐元素乘法？

> 原题 ID：`q7602`

**高频程度**：★★★

**考察点**：张量形状合法性、零步长广播、输出线性地址反解和非连续视图寻址。

**回答框架**：

1) 从尾部对齐维度。2) 预处理输入步长。3) 输出元素映射到两个输入。4) 检查零长度、转置与广播反向。

**参考回答**：

**约定。** 两个同设备的 FP32 输入，最多四维。较低秩的输入在左边补长度 1，输出新建为连续张量。逐维检查相等或一方为 1，若 a 为 1 就取 b 的长度，否则取 a 的长度。不能直接取最大值，因为长度 0 和 1 的结果是 0。对从 1 广播到其他长度的输入维，把对应元素步长设为 0，其他维保留原始 stride。

下面的指针均指向各视图的第一个元素，元数据按值传入。主机端检查乘积和偏移可表示，输出为空时直接返回。下例的 grid 与 block 都是一维，其他维的大小均为 1。

```cpp
struct Meta { long long n[4], sa[4], sb[4]; };
__global__ void mul4(const float* a, const float* b, float* out, Meta m, long long count) {
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
       i < count; i += (long long)gridDim.x * blockDim.x) {
    long long t = i, ia = 0, ib = 0;
    for (int d = 3; d >= 0; --d) {
      long long x = t % m.n[d];
      t /= m.n[d];
      ia += x * m.sa[d];
      ib += x * m.sb[d];
    }
    out[i] = a[ia] * b[ib];
  }
}
```

测试 [2,1,3,1] 和 [1,4,1,5] 得 [2,4,3,5]，还要覆盖转置、带偏移切片和不兼容尺寸。每个输出只有一个写者。通用路径有整数除模开销，连续且同形的热路径可直接用一维索引。反向对广播维求和，不能向零步长视图直接并发写入。

**符号含义决定形状** 设 A 为 [1,256]、B 为 [256,128]、C 为 [128,256]。若星号表示逐元素乘，A 与 B 的尾维 256 和 128 不相等且都不为 1，第一步就无法广播。若题意是矩阵乘，(A @ B) @ C 产生 [1,128] 再到 [1,256]，共约 131072 FLOP，按一次乘加算两次操作。

可用两个 GEMV 或先计算 128 个中间点积再乘 C。先计算 B @ C 会额外构造 [256,256] 的大中间矩阵。

**常见追问**：若两个输入的尾维都连续，怎样合并相邻维度并判断是否可以安全向量化？

**核验资料**：[GitHub · AIInfraGuide 面试题汇编](https://github.com/caomaolufei/AIInfraGuide/blob/921ce8435c115ff29700e08f6570c5cf1de984b2/docs/interview/AI-Infra-%E7%BB%BC%E5%90%88%E9%9D%A2%E7%BB%8F%E9%A2%98%E5%BA%93-1.md)

---

## 30. 100 万个离散 ID 和权重如何在 GPU 上按 1000 个桶求和？热点严重时如何优化？

> 原题 ID：`q7603`

**高频程度**：★★★

**考察点**：带权直方图、共享内存局部归约、热点原子竞争和浮点顺序误差。

**回答框架**：

1) 写出 CPU 基准和直接原子实现。2) 按 block 私有化。3) 拆解冲突和清零成本。4) 做偏斜与数值测试。

**参考回答**：

设 id[j] 属于 [0,1000)，目标是把每个 w[j] 加入唯一的桶。CPU 参考实现用 1000 个双精度累加器顺序求和。GPU 基线让每个线程执行一次 atomicAdd(&out[id[j]], w[j])，调用前将输出清零。若所有输入落在同一个桶，写操作会在同一地址争用。

**两级合并。** 每个 block 用约 4 KB 共享内存存 1000 个 FP32 局部和，以下内核假定输入范围已验证、输出已清零。下例的 grid 与 block 都是一维，其他维的大小均为 1。

```cpp
__global__ void pool(const int* id, const float* w, int n, float* out) {
  __shared__ float h[1000];
  for (int b = threadIdx.x; b < 1000; b += blockDim.x) h[b] = 0;
  __syncthreads();
  for (long long j = 1LL * blockIdx.x * blockDim.x + threadIdx.x;
       j < n; j += 1LL * blockDim.x * gridDim.x)
    atomicAdd(&h[id[j]], w[j]);
  __syncthreads();
  for (int b = threadIdx.x; b < 1000; b += blockDim.x)
    if (h[b] != 0) atomicAdd(&out[b], h[b]);
}
```

启动 G 个块时最多做 1000G 次全局原子加，但多了清零、同步和共享内存原子操作。均匀数据先测直接版本。极端热点可在 warp 内按相同 ID 分组求和，由组长更新桶。若要求逐位可复现，可让每个桶按固定输入顺序和固定树形归约处理，并固定归约精度。用全同 ID、空桶、均匀和长尾样本对比最大绝对误差和耗时。

**常见追问**：如果类别从 1000 增至一百万，局部直方图放不进共享内存时怎样改成排序加分段归约？

**核验资料**：[GitHub · AIInfraGuide 面试题汇编](https://github.com/caomaolufei/AIInfraGuide/blob/921ce8435c115ff29700e08f6570c5cf1de984b2/docs/interview/AI-Infra-%E7%BB%BC%E5%90%88%E9%9D%A2%E7%BB%8F%E9%A2%98%E5%BA%93-1.md)

---

## 31. 怎样用最小代码模拟分页 KV 注意力与连续批处理？如何验证逻辑位置和物理块映射？

> 原题 ID：`q7609`

**高频程度**：★★★

**考察点**：单步解码的块表寻址、按 token 预算轮转、释放时机和密集基线等价性。

**回答框架**：

1) 固定单层单头的计算约定。2) 用逻辑页映射物理槽。3) 模拟一次调度。4) 验证重排与释放。

**参考回答**：

**简化条件。** 只考虑单层单头、无前缀共享、已完成预填充的请求。物理 K、V 的维度为 [页数, B, d]。table 是请求私有的物理页号序列，n 是含当前 token 的有效长度。调用前已经写完当前 K、V。

```python
import torch

def decode_one(q, K, V, table, n):
    B = K.size(1)
    if n <= 0 or n > len(table) * B:
        raise ValueError("invalid length")
    t = torch.arange(n, device=K.device)
    pages = torch.as_tensor(table, device=K.device, dtype=torch.long)
    if ((pages < 0) | (pages >= K.size(0))).any():
        raise ValueError("invalid physical page")
    p, off = pages[t // B], t % B
    k = K[p, off].float()
    v = V[p, off].float()
    score = (k @ q.float()) / (q.numel() ** 0.5)
    return score.softmax(dim=0) @ v
```

**模拟一次调度。** 保存活跃队列长度 R，本轮最多从队首取 R 个请求，另受 token 预算限制。每条请求只推进一个位置。若旧长度恰好是 B 的倍数，先从空闲池取一页，取不到就排回队尾且不扣预算。写入后执行上面的注意力，再减少预算并更新长度。未结束请求重新入队，结束请求等对应设备工作完成后才能释放页。

下面用同步的 CPU 张量演示一轮。active 是双端队列，每个请求为可变字典，step(r) 提供这一步的 q、k、v 和结束标志。free 是空闲页号列表，初始化时各请求独占恰好够用的页，页号与空闲池不相交。

```python
def run_round(active, free, K, V, budget, step):
    B = K.size(1)
    outputs = {}
    for _ in range(len(active)):
        if budget <= 0:
            break
        r = active.popleft()
        pages, n = r["pages"], r["n"]
        if n % B == 0:
            if not free:
                active.append(r)
                continue
            pages.append(free.pop())
        q, k, v, done = step(r)
        K[pages[n // B], n % B] = k
        V[pages[n // B], n % B] = v
        r["n"] = n + 1
        outputs[r["id"]] = decode_one(q, K, V, pages, n + 1)
        budget -= 1
        if done:
            free.extend(pages)
            pages.clear()
        else:
            active.append(r)
    return outputs
```

若活跃请求全在等新页，停止接单并抢占部分请求，安全释放其页，之后通过卸载恢复或重算继续。超过单请求总页预算的情况要显式拒绝或终止，避免反复抢占。

B=2、table=[3,0]、n=3 时访问 (3,0)、(3,1)、(0,0)，最后一页的第二个槽必须忽略。将物理页随机置换并同步改写块表，输出应与连续张量的参考结果一致。真实融合内核会分块归约，避免上面为验证而显式构造的连续副本。

```python
from collections import deque
K, V = torch.zeros(2, 4, 2, 8)
q, k, v = torch.randn(3, 8)
K[3], V[3] = torch.randn(2, 2, 8)
active = deque([{"id": 7, "pages": [3], "n": 2}])
free = [1, 2, 0]
out = run_round(active, free, K, V, 1, lambda r: (q, k, v, True))
keys = torch.cat([K[3], k[None]])
values = torch.cat([V[3], v[None]])
ref = ((keys @ q) / (8 ** 0.5)).softmax(0) @ values
torch.testing.assert_close(out[7], ref)
assert not active and sorted(free) == [0, 1, 2, 3]
```

**常见追问**：若前缀最后一页未写满且被两个请求共享，如何在追加 token 前落实写时复制？

**核验资料**：[GitHub · 推理面试专题](https://github.com/bojieli/ai-infra-book/blob/3bdcb4fcab73010eeaccf31cc10a8242a895d82e/references/interviews/2026-09-07/jacen-interview-roundup.md)

---
