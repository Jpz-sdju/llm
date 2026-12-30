# 《训着玩》选题 TODO

## 新增题材来源

- **本地推理优化。** 原文用 AMD Strix Halo 和 128 GB 统一内存跑约 98 GB 的 DeepSeek-V4-Flash GGUF。作者在其 ROCm/HIP 配置下把单请求 decode 从 14.70 提到 16.71 tok/s，开启 DSpark 后在不同提示词上测得约 20.9–23.8 tok/s。这篇为第十四、二十三和第二十九到第三十四篇提供案例。重点是先算字节和带宽预算，再用时间线、算子图和计数器定位问题，最后拿完整解码做 A/B。[《LLM 新人的压榨本地 DeepSeek V4 Flash 推理记》](https://blog.cyyself.name/llm-deepseek-v4-flash-optimization-amd-stx/)
- **量化与硬件。** 原文从 Qwen 的量化版本出发，拆到浮点编码、共享 scale、K 维分块、GGUF 的逐张量格式、imatrix 校准、码表解码、硬件指令和 KV 量化。第十六到第二十二篇、第二十六和第二十七篇据此安排实验。文中的 RTX 3090、Strix Halo 和 Arc Pro B70 数据可作为对照线索，5090 的结果用自己的模型、形状和后端实测。[《从 Qwen 3.8 谈谈模型量化与硬件支持》](https://blog.cyyself.name/llm-quant-and-hardware-support/)

## 复现实验的规模

- **CPU 和合成张量。** 用几十个数验证编码、分块、转置和反量化，用小矩阵核对误差。需要测内存时，再扫实际缓存容量两侧的工作集。
- **ToyLLM 和单张 5090。** 用已有训练分支验证前向、反向和模型改动。实机端到端从小 Qwen 开始，例如 0.6B 或 1.7B，量化从同一份高精度权重独立转换。机器、引擎和模型版本固定后，再扫格式、并发和上下文长度。[Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) · [RTX 5090 规格](https://www.nvidia.com/en-gb/geforce/graphics-cards/50-series/rtx-5090/)
- **三层证据。** CPU 参考实现验证机制，GPU 微基准定位成本，小模型端到端实验判断收益。发布时记录权重格式、后端和版本、输入与生成长度、热身和重复次数。同精度优化对照贪心 token 序列与数值误差，量化对照额外报告留出文本 loss 或任务正确率。

## 总路线（第二到第三十九篇）

先训出能复用的 checkpoint，再搭好单请求和并发基线。接着用单卡测出计算、搬运和量化的代价，选几处实际瓶颈做优化。最后用留下的评测方法继续研究模型行为。

### 第二到第八篇 · 建立训练基线

| 篇 | 选题 | 实验和衔接 |
|---|---|---|
| 二 | **《一次 `loss.backward()`，梯度怎么传回去？》** | 从 next-token CE 追到 logits、`lm_head` 和 FFN 残差。用「输入里没出现过的 token，Embedding 也会更新吗？」验证共享参数的两路梯度，最后用 Block hook 日志区分求梯度和 Adam 更新这两个动作。 |
| 三 | **《X 已经 Norm 了，为什么还要做 QK-Norm？》** | 接第一篇的 X-Norm。先放大投影后的 Q，观察 score 和行熵，再用相同初始化和数据顺序做 QK-Norm 开关对照。排除只有一个可见 key 的位置，画 score 分位数和有效 query 的行熵。 |
| 四 | **《`x + f(x)` 我刚讲明白，DeepSeek 怎么把残差改成了多路？》** | 用小张量对比单路直连、无约束混合和加约束的多路混合，画激活与梯度 RMS 随深度的变化。这个实验从前两篇接入 DeepSeek-V4 的残差设计。[mHC 论文](https://arxiv.org/abs/2512.24880) |
| 五 | **《batch 开到 8，我到底改了什么？》** | 固定 8 条样本，对比一次喂 8 条、分 8 次累积后更新一次、逐条更新。前两组按同一总有效目标数归一化，核对梯度与参数差值，再比显存和有效 token 吞吐。 |
| 六 | **《Loss 都快到 0 了，为什么金价新闻会续到佳澜？》** | 沿用第五篇的有效 token 预算，对比少文多轮、多文少轮、整篇和裁剪。按文档留出验证集，用同一组篇首、半句和陌生前缀检查续写。 |
| 七 | **《有一张 150 MiB 的张量，藏在这个小模型里》** | 用 5090 把组 batch、前向、反传和 Adam 分开计时。扫序列长度、micro-batch 和精度，画显存时间线，核对 logits、Attention 和优化器状态各占多少。 |
| 八 | **《把 Qwen 的 15 万词表换成 8K，省下的显存去哪了？》** | 沿着第七篇的 logits 追词表大小。用同一批原文对比词表大小、切分后的长度、截断率、`lm_head` 和整步显存。需要比较模型效果时，再分别训练并用同一份留出原文评估。 |

### 第九到第十三篇 · 从单请求续写到在线服务

| 篇 | 选题 | 实验和衔接 |
|---|---|---|
| 九 | **《每次只续一个 token，为什么我重算了整段？》** | 固定一份 ToyLLM checkpoint。基线是每步重算整段，先只给最后一个位置算 `lm_head`，再加逐层 KV cache。逐项核对贪心续写，量首 token、逐 token 耗时和峰值显存。 |
| 十 | **《一个 token 到底要在显存里留下多少字节？》** | 固定 Q 头数和 head dim，比较 **MHA、GQA、MQA** 的缓存字节与解码耗时。再用同一组投影检查 **MLA** 的展开 K/V 与 latent 缓存两条路径。保留 Qwen3-8B 单条 32K 序列约 4.5 GiB 的 BF16 原始 KV 案例。详见第十篇实验细纲。[Qwen3-8B 配置](https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json) |
| 十一 | **《为什么模型输出一个“龘”，要等两个 token？》** | 短篇。已用本地 Qwen3-0.6B tokenizer 验证，`龘` 对应 `[82912, 246]`，分别解码得到两个 `�`，一起解码得到 `龘`。用这一例画清 token、UTF-8 字节缓冲和客户端可显示的文本，为下一篇的流式返回做准备。[流式解码说明](https://huggingface.co/docs/tokenizers/guides/decoding) |
| 十二 | **《三个请求同时进来，GPU 这一步该跑谁？》** | 把第九篇的续写循环接上等待队列、GPU 调度、解码和流式返回。回放同一批长短请求，对比固定批次和连续批处理，再用 **PagedAttention** 的分页思路跟踪 KV 页的分配和释放。详见第十二篇实验细纲。 |
| 十三 | **《一张 5090，到底能服务多少人？》** | 用 vLLM 支持的小 Qwen 模型，在同一模型和请求分布上扫负载与 token 预算。记录吞吐、排队时间、p95 首 token 延迟和后续出字间隔，按延迟目标找可承载的请求速率。记录引擎实际选中的 attention 后端。在版本和模型形状支持时，可固定其余参数加测 FlashInfer 的 `b12x` 路径。这里回扣第五篇，同一个 batch 在训练和服务里决定的是两种不同的工作量。[vLLM 压测指南](https://docs.vllm.ai/en/stable/benchmarking/cli/) · [vLLM 后端矩阵](https://docs.vllm.ai/en/latest/design/attention_backends/#b12x) |

#### 第十篇实验细纲 · MQA 与 MLA 的缓存账

- **MQA、GQA、MHA。** 在 5090 上固定 8 个 Q 头、head dim 128 和 BF16，分别用 1、2、8 个 KV 头。每 token 每层的原始缓存是 512、1024、4096 字节。先用同一份共享 K/V 与显式复制到各 Q 头的参考实现核对输出，再扫 512、2048、8192 个历史 token。记录真实分配的 KV 字节、峰值显存和单步 decode 延迟，分别标明共享张量和实际展开的张量。 [MQA 论文](https://arxiv.org/abs/1911.02150) · [GQA 论文](https://arxiv.org/abs/2305.13245)
- **MLA。** 用同一份 latent、投影矩阵和共享的 RoPE key 做两条路径。一条预先把 K/V 展开并存起来，一条只缓存 latent 与位置 key，把 key 的展开投影移到 Q 一侧，把 value 的投影移到聚合之后。保留原 softmax 缩放，先用 CPU 高精度核对输出，再上 5090 分开测建缓存和单步 decode。用小维度验证机制，再拿 DeepSeek 的 `rank=512`、RoPE 维度 `64` 算一层 BF16 缓存账，每 token 为 1152 字节。 [DeepSeek-V2 MLA](https://arxiv.org/html/2405.04434v5#S2.SS1)

#### 第十二篇实验细纲 · PagedAttention 的 KV 页表

- 用 CPU 或 ToyLLM 模拟连续预留和分页分配。回放同一组请求到达、追加 token、结束的轨迹，固定每条请求的长度上限和总 KV 槽位预算。扫 16、32、64 token 每页，分别记录有效槽、已分配页、尾页空槽、分配失败与释放后复用，再画请求和物理页的时间线。
- 在 5090 上先做布局校验。打散逻辑页到物理页的映射，保留一个不满的尾页，例如 513 个有效 token 配 16-token 页。按页表 gather 出有效 K/V，和连续布局中的原始 K/V 逐项比对，再核对单步 attention 输出。分页 decode 的 kernel 计时放到第十五篇。 [PagedAttention 论文](https://arxiv.org/abs/2309.06180) · [vLLM 分页布局](https://docs.vllm.ai/en/stable/design/paged_attention/)

### 第十四到第二十三篇 · 给推理做字节账，再拆量化

| 篇 | 选题 | 实验和衔接 |
|---|---|---|
| 十四 | **《只生成一个 token，GPU 到底搬了多少字节？》** | 用同一权重矩阵在 5090 上扫输入列数，把 GEMV 接到小 GEMM。扫 L2 容量两侧的工作集，测持续带宽和计算吞吐，画自己的 Roofline。对小模型分别记录 prefill、单请求和并发 decode，将按张量尺寸估的每 token 字节数与实测指标并排放。 [Nsight Compute 指南](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) |
| 十五 | **《同一个 Attention，为什么 FlashAttention 能省下那张大矩阵？》** | 保留 FA1–FA4 和 5090 prefill 对照，再单独做 **FlashInfer** 的分页 GQA decode。阅读 **FlashMLA** 怎样融合 MLA 相关步骤，用本卡可用的 PyTorch CUDA 和 FlashInfer XQA 路径验证 latent decode。详见第十五篇实验细纲。 |
| 十六 | **《同样 16 位，为什么 FP16 和 BF16 在训练里表现不同？》** | 在 CPU 上用几组大小数画 FP16、BF16、FP8 E4M3/E5M2 和 FP4 E2M1 的可表示区间、档距与舍入。再把一个线性层的权重存储、激活输入和累加精度分开记录，接回第七篇的混合精度实测。 |
| 十七 | **《32 个权重怎样装进 17 字节？》** | 用自造的 32 个数写 CPU 编解码小实验，对比 Q4_0、MXFP4 和 NVFP4 的码值、块 scale 与字节开销。加一个离群值，再扫分组大小，画重建误差、`Wx` 误差和实际 bits per weight。NVFP4 的张量级 scale 单独入账。[OCP MX 规范](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1.0-spec-final-pdf/) · [NVIDIA NVFP4 说明](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/) |
| 十八 | **《矩阵一转置，为什么量化分组也得跟着考虑？》** | 用同一小矩阵比较沿归约维分组、重排已量化数据和换轴后重新量化，核对算子输入的布局与 `Wx` 误差。画出行、K 维分块和 GPU tile 各负责什么，再查实际后端要求的 scale 布局。[cuDNN Scale 布局](https://nvidia.github.io/cudnn-frontend/mxfp8-scale-factor-128x4-layout/) |
| 十九 | **《同样叫 Q4，GGUF 文件里究竟装了什么？》** | 从同一小 Qwen 的高精度权重独立量化，先跑 Q8_0、Q4_0，再加入所选版本支持的 Q4_K_M 和 IQ4_NL。逐张量统计类型、字节与格式开销。固定引擎和 offload，分别报 prefill、decode、峰值显存和留出集困惑度。[llama-quantize](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md) · [llama-bench](https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/README.md) |
| 二十 | **《都是 4-bit，换一份校准语料会改变什么？》** | 固定原始 checkpoint 和目标量化格式，用支持的配置做 imatrix 开关或两份等量校准语料对照。校准样本和评估样本按文档划分。看逐层误差、留出 loss 和固定任务正确率，再试只提高一类张量的精度来量化它的收益与字节代价。[llama-quantize 的 imatrix 和张量配置](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md) |
| 二十一 | **《文件更小，矩阵乘为什么有时更慢？》** | 先在 CPU 用同形状、同字节预算做均匀算术解码和查表解码，再在 5090 上用支持的算子对照 Q4_0、IQ4_NL，以及更低位的 IQ 格式。隔开 unpack、查表、repack 和 fused dot 的成本，同第十九篇端到端结果交叉看。[ggml 块结构](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-common.h) |
| 二十二 | **《5090 支持 FP4，为什么模型还要走解包？》** | 用一张支持 Blackwell 的卡读算子日志或 trace，确认小批 decode 与大批 prefill 的实际权重、激活精度及 kernel。沿用第十七篇 CPU 参考实现，比较 GGUF 解包路径和当前后端能运行的原生 FP4 算子，按实际形状记录。原生路径暂缺时，可以先交付格式、分派和 fallback 的对照。[llama.cpp CUDA 文档](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md) |
| 二十三 | **《同一个模型放显存和放内存，时间差在哪？》** | 用本来就能装进 5090 的小 GGUF，做全 GPU、部分层在 CPU、纯 CPU 对照。先用合成张量测 PCIe 传输，再看端到端 trace，分清 CPU 计算、主机设备传输与 GPU 执行。用这张时间线和原文的 AMD 统一内存案例对照。 |

#### 第十五篇实验细纲 · FA1–FA4 与 5090

| 版本 | 主要变化 |
|---|---|
| FA1 | 分块计算并在线更新 softmax，避免把整张 `QKᵀ` 分数矩阵写回显存。[FA1 论文](https://arxiv.org/abs/2205.14135) |
| FA2 | 重排线程块和 warp 的工作，提高并行度，减少矩阵乘之外的计算与通信。[FA2 论文](https://arxiv.org/abs/2307.08691) |
| FA3 | 以 Hopper 为例讲异步数据搬运和计算流水，以及块级 FP8 路径。[FA3 论文](https://arxiv.org/abs/2407.08608) |
| FA4 | 以 B200 为例看 Blackwell 上的 kernel 流水和 softmax 开销。上游也有 5090 所用的 SM120 路径，实际可用配置以本机测试为准。[FA4 论文](https://arxiv.org/abs/2603.05451) · [SM120 上游支持](https://github.com/Dao-AILab/flash-attention/issues/2307) |

- **先对齐计算。** 用显式 `QKᵀ → causal mask → softmax → PV` 做参考。对比时固定同一组 Q/K/V、头数、head dim、输入精度和因果 mask，关闭 dropout，按输出精度核对误差。
- **再测本机后端。** 从 512、2048、4096 token 的 BF16 prefill 起步，对照显式实现与当前环境能跑通的融合路径。用 profiler 确认实际 kernel，记录 PyTorch、CUDA 和库版本。热身后用同步的 CUDA events 重复计时，记录峰值显存和分数张量实际分配。需要测训练时，把前向和反向分别列出。 [PyTorch 后端选择](https://docs.pytorch.org/docs/stable/generated/torch.nn.attention.sdpa_kernel.html)

##### 5090 上的 decode 后端小实验

- **FlashInfer 的分页 GQA decode。** 复用第十二篇的页表。用 BF16、8 个 Q 头、2 个 KV 头、head dim 128，页长 16，扫 batch 1、4、8 和约 512–4096 的历史长度。用 `BatchDecodeWithPagedKVCacheWrapper` 对比逐请求的密集参考。参考实现先按页表取出当前 query 能看到的有效 K/V，再对这段前缀做一次注意力。分别记录页表与整理数据的开销、`plan()` 时间、热身后 `run()` 的 CUDA event 耗时，以及 KV、页表和 workspace 的字节。 [FlashInfer API](https://docs.flashinfer.ai/api/attention.html#flashinfer.decode.BatchDecodeWithPagedKVCacheWrapper) · [KV 布局说明](https://docs.flashinfer.ai/tutorials/kv_layout.html)
- **FlashMLA 源码与本机 MLA decode。** 读 DeepSeek 上游 FlashMLA 的融合阶段和缓存布局。当前上游 NVIDIA GPU 路径面向 SM100/SM103，5090 是 SM120。5090 的最小实验复用第十篇 PyTorch CUDA 参考，再试 FlashInfer 文档提供的 SM120 XQA MLA decode。用合成分页输入，固定每请求一个 query、latent 维度 512、RoPE 维度 64，按安装版本选受支持的头数、页长和精度。输入同一份压缩 KV 和有效长度，传入相同的 attention scale，在 value 展开前对齐两边的 latent 输出，再测 decode 延迟。 [FlashMLA 上游硬件要求](https://github.com/deepseek-ai/FlashMLA#requirements) · [NVIDIA Compute Capability](https://developer.nvidia.com/cuda/gpus) · [FlashInfer XQA MLA API](https://docs.flashinfer.ai/generated/flashinfer.mla.xqa_batch_decode_with_kv_cache_mla.html)
- FlashInfer Python 包先在有 CUDA 的 Linux 或兼容的 WSL2 环境做最小 shape 验证，记录实际版本、后端和精度。PyTorch CUDA 参考和 CPU 页表实验可以独立完成。 [FlashInfer 安装说明](https://docs.flashinfer.ai/installation.html)

### 第二十四到第三十四篇 · 从上下文设计到算子优化

| 篇 | 选题 | 实验和衔接 |
|---|---|---|
| 二十四 | **《没有 RoPE，我写的模型也知道先后吗？》** | 把当前无显式位置编码的 ToyLLM 与加 RoPE 的版本放在同一训练预算下。用相同 token 集合交换顺序，并分开测训练范围内的顺序判断和更长序列的检索。[无显式位置编码研究](https://aclanthology.org/2022.findings-emnlp.99/) |
| 二十五 | **《长对话里的历史，模型到底存成了什么？》** | 保留全历史和滑动窗口对照，再用 **QSA 选块读取**与 **KDA 固定状态**做两个 CPU/ToyLLM 实验。分别核算主注意力读取量、常驻历史字节和检索准确率。详见本板块的第二十五篇实验细纲。 |
| 二十六 | **《模型都 4-bit 了，长对话怎么还吃光显存？》** | 接第十篇的 KV 字节数和第十九篇的权重文件。先固定 KV 改权重，再固定权重改 KV，扫上下文长度，画常驻开销和随长度增长的显存曲线。在明确支持分离 K/V 类型的 GQA 后端测试 16/16、8/8、8/4、4/4，比较耗时与检索质量。共享缓存的架构按各自的存储形式记账。[vLLM KV cache 量化](https://docs.vllm.ai/en/stable/features/quantization/quantized_kvcache/) |
| 二十七 | **《KV 量化前，为什么要先把向量转一下？》** | 在 CPU 上验证 Q/K 同做归一化 Hadamard 时，量化前的点积保持一致。若变换 V，在 Attention 输出侧做逆变换。再加离群值和低位量化，比较 score、输出误差和检索；最后测多次 RoPE 平移与重新量化时的误差累积。 |
| 二十八 | **《每个 token 只叫两个专家，GPU 为什么还这么忙？》** | 做一个小 MoE，固定 token 数和每 token 的 top-k，只改变路由分布。统计各专家负载、活跃和常驻权重字节、分发、GEMM 与合并耗时。把只走少数专家时的账和第十四篇的 dense 基线放在一起看。[DeepSeek-V3 技术报告](https://arxiv.org/abs/2412.19437) |
| 二十九 | **《算子都很短，GPU 一轮怎么还要等这么久？》** | 对第九篇或 GGUF 小模型抓解码时间线和算子图，区分提交开销、小 kernel、同步与权重读取。在 ToyLLM 比较逐 token `.item()` 与把 token 保留在设备端的版本，固定输出和长度，核对 GPU 时间与总耗时。用 PyTorch Profiler 起步，必要时用 Nsight 看热点。[当前续写代码](model_input.py#L149) · [Nsight Systems 指南](https://docs.nvidia.com/nsight-systems/UserGuide/) |
| 三十 | **《SwiGLU 和多路残差的小算子，哪些能合成一次？》** | 做两组小块。第一组从 `gate/up → clamp → SiLU → 乘法` 开始，第二组从第四篇的残差门控和 view 开始。对照 eager 与当前环境支持的图编译或 fused kernel，固定 dtype、数值容差与输入，比较临时张量、启动次数和稳态耗时。 |
| 三十一 | **《只有 24 行的矩阵，怎么让更多 SM 干活？》** | 用 `[24, 16384]` 级别的合成矩阵做瘦长 GEMV，扫行数、归约维和向量个数。先用 PyTorch 验证按 K 切片再归约的正确性，再在有并行 Split-K 路径的环境量额外归约开销和实际占用。记录它在哪些形状开始划算。[CUTLASS 高效 GEMM 与 Split-K](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html) |
| 三十二 | **《只转一截 RoPE，为什么还搬了一整条向量？》** | 接第二十四和第二十五篇。先比较对同一尾部做旋转的拆分拼接与直接处理尾部，量临时字节和启动次数。再用合成历史窗口做可选的状态池对照，测 gather、softmax、加权合并拆开或融合时的误差和开销。 |
| 三十三 | **《多跑一个模型，为什么有时反而生成得更快？》** | 用第九篇的贪心解码为基线，在能同时放进 5090 的小目标模型与草稿模型上扫候选数。固定提示词、上下文长度和生成长度，核对输出 token，并测代码与普通文本各自的接受率、主模型调用数和总耗时。用第十四篇的 GEMV/GEMM 实验解释验证阶段为何可能摊薄权重读取。[Speculative Decoding 论文](https://proceedings.mlr.press/v202/leviathan23a.html) |
| 三十四 | **《局部算子快了，整个解码为什么还会变慢？》** | 用第十三篇的本机基线做一次优化复盘。选一到两项能接入 ToyLLM 或小 GGUF 后端的改动，固定权重和贪心请求，分别报微基准、时间线和多轮稳态解码。保留失败的 A/B，解释收益消失在哪一层。原文的 AMD 和 DSpark 数字作为案例引用。 |

#### 第二十五篇实验细纲 · 选块读取与固定状态

- **QSA 选块读取。** 在 CPU 用同一组 Q/K/V 对比全历史、滑动窗口和稀疏分块读取。用可见前缀的块摘要做玩具索引，挑 top-k 块，去重后只取块内可见的原始 K/V 做注意力。把已知线索放在不同位置，测检索命中率、索引打分的块数和主注意力实际读入的 token 数，同时单独记录保留原始历史 K/V 的字节数。 [Qwen QSA 架构说明](https://www.alibabacloud.com/blog/qwen-3-8-flash-next-a-new-architecture-towards-ultimate-cost-efficiency_603501)
- **KDA 固定状态。** 用相同的合成 Q/K/V、零初始状态和 delta 写入系数，对比 GDN 式每头一个遗忘率与 KDA 式每个 key 通道一个遗忘率。先把各通道的遗忘率设成相同值，核对两种更新，再让不同通道有不同衰减率，测写入后隔不同距离还能取回多少信息。画随序列长度变化的 `d_k × d_v` 状态字节和逐 token KV 字节。混合架构把循环层与全注意力层的开销分别入账。 [Gated DeltaNet](https://arxiv.org/abs/2412.06464) · [Kimi Delta Attention](https://arxiv.org/abs/2510.26692)
- **对照真实模型。** 用一张图标出 QSA 在原始 K/V 上选块、Qwen3.6 混用循环状态和全注意力、DeepSeek-V4 的 CSA/HCA 压缩历史后再读取。 [Qwen3.6 模型卡](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) · [DeepSeek-V4 注意力实现](https://huggingface.co/docs/transformers/model_doc/deepseek_v4)

### 第三十五到第三十九篇 · 从缓存和词表回到模型行为

| 篇 | 选题 | 实验和衔接 |
|---|---|---|
| 三十五 | **《LLM 说的“记忆”，究竟存在哪儿？》** | 结合第二篇的 embedding 和第九篇的 KV，补一个简化 n-gram 查表，与外部检索一起画数据流图。用训练中重复的短语和每次请求随机分配的暗号做两类测试，追踪答案从哪里来。[Engram 论文](https://arxiv.org/abs/2601.07372) |
| 三十六 | **《给模型的问题也算进 loss，会发生什么？》** | 从第二篇的有效标签和 mask 接到指令微调。同一初始权重、同一批对话，对比全文监督和只在助手回答上算 loss。画出受监督的 token，再测任务正确率与复述输入的频率。[TRL SFT 说明](https://huggingface.co/docs/trl/sft_trainer) |
| 三十七 | **《给模型一样多的 token，做一遍长解还是做四遍短解？》** | 在同一个模型上用匹配的生成 token 预算做 24 点。分别记录第一遍答对、任一候选答对、验证器最终选对的比例，把推理预算和候选选择放到同一次实验里。 |
| 三十八 | **《给模型一张电路框图，它到底看到了多少个 token？》** | 用自制方框图和开源小型视觉语言模型，对照原图、缩放和局部裁剪。测视觉 token 数、首 token 时间和小标签的读取正确率，让文本里的上下文成本延伸到图像输入。[Qwen2.5-VL 技术报告](https://arxiv.org/abs/2502.13923) |
| 三十九 | **《预算卡在同一档，大模型强量化和小模型弱量化谁更合适？》** | 挑同一家族里两种都能放进 5090 的模型，把权重和 KV 一起计入事先定好的显存预算。固定上下文、延迟目标和任务集，用短检索、结构化抽取与可自动验收的推理题，比较正确率、首 token 延迟、decode 吞吐与峰值显存。按任务写选择依据。 |

## 原计划

**方向对。我会把第二篇写成《训着玩（二）：一次 `loss.backward()`，梯度是怎么传回去的？》** 第一篇顺着前向追 `X → Q/K → attention scores`，第二篇就从最后的 loss 倒着追。最好的开场其实已经在第一篇里了：无 Norm 那组第 91 步的 loss 到了 **654**，但按第二篇的平均交叉熵推导，单个 logit 的梯度绝对值最多是 `1/N`。那梯度可能在哪里被放大？顺着这个问题讲，读者很自然就会跟你走到输出层、矩阵乘法和残差。[第一篇《训着玩（一）：为什么一定要 X-Norm?》](https://zhuanlan.zhihu.com/p/2079606741650634095)

我建议把 **QK-Norm 留给第三篇**。当前 ToyLLM 在 Q/K/V 投影前对 `X` 做 RMSNorm，FFN 用的是 `Linear → GELU → Linear`。草稿写到 SiLU 的地方，正好可以换成仓库里真实的 GELU 支路。两张图都值得留，尤其是用颜色对应矩阵维度的那张，它比单摆两个转置公式更容易看懂。[Attention 实现](C:/Users/Jinpeize/Desktop/LLM/toyllm.py:100) · [FFN 实现](C:/Users/Jinpeize/Desktop/LLM/toyllm.py:136)

### 第二篇发之前，我会补这四处

1. **先把 `L`、`N` 和 logits 的形状定死。** `L` 是输入长度，`N` 是实际参与 loss 的目标数。单条无 padding 的 `L=17` 示例里，`N=16`。模型先输出 `[B,L,V]`，代码再错位取 logits 和下一 token，按有效目标求平均。因此文章若只画有效行，梯度矩阵就是 `[N,V]`，正文里写到 `N−1` 的地方要改。[标签错位和 loss 实现](C:/Users/Jinpeize/Desktop/LLM/model_input.py:83)
2. **用一个三分类例子收紧 CE 推导。** 正确项是第三个、预测概率是 `[0.2, 0.2, 0.6]` 时，这行对 logits 的梯度就是 `[0.2, 0.2, −0.4] / N`。你的“分锅”可以保留，点明 `1/N` 是每个目标的平均权重，具体梯度仍由这一行的预测决定。本地的 `zhihu_ce_logits.md` 已经有一版更清楚的推导，可以直接接上。[本地公式稿](C:/Users/Jinpeize/Desktop/LLM/zhihu_ce_logits.md:9)
3. **趁着 `lm_head` 把词表、embedding 和 hidden size 讲透。** 代码中 embedding 和 `lm_head.weight` 共享同一个 `[V,D]` 参数，`D` 就是 hidden size。纸面上右乘的是它的转置，所以写 `Z = H Eᵀ`。给彩色图标上 `H`、`Eᵀ` 和 `Z`，再圈出一个格子讲点积，读者就能从图上看出梯度为什么要沿行或列累加。[权重共享实现](C:/Users/Jinpeize/Desktop/LLM/model_input.py:60)
4. **用残差图和一段真实日志收尾。** 把图两端分别标成 `R` 和 `H`，写清 `H = R + FFN(R)`。反向时，上游梯度一份沿直连回到 `R`，一份经过 FFN，两路在 `R` 相加。然后贴你的 debug 日志：Layer 3 的输入梯度 RMS 是 `0.0000766541`，下一行 Layer 2 的输出梯度 RMS 正好也是这个数。读者可以亲眼看到梯度跨过 Block 边界。最后一句落在代码上，`loss.backward()` 算梯度，`Adam.step()` 更新参数。[本地反传日志](C:/Users/Jinpeize/Desktop/LLM/log/run_20260901_160544.log:19569) · [训练循环](C:/Users/Jinpeize/Desktop/LLM/train.py:212)

### 接下来几篇，我会这样排

| 篇 | 题目 | 用什么实验讲 |
|---|---|---|
| 三 | **《X 已经 Norm 了，为什么还要做 QK-Norm？》** | 先把同一个 `Q` 放大十倍，看 attention 分数和权重怎么变。再固定初始化、数据顺序和训练预算，只切换 QK-Norm。这里有个现成的开场：仓库里的全局 `A.max` 天然等于 1，因为第一个 query 只能看自己。换成后续位置的注意力熵和有效 score 分位数，两组才有得比。[当前日志指标](C:/Users/Jinpeize/Desktop/LLM/train.py:102) · [Qwen3 实现](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3/modeling_qwen3.py) |
| 四 | **《输入里没出现过的 token，Embedding 也会更新吗？》** | 用一次 backward，把共享矩阵收到的两路梯度拆出来。一条来自输入查表，一条来自输出词表打分。挑一个这批输入里没出现的 token，看它那一行从哪条路收到梯度。第二篇讲过的转置，到这篇就有了一个读者能亲手验证的后果。[共享权重代码](C:/Users/Jinpeize/Desktop/LLM/model_input.py:73) |
| 五 | **《Loss 都快到 0 了，为什么金价新闻会续到佳澜？》** | 把 README 里的串台现象做成对照。让少文多轮、多文少轮、整篇和随机 crop 各自吃相近数量的有效训练 token，再用同一组篇首、半句和留出文章来测。把 loss 曲线和几段续写并排放。[项目里的串台记录](C:/Users/Jinpeize/Desktop/LLM/README.md:37) |
| 六 | **《有一张 150 MiB 的张量，藏在这个小模型里》** | 用你的 5090 做一次 profiler。现有 debug 样本是 259 个 token、151,669 个输出类别，单份 FP32 logits 张量就约 **150 MiB**。分别改序列长度和输出词表大小，实测 Attention、`lm_head` 和 CE 各花多少时间与显存。第一篇的 attention 平方项和第二篇的 `[B,L,V]` 在这里会碰到一起。[本地样本尺寸](C:/Users/Jinpeize/Desktop/LLM/log/run_20260901_160544.log:29) · [输出层实现](C:/Users/Jinpeize/Desktop/LLM/model_input.py:73) |

我最推荐保住第一篇的写法：**每篇从一个你自己跑出来的怪现象起笔，最后用一段代码、一张图或一组数字把它讲明白。** 第二篇已经有这个怪现象了，就是 **loss 能到 654，而 CE 给单个 logit 的梯度仍然有界**。拿它开头，比从术语表开讲更像《训着玩》。
