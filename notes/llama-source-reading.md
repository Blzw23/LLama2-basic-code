# LLaMA 源码解读

> 从数据形状和源码调用链入手理解 LLaMA/LLaMA2。本文由本地 Flowus HTML 笔记整理为可维护 Markdown。

## 阅读主线

- 先固定示例形状：`batch_size=4`、`seq_len=30`、`num_attention_heads=8`、`head_dim=64`、`hidden_size=512`。
- 再沿着 `input_ids -> embedding -> RMSNorm -> RoPE -> Attention -> MLP -> lm_head` 追踪。
- 遇到源码时优先确认输入输出 shape，再回头看数学含义。

方法：数据流转-如何运行-断点看数据形状

代码一共1000多行

前置知识

我的例子中都使用的分别是 4 30 8 64 512

batch_size是批量大小，也就是一次处理多少个样本

seq_len是序列长度，也就是每个样本有多少个token

num_attention_heads是注意力头数，也就是每个样本有多少个注意力头

head_dim是每个注意力头的维度，也就是每个注意力头的维度

hidden_size是隐藏层大小，也就是每个token的维度

batch_size 批处理，只是并行处理

一个问题由4句话组成 一句话需要30个token。那么应该是（1，120）也就是seq_len=120

## LLaMA 主体框架

基础层：

LlamaRMSNorm: RMS 归一化层，用于稳定训练过程

LlamaRotaryEmbedding: RoPE 位置编码，提供位置信息

LlamaMLP: 多层感知机，实现前馈网络

LlamaAttention: 多头注意力机制，实现自注意力计算

调用的模型

LlamaPreTrainedModel: 预训练模型基类，提供基础功能

LlamaModel: 基础 LLaMA 模型，包含完整的模型架构

LlamaForCausalLM: 因果语言模型，用于文本生成

LlamaForSequenceClassification: 序列分类模型，用于分类任务

LlamaForQuestionAnswering: 问答模型，用于问答任务

LlamaForTokenClassification: Token 分类模型，用于序列标注

## 模块拆解

LlamaRMSNorm 归一化层

架构

流程： 1. 保存输入数据类型 2. 转换为 float32 进行计算 3. 计算均方根 4. 应用归一化 5. 乘缩放参数 6. 恢复原始数据类型 输入： hidden_states: 输入的隐藏状态，形状为 [batch_size, seq_len, hidden_size] 输出： 归一化后的隐藏状态，形状与输入相同

归一化的过程中为什么使用缩放参数 self.weight？

1.归一化操作会将数据缩放到标准分布（均值为0，方差为1）

2.但这可能过度约束了模型的表达能力 self.weight 让模型过程中学习的缩放因子，恢复表达能力 weight.shape = [hidden_size] （隐藏层参数）

3. 训练开始时 self.weight = [1.0, 1.0, 1.0, 1.0, ...] (全1向量) 4. 最后结束 self.weight =[1.2, 0.8, 1.5, 0.9, ...] (学习到的权重) 这些权重反映了每个维度的重要性，较大的权重表示该维度更重要，需要放大，较小的权重表示该维度不太重要，可以缩小

输入输出形状

假设配置为：

[batch_size ,seq_len,hidden_size]

input_shape = output_shape = hidden_states.shape = [4, 30, 512]

RoPE 位置编码

关键代码解读

数据流向

输入数据 → 频率计算 → 三角函数生成 → 应用到Q/K → 注意力计算

1. 频率计算公式

参数：

inv_freq : 逆频率张量--决定旋转的大小，形状 head_idm/2

```python
# 逆频率计算公式
inv_freq[i] = 1 / (10000^(2i（第i维度！）/head_dim))

# 例如：head_dim=64时
inv_freq.shape = [32]  # 64//2 = 32
```

2. 前向传播

1：维度扩展--为了后续做乘法

```python
# 输入数据形状
x.shape = [batch_size, seq_len, hidden_size]           #[4, 30, 512]
position_ids.shape = [batch_size, seq_len]             # [4, 30]

# 维度扩展
inv_freq_expanded.shape = [batch_size, head_dim//2, 1] # [4, 32, 1]
position_ids_expanded.shape = [batch_size, 1, seq_len] # [4, 1, 30]
```

2：频率计算 --为每个位置生成唯一的旋转频率 --位置

+ 然后复制拼接 head_dim/2 →head_dim

```python
# 矩阵乘法计算旋转频率
#也就是 [32,1] *[30,1]

freqs = (inv_freq_expanded @ position_ids_expanded).transpose(1, 2)
# freqs.shape = [batch_size, head_dim//2, seq_len]  [4, 32, 30]

 #复制并拼接，得到完整的head_dim维度
emb = torch.cat((freqs, freqs), dim=-1)
# emb.shape = [batch_size, head_dim, seq_len]  [4, 64, 30]
```

3：得到最后的正余弦

```python
# 计算余弦和正弦值
cos = emb.cos() * self.attention_scaling
sin = emb.sin() * self.attention_scaling
# cos.shape = sin.shape = [batch_size, head_dim, seq_len]  # [4, 64, 30]
```

3. 位置编码融合到注意力上--开始旋转

```python
# 输入：Q/K张量
q.shape = k.shape = [batch_size, heads, seq_len, head_dim]  # [4, 8, 30, 64]

# 扩展cos/sin维度
cos = cos.unsqueeze(1)  # 在heads维度插入新维度
sin = sin.unsqueeze(1) # [4, 1, 64, 30]

# 应用旋转位置编码
q_embed = (q * cos) + (rotate_half(q) * sin)
k_embed = (k * cos) + (rotate_half(k) * sin)
```

数据流转

1.计算正余弦

计算前最后的输出会-先拓展维度到[4, 1，64, 30]

2.融合到qkv中

## 注意力机制

关键代码解读

输入数据

hidden_states: [batch_size, seq_len, hidden_size]

position_embeddings:（cos,sin) 位置编码

attention_mask: [batch_size, 1, seq_len, seq_len] 注意力掩码

数据流转步骤

1：QKV投影

```python
# 输入: [4, 30, 512]
# 输出: [4, 30, 512]
# 线性mlp映射到不同层

#其实就是输入 乘 weight （512，512）--通过这个区分开qkv
query_states = self.q_proj(hidden_states)  # [4, 30, 512]
key_states = self.k_proj(hidden_states)    # [4, 30, 512]
value_states = self.v_proj(hidden_states)  # [4, 30, 512]
```

步骤2：重塑为多头格式

```python
# view操作: [4, 30, 512] → [4, 30, 8, 64]
# 8 = num_attention_heads, 64 = head_dim
hidden_shape = (4, 30, 8, 64)
query_states = query_states.view(hidden_shape)  # [4, 30, 8, 64]
key_states = key_states.view(hidden_shape)      # [4, 30, 8, 64]
value_states = value_states.view(hidden_shape)  # [4, 30, 8, 64]
```

步骤3：维度转置 -改一改顺序

```python
# transpose(1,2): 交换第1和第2维度
# [4, 30, 8, 64] → [4, 8, 30, 64]
query_states = query_states.transpose(1, 2)  # [4, 8, 30, 64]
key_states = key_states.transpose(1, 2)      # [4, 8, 30, 64]
value_states = value_states.transpose(1, 2)  # [4, 8, 30, 64]
```

步骤4：应用RoPE位置编码

```python
# 对query和key应用旋转位置编码
# 形状不变: [4, 8, 30, 64]，但数值发生变化
query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
```

步骤5：注意力计算（eager_attention_forward）

步骤6：重塑回原始格式（改改顺序合并）

```python
# 转置: [4, 8, 30, 64] → [4, 30, 8, 64]
attn_output = attn_output.transpose(1, 2)
# 重塑: [4, 30, 8, 64] → [4, 30, 512]
attn_output = attn_output.reshape(*input_shape, -1)  # [4, 30, 512]
```

步骤7：输出投影

```python
# 线性变换: [4, 30, 512] → [4, 30, 512]
# 用处 就是用来融合的各个头的语义的
attn_output = self.o_proj(attn_output)
```

## 最终输出

attn_output: [batch_size, seq_len, hidden_size] - 注意力计算结果

数据流转

如何区分开来的qkv？

训练开始时，三个投影层的权重矩阵都是随机初始化的，然后反向调整weight

q_proj.weight # 随机值矩阵 [512, 512]

k_proj.weight # 随机值矩阵 [512, 512] (与q_proj不同)

v_proj.weight # 随机值矩阵 [512, 512] (与q_proj、k_proj都不同)

Mlp

先升维度，再降维度 ，最后一个激活函数 +门控投影层（有点不一样类似lstm可以随便看看）

decoder

流程结构

--其实没什么就是那些一组合

组件构成

```python
class LlamaDecoderLayer:
    # 四个核心组件
    self.input_layernorm = LlamaRMSNorm()      # 输入归一化
    self.self_attn = LlamaAttention()          # 自注意力层
    self.post_attention_layernorm = LlamaRMSNorm()  # 注意力后归一化
    self.mlp = LlamaMLP()                      # 前馈网络层
```

数据流路径

```python
输入→ 输入归一化 → 自注意力 → 残差连接 → 注意力后归一化 →MLP → 残差连接 → 输出
```

层流程

```python
def forward(self, x):
    # 步骤1: 输入归一化
    x_norm1 = input_layernorm(x)

    # 步骤2: 自注意力
    attn_output = self_attn(x_norm1)

    # 步骤3: 第一个残差连接
    x_after_attn = x + attn_output

    # 步骤4: 注意力后归一化
    x_norm2 = post_attention_layernorm(x_after_attn)

    # 步骤5: MLP
    mlp_output = mlp(x_norm2)

    # 步骤6: 第二个残差连接
    final_output = x_after_attn + mlp_output

    return final_output
```

代码细节

步骤1：输入处理和归一化

```python
# 输入: hidden_states [batch_size, seq_len, hidden_size]
residual = hidden_states  # 保存残差连接
hidden_states = self.input_layernorm(hidden_states)  # RMSNorm归一化

# 数据形状: [4, 30, 512] → [4, 30, 512] (形状不变，数值归一化)
```

步骤2：自注意力计算

```python
# 自注意力层处理
hidden_states, self_attn_weights = self.self_attn(
    hidden_states=hidden_states,
    attention_mask=attention_mask,
    position_ids=position_ids,
    past_key_value=past_key_value,
    output_attentions=output_attentions,
    use_cache=use_cache,
    cache_position=cache_position,
    position_embeddings=position_embeddings,
    **kwargs,
)

# 数据形状: [4, 30, 512] → [4, 30, 512]
# 内部包含QKV投影、多头注意力、输出投影等复杂过程
```

步骤3：第一个残差连接

```python
hidden_states = residual + hidden_states  # 残差连接

# 数学公式: output = attention_output + input
# 作用: 缓解梯度消失，保持信息流动
```

步骤4：注意力后归一化

```python
residual = hidden_states  # 保存新的残差连接
hidden_states = self.post_attention_layernorm(hidden_states)  # RMSNorm归一化

# 数据形状: [4, 30, 512] → [4, 30, 512] (形状不变，数值归一化)
```

步骤5：前馈网络计算

```python
hidden_states = self.mlp(hidden_states)  # 门控前馈网络

# 内部过程:
# 1. gate_proj: [4,30,512] → [4,30,2048]
# 2. up_proj: [4,30,512] → [4,30,2048]
# 3. 门控乘法: act_fn(gate) * up
# 4. down_proj: [4,30,2048] → [4,30,512]
```

步骤6：第二个残差连接

```python
hidden_states = residual + hidden_states  # 残差连接

# 数学公式: final_output = mlp_output + attention_output
# 作用: 再次缓解梯度消失，保持信息流动3. 完整的数据形状变化
```

```python
# 两个归一化层的位置：
# input_layernorm: 在自注意力之前
# post_attention_layernorm: 在MLP之前

# 这种设计：
# 1. 稳定训练过程
# 2. 加速收敛
# 3. 提高模型稳定性
# 自注意力层: 处理位置间的关系
# - 捕获长距离依赖
# - 学习上下文信息
# - 处理序列结构

# MLP层: 处理位置内的信息
# - 词汇语义处理
# - 特征提取
# - 非线性变换
```

数据流转 -就没变

两个残差+两个归一化

残差连接1: attention_output + input

残差连接2: mlp_output + attention_output

归一化1：input_layernorm: 在自注意力之前

归一化2：post_attention_layernorm: 在MLP之前

## 标准model

结构

核心组件

```python
class LlamaModel:
    self.embed_tokens = nn.Embedding()           # 词嵌入层
    self.layers = nn.ModuleList()                # 解码器层堆叠
    self.norm = LlamaRMSNorm()                   # 最终归一化层
    self.rotary_emb = LlamaRotaryEmbedding()     # RoPE位置编码
    self.gradient_checkpointing = False          # 梯度检查点
```

数据流

```python
输入 → 词嵌入 → 位置编码 → 解码器层堆叠 → 最终归一化 → 输出
```

一步一步看

步骤1：输入处理和词嵌入

```python
# 输入: input_ids [batch_size, seq_len]
# 例如: [4, 30] - 4个样本，每个30个token

# 词嵌入转换
if inputs_embeds is None:
    inputs_embeds = self.embed_tokens(input_ids)

# 数据形状变化: [4, 30] → [4, 30, 512]
# 每个token从整数ID转换为512维向量
```

步骤2：缓存和位置计算

```python
# 初始化缓存（用于加速推理）
if use_cache and past_key_values is None:
    past_key_values = DynamicCache()

# 计算位置信息
if cache_position is None:
    past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
    cache_position = torch.arange(
        past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
    )

# 计算position_ids
if position_ids is None:
    position_ids = cache_position.unsqueeze(0)
```

步骤3：生成因果掩码 -mask

```python
# 生成因果掩码，防止信息泄露
causal_mask = self._update_causal_mask(
    attention_mask, inputs_embeds, cache_position, past_key_values, output_attentions
)

# 掩码形状: [batch_size, 1, seq_len, seq_len]
# 作用：确保每个token只能关注自己及之前的token
```

步骤4：生成位置编码

```python
# 创建RoPE位置编码
position_embeddings = self.rotary_emb(hidden_states, position_ids)

# 返回: (cos, sin) 位置编码
# 供所有解码器层共享使用
```

步骤5：decoder层堆叠 -别管 就是堆

```python
# 逐层前向传播
for decoder_layer in self.layers[: self.config.num_hidden_layers]:
    if output_hidden_states:
        all_hidden_states += (hidden_states,)

    layer_outputs = decoder_layer(
        hidden_states,
        attention_mask=causal_mask,
        position_ids=position_ids,
        past_key_value=past_key_values,
        output_attentions=output_attentions,
        use_cache=use_cache,
        cache_position=cache_position,
        position_embeddings=position_embeddings,
        **flash_attn_kwargs,
    )

    hidden_states = layer_outputs[0]

    if output_attentions:
        all_self_attns += (layer_outputs[1],)
```

步骤6：最终归一化输出

```python
# 最后一层归一化
hidden_states = self.norm(hidden_states)

# 数据形状: [4, 30, 512] → [4, 30, 512]
# 对最终输出进行RMSNorm归一化
```

输入输出

输入：问题文字

```python
return BaseModelOutputWithPast(
    last_hidden_state=hidden_states,      # 最终隐藏状态
    past_key_values=past_key_values,      # KV缓存
    hidden_states=all_hidden_states,      # 所有层隐藏状态
    attentions=all_self_attns,            # 注意力权重
)
# 根据参数决定是否输出：
# output_hidden_states: 所有层的隐藏状态
# output_attentions: 所有层的注意力权重
# use_cache: KV缓存
```

数据流转

可以留意的

```python
@auto_docstring
class LlamaModel(LlamaPreTrainedModel):
    """
    LLaMA 基础模型实现
    功能：实现完整的 LLaMA 模型架构，包含词嵌入层、多层解码器和输出层
    特点：
        1. 支持动态序列长度
        2. 使用 RoPE 位置编码
        3. 支持梯度检查点
        4. 可配置的模型大小

    参数：
        config: 模型配置对象，包含模型结构参数
    """
    # 构造函数：初始化模型结构和各层
    def __init__(self, config: LlamaConfig):
        super().__init__(config)
        # padding token 的索引，用于处理填充
        self.padding_idx = config.pad_token_id
        # 词表大小
        self.vocab_size = config.vocab_size

        # 词嵌入层：将输入的 token id 映射为向量表示
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        # 解码器层列表：包含多个 LlamaDecoderLayer 层，堆叠形成深层网络
        self.layers = nn.ModuleList(
            [LlamaDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        # 输出归一化层：对最终输出做 RMSNorm 归一化
        self.norm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        # 位置编码层：RoPE 旋转位置编码，为注意力机制提供位置信息
        self.rotary_emb = LlamaRotaryEmbedding(config=config)
        # 是否启用梯度检查点（节省显存）
        self.gradient_checkpointing = False

        # 初始化权重并做后处理
        self.post_init()

    # 获取词嵌入层
    def get_input_embeddings(self):
        return self.embed_tokens

    # 设置词嵌入层
    def set_input_embeddings(self, value):
        self.embed_tokens = value

    # 前向传播函数：实现模型的主推理逻辑
    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **flash_attn_kwargs: Unpack[FlashAttentionKwargs],


# 前向传播函数的主要流程:
# 输入参数 → 参数验证 → 默认值设置 → 输入处理 → 缓存初始化 → 位置计算
#
# 主要步骤包括:
# 1. 验证 input_ids 或 inputs_embeds 只能二选一
# 2. 设置 output_attentions, output_hidden_states, use_cache
# 3. 检查梯度检查点与缓存的兼容性
# 4. 验证 past_key_values 类型
# 5. 将 input_ids 转换为 inputs_embeds
# 6. 初始化 DynamicCache (如果需要)
# 7. 计算 cache_position 和 position_ids
#
# 完成以上步骤后,准备进入模型的主要计算阶段

    ) -> BaseModelOutputWithPast:
        # 判断是否输出注意力权重和隐藏状态
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        use_cache = use_cache if use_cache is not None else self.config.use_cache

        # 输入校验：只能二选一 input_ids 或 inputs_embeds
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        # 梯度检查点与缓存不能同时开启
        if self.gradient_checkpointing and self.training and use_cache:
            logger.warning_once(
                "`use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`."
            )
            use_cache = False

        # 检查 past_key_values 类型 确保缓存对象类型正确
        if not isinstance(past_key_values, (type(None), Cache)):
            raise ValueError("The `past_key_values` should be either a `Cache` object or `None`.")

        # 获取输入嵌入
        # 如果用户提供的是 input_ids，通过词嵌入层转换为 inputs_embeds
        # 形状变化：[batch_size, seq_len] → [batch_size, seq_len, hidden_size]
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        # 初始化缓存
        if use_cache and past_key_values is None:
            past_key_values = DynamicCache()


        # 计算 cache_position
        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = torch.arange(
                past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
            )
        # 作用： 计算当前序列在缓存中的位置
        # past_seen_tokens: 之前已经处理过的token数量
        # cache_position: 当前序列中每个token的绝对位置
        # 例如：如果之前处理了10个token，当前序列有5个token，则位置为 [10, 11, 12, 13, 14]


        # 计算 position_ids
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)







        # 生成因果掩码（causal mask），用于自回归生成
        causal_mask = self._update_causal_mask(
            attention_mask, inputs_embeds, cache_position, past_key_values, output_attentions
        )

        hidden_states = inputs_embeds

        # 创建共享的旋转位置编码（cos, sin），供所有解码器层使用
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        # decoder layers
        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None

        # 逐层前向传播
        for decoder_layer in self.layers[: self.config.num_hidden_layers]:
            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            layer_outputs = decoder_layer(
                hidden_states,
                attention_mask=causal_mask,
                position_ids=position_ids,
                past_key_value=past_key_values,
                output_attentions=output_attentions,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                **flash_attn_kwargs,
            )

            hidden_states = layer_outputs[0]

            if output_attentions:
                all_self_attns += (layer_outputs[1],)

        # 最后一层归一化
        hidden_states = self.norm(hidden_states)

        # 如果需要，收集所有隐藏状态
        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        # 返回模型输出，包括最后隐藏状态、缓存、所有隐藏状态和注意力权重
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values if use_cache else None,
            hidden_states=all_hidden_states,
            attentions=all_self_attns,
        )
    # 因为要适应的不同的方法 所以很长
    # 用来生成以过掩码的
    # 更新因果掩码：根据不同注意力实现方式生成合适的掩码
    def _update_causal_mask(
        self,
        attention_mask: Union[torch.Tensor, "BlockMask"],
        input_tensor: torch.Tensor,
        cache_position: torch.Tensor,
        past_key_values: Cache,
        output_attentions: bool = False,
    ):
        """
        生成或更新因果掩码（causal mask），用于控制注意力机制中每个token只能关注自己及之前的token，防止信息泄露。
        根据不同的注意力实现方式（如flash_attention_2、flex_attention、sdpa等）生成不同格式的掩码。
        支持静态缓存、动态缓存、左填充等多种场景。
        """
        # flash_attention_2实现：如果attention_mask存在且有0，直接返回，否则返回None（不需要掩码）
        if self.config._attn_implementation == "flash_attention_2":
            if attention_mask is not None and (attention_mask == 0.0).any():
                # 有padding，直接返回mask
                return attention_mask
            return None  # 不需要mask
        # flex_attention实现：如果mask是Tensor，转换为BlockMask
        if self.config._attn_implementation == "flex_attention":
            if isinstance(attention_mask, torch.Tensor):
                attention_mask = make_flex_block_causal_mask(attention_mask)
            return attention_mask

        # SDPA实现：部分情况下依赖is_causal参数，不需要mask
        past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
        using_compilable_cache = past_key_values.is_compileable if past_key_values is not None else False

        # output_attentions为True时，强制使用eager实现
        if self.config._attn_implementation == "sdpa" and not using_compilable_cache and not output_attentions:
            if AttentionMaskConverter._ignore_causal_mask_sdpa(
                attention_mask,
                inputs_embeds=input_tensor,
                past_key_values_length=past_seen_tokens,
                is_training=self.training,
            ):
                return None

        # 计算掩码的dtype和目标长度
        dtype = input_tensor.dtype
        sequence_length = input_tensor.shape[1]
        if using_compilable_cache:
            target_length = past_key_values.get_max_cache_shape()
        else:
            target_length = (
                attention_mask.shape[-1]
                if isinstance(attention_mask, torch.Tensor)
                else past_seen_tokens + sequence_length + 1
            )

        # 如果attention_mask是4D，直接返回（已是最终格式）
        if attention_mask is not None and attention_mask.dim() == 4:
            causal_mask = attention_mask
        else:
            # 生成下三角掩码，防止信息泄露
            min_dtype = torch.finfo(dtype).min
            causal_mask = torch.full(
                (sequence_length, target_length), fill_value=min_dtype, dtype=dtype, device=cache_position.device
            )
            if sequence_length != 1:
                # 只保留下三角（允许关注自己及之前的token）
                causal_mask = torch.triu(causal_mask, diagonal=1)
            # 静态缓存场景下，掩码右侧多余部分填充
            causal_mask *= torch.arange(target_length, device=cache_position.device) > cache_position.reshape(-1, 1)
            # 扩展为(batch, 1, query, key)格式
            causal_mask = causal_mask[None, None, :, :].expand(input_tensor.shape[0], 1, -1, -1)
            if attention_mask is not None:
                # 处理padding，填充部分也设为最小值
                causal_mask = causal_mask.clone()  # 拷贝到连续内存
                mask_length = attention_mask.shape[-1]
                padding_mask = causal_mask[:, :, :, :mask_length] + attention_mask[:, None, None, :].to(
                    causal_mask.device
                )
                padding_mask = padding_mask == 0
                causal_mask[:, :, :, :mask_length] = causal_mask[:, :, :, :mask_length].masked_fill(
                    padding_mask, min_dtype
                )

        # SDPA在部分设备上需特殊处理左填充
        if (
            self.config._attn_implementation == "sdpa"
            and attention_mask is not None
            and attention_mask.device.type in ["cuda", "xpu", "npu"]
            and not output_attentions
        ):
            # 对全为padding的行，允许关注所有token，防止内存高效实现出错
            min_dtype = torch.finfo(dtype).min
            causal_mask = AttentionMaskConverter._unmask_unattended(causal_mask, min_dtype)

        return causal_mask
```

## 下游任务（因果推断为例）

--就是问你是谁，模型回答超人

就是再最后的输出+一个语言模型头

语言模型头是连接隐藏状态和词汇表的桥梁，将模型的内部表示转换为词汇表上的概率分布。

logits = self.lm_head(hidden_states[:, slice_indices, :])

# 输出：logits.shape = [batch_size, seq_len, vocab_size]

从[4, 30, 512] → [4, 30, 32000]，32000是词表大小

## 整体数据流转

整体数据流转-（粗糙不用看）

iput_ids 是整数索引，表示某个词/子词在词表中的编号。嵌入向量（embedding）是根据这些编号，从词嵌入矩阵中查出来的高维向量表示

输入：

texts = [ "I love transformers.", "The LLaMA model is powerful.", "Tokenization turns text into numbers.", "Position embeddings are crucial." ]

输出：

input_ids.shape （4，30）

一句话（样本）用30个token，一个数字代表一个token的embdding

和时序一样长的截断（简单理解），短的padding

隐藏层

（4，30） →拓展成 （4，30，512）

然后：

阶段

输入形状

输出形状

说明

词嵌入

[4, 30]

[4, 30, 512]

token ID → 向量表示

注意力投影

[4, 30, 512]

[4, 8, 30, 64]

多头注意力变换

注意力计算

[4, 8, 30, 64]

[4, 8, 30, 64]

自注意力机制

输出投影

[4, 8, 30, 64]

[4, 30, 512]

合并多头输出

最终输出

[4, 30, 512]

[4, 30, 32000]

词汇表大小

值得进一步稍微深入了解一下前沿的--一会看看

位置编码

怎么外推 ？

为什么不能无限长度

超出长度怎么办？

怎么提高长度？

哪些改进--最新的？

注意力机制 GQA，MQA --qkv头数不同
