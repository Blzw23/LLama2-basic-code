<div align="center">

# LLama2 Basic Code Reading

一份从数据形状和源码调用链入手的 LLaMA / LLaMA2 源码学习笔记。

<p>
  <a href="https://blzw23.github.io/LLama2-basic-code/"><strong>在线阅读 GitHub Pages</strong></a>
  ·
  <a href="./notes/llama-source-reading.md">Markdown 笔记</a>
  ·
  <a href="./index.html">网页源码</a>
</p>

<p>
  <img alt="LLaMA2" src="https://img.shields.io/badge/LLaMA2-code%20reading-0f766e?style=for-the-badge">
  <img alt="Focus" src="https://img.shields.io/badge/Focus-shape%20tracing-c2412d?style=for-the-badge">
  <img alt="Pages" src="https://img.shields.io/badge/GitHub%20Pages-ready-a16207?style=for-the-badge">
</p>

</div>

## 这个仓库是什么

这个仓库把一份 LLaMA 源码阅读笔记整理成了适合公开阅读的学习仓库。它不是完整复现 LLaMA2 的工程，而是帮助读者沿着 `modeling_llama.py` 的核心路径理解数据如何流动、形状如何变化、每个模块为什么存在。

适合这些读者：

- 想读懂 Hugging Face Transformers 里 LLaMA 实现的人。
- 对 `batch_size`、`seq_len`、`hidden_size`、`num_heads` 的形状变化容易混的人。
- 想先抓住 RMSNorm、RoPE、Attention、Decoder Layer、LM Head 主线，再深入细节的人。

## 在线阅读

仓库已经准备好 GitHub Pages 工作流。推送到 `main` 后，Actions 会部署根目录里的 `index.html`。

访问地址：

```text
https://blzw23.github.io/LLama2-basic-code/
```

如果第一次打开是 404，去仓库页面执行一次：

1. 打开 `Settings`。
2. 进入 `Pages`。
3. 在 `Build and deployment` 中选择 `Source: GitHub Actions`。
4. 回到 `Actions`，等待 `Deploy GitHub Pages` 变绿。
5. 再打开上面的 Pages 地址。

## 阅读路线

1. 先固定示例形状：`batch_size=4`、`seq_len=30`、`num_attention_heads=8`、`head_dim=64`、`hidden_size=512`。
2. 再追踪主链路：`input_ids -> embedding -> decoder layers -> lm_head -> logits`。
3. 遇到模块时先问两个问题：输入输出 shape 是什么，数值为什么要这样变。
4. 最后回到源码，把每个函数调用点和笔记中的形状对上。

## 模块地图

```mermaid
flowchart LR
  A["input_ids<br/>[batch, seq]"] --> B["Embedding<br/>[batch, seq, hidden]"]
  B --> C["RMSNorm"]
  C --> D["RoPE<br/>position embedding"]
  D --> E["Self Attention<br/>Q / K / V"]
  E --> F["Residual"]
  F --> G["MLP"]
  G --> H["Decoder output<br/>[batch, seq, hidden]"]
  H --> I["LM Head<br/>[batch, seq, vocab]"]
```

## 仓库结构

```text
.
├── index.html                     # GitHub Pages 入口，干净网页阅读版
├── notes/
│   └── llama-source-reading.md    # 可维护的 Markdown 笔记
├── .github/workflows/pages.yml    # 自动部署 GitHub Pages
├── .nojekyll                      # 避免 Jekyll 处理静态文件
└── README.md                      # 项目入口说明
```

## 本地预览

```bash
python3 -m http.server 8000
```

然后打开：

```text
http://localhost:8000/
```

## 内容说明

原始笔记来自本地 Flowus HTML 导出。为了适合公开仓库展示，本仓库没有原封不动提交 Flowus 的 SingleFile 导出，而是抽取正文并重新排版，避免把侧边栏、空间名、无关链接一起发布出去。

建议配合 Transformers 源码阅读：

```text
transformers/models/llama/modeling_llama.py
```
