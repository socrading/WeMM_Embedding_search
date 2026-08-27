# 🖼️ WeMM-Embedding Local Image Search

> 基于腾讯开源 [WeMM-Embedding](https://github.com/Tencent/WeMM-Embedding) 多模态向量的本地图片语义检索工具
> 一个 Streamlit GUI，支持文本搜图 + 图片反搜图，**完全离线运行**，数据不出本机。

[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![CUDA](https://img.shields.io/badge/CUDA-12.1-green.svg)](https://developer.nvidia.com/cuda-zone)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![WeMM](https://img.shields.io/badge/powered%20by-WeMM--Embedding-orange.svg)](https://github.com/Tencent/WeMM-Embedding)

[English](#) | [中文](#)

---

## ✨ 特性

- 🎯 **零代码交互**：双击 `start.bat` → 自动装环境、下载模型、启动浏览器
- 🔍 **文本搜图**：输入"海边 sunset"、"美女"等中文/英文 query
- 🖼️ **图片反搜图**：上传一张图，自动找本地库中最相似的 N 张
- ⚡ **GPU 加速**：9B 模型在 RTX 4090 上 1-2 秒/张
- 💾 **CPU 向量库**：百万级向量 CPU 检索 < 50ms
- 🔄 **增量索引**：每天点一次可推进一批，万级图库分批建完
- 📂 **大文件夹支持**：只索引选中的文件类型，跳过超大/损坏图
- 🪦 **行号严格对齐**：删除/修改文件后索引仍然正确

## 📸 预览

> _界面截图占位 —— 实际使用 Streamlit 启动后展示_ 
<!-- 实际部署后可替换为截图 ![screenshot](docs/screenshot.png) -->

## 🚀 快速开始（30 秒）

### 系统要求

- **操作系统**: Windows 10/11（其他系统需手动调整 `start.bat`）
- **Python**: 3.10+
- **GPU**（推荐）: NVIDIA 16GB+ 显存（2B/4B 可行，9B 需要 24GB）
- **磁盘**: ~25GB（模型 18GB + 虚拟环境 + 索引）
- **可选**: 国内用户建议设置清华 pip 镜像 / HF 镜像

### 安装

```powershell
git clone https://github.com/socrading/WeMM_Embedding_search.git
cd WeMM-Embedding-Search

# 双击 start.bat，脚本会自动：
#  1. 检查 Python
#  2. 创建 .venv 虚拟环境
#  3. 从 PyTorch 官方源安装 GPU 版（cu121，cu121 才会用 GPU！）
#  4. 用清华镜像安装其他依赖
#  5. 下载 WeMM-Embedding-9B 模型（首次约 18GB）
#  6. 启动 Streamlit → 自动打开 http://localhost:8501
```

### 国内加速（强烈推荐）

启动 `start.bat` 之前设置环境变量：

```powershell
setx HF_ENDPOINT https://hf-mirror.com
```

模型下载会快几倍。

## 📖 使用流程

### 1️⃣ 加载模型

左侧栏选择模型（默认 **WeMM-Embedding-9B**，也可选 2B/4B），点 **[🔄 加载模型]**
- 首次启动会从 HuggingFace 下载（建议用 HF 镜像）
- 加载后会预热文本编码（避免首次搜索 3+ 分钟卡顿）

### 2️⃣ 构建索引

左侧栏填写图片文件夹路径（如 `D:\Photos`），点 **[🔄 构建 / 更新索引]**

- 一次最多处理 N 张（默认 100），可分批进行
- 索引**保存到本地**，下次启动无需重算
- 基于 `(path, mtime, size)` 增量更新，已索引的图跳过

### 3️⃣ 搜索

#### 文本搜索

输入 query（如 `海边 sunset` 或 `美女`），点 **[🔍 搜索]**
- 支持中英文
- 默认显示前 24 张，可翻页浏览所有匹配
- 每张图下有 [🖼 打开] / [📂 文件夹] 按钮

#### 图片反搜图

切换到 [🖼 图片搜索] tab，上传一张图片，点 **[🔍 反向搜索]**
- 自动找本地库中最相似的图
- 上传图不保存到本地，临时存于 `data/_tmp_uploads/`

### 4️⃣ 释放显存

左侧栏点 **[🗑 释放]** 卸载模型、清空 GPU 缓存。下次需要再点 [🔄 加载模型]。

## 🏗️ 架构

```
[图片文件夹]  →  walk_folder (维度缓存)  →  [候选列表]
                     ↓
        _encode_with_timeout (单图 60s 超时)
                     ↓
            PIL.thumbnail 缩放到 ≤ 1024px  (用户可配)
                     ↓
        model.encode → CPU/NumPy 向量矩阵
                     ↓
        save_index (data/*.pt + *.json)
                     ↓
[用户 query]  →  search_topk  →  np.dot (CPU)
                     ↓
              分页显示 (每页 12/24/48/96)
```

详细架构与模块关系见 [README_DEV.md](README_DEV.md)。

## ⚙️ 关键设计决策

| 决策 | 原因 |
|---|---|
| **PyTorch 必须从 `pytorch.org/whl/cu121` 安装** | PyPI 上只有 CPU 版，必须用官方源才能用 GPU |
| **向量库常驻 CPU/NumPy** | 1 万张 × 4096 维 ≈ 160MB RAM；GPU 显存只给 9B 模型推理（约 18GB） |
| **索引行号严格对齐** | 新增末尾追加 / 修改原地覆盖 / 删除墓碑化，保证 CSV 导出持久有效 |
| **每张图 PIL.thumbnail 缩放** | 限制单图最大内存占用，从源头避免大图卡死 |
| **每张图 `gc.collect + empty_cache`** | 防止 Qwen2-VL 多模态缓存累积导致内存泄漏 |
| **搜索结果 session_state 缓存** | 翻页/切换每页数量不重跑搜索（CPU 检索本就快，存起来体验更顺） |

## 📊 性能基准（RTX 4090 24G）

| 操作 | 9B bf16 | 4B bf16 |
|---|---|---|
| 模型加载（含 warmup） | ~90-180s | ~50-80s |
| 单图编码 | ~0.5-1s | ~0.2-0.4s |
| 检索 1 万张（CPU matmul） | ~30ms | ~30ms |

## 🐛 故障排查

| 症状 | 解决 |
|---|---|
| `Python is not installed` | 装 Python 3.10+，勾选 "Add to PATH" |
| `Failed to install GPU torch` | 改用阿里云镜像 `--index-url https://mirrors.aliyun.com/pytorch-wheels/cu121` |
| 模型下载卡死 | 设置 `HF_ENDPOINT=https://hf-mirror.com` |
| 文本搜索超时 | 应用刚加载完，等首次 warmup 完成 |
| 索引时内存持续增长 | 单张图太大，已被 1024px 上限过滤；若是 HEIC 等特殊格式，重启应用 |
| `localhost 拒绝连接` | cmd 窗口是否显示 "Welcome to Streamlit"，未启动则看 cmd 报错 |

完整故障排查手册见 [README_DEV.md § 七](README_DEV.md#七故障排查手册)。

## 🛣️ 路线图

- [x] v1.0 基础搜索 + 增量索引
- [x] v1.1 修复索引卡死 bug
- [x] v1.2 修复内存泄漏（154 张涨到 47GB）
- [x] v1.3 智能按需 resize
- [x] v1.4 搜索结果分页 + CSV 范围导出
- [ ] v2.0 图片去重（pHash + 嵌入聚类）
- [ ] v2.1 批量移动/重命名/删除
- [ ] v2.2 缩略图缓存
- [ ] v2.3 FAISS 索引（10万+ 张提速）

## 🤝 贡献

欢迎 PR、Issue、Discussion！

特别欢迎：
- 不同模型的适配（Qwen2.5-VL、LLaVA-OneVision 等）
- 性能优化（量化、批处理）
- 新功能（图库管理、去重）

## 📜 License

本项目代码遵循 [MIT License](LICENSE)。

WeMM-Embedding 模型权重遵循 Apache 2.0（[Tencent](https://github.com/Tencent/WeMM-Embedding) 所有）。

## 🙏 致谢

- **[Tencent WeChat Vision Team](https://github.com/Tencent/WeMM-Embedding)** —— 优秀的 WeMM-Embedding 多模态模型
- **[Streamlit](https://streamlit.io/)** —— 让 Python GUI 开发如此简单
- **[HuggingFace](https://huggingface.co/)** —— 模型托管与 transformers 库
- **清华、阿里云、HF Mirror** —— 让国内用户下载顺畅

## ⭐ Star History

如果这个项目对你有帮助，欢迎点 Star ⭐

[![Star History Chart](https://api.star-history.com/svg?repos=socrading/WeMM_Embedding_search&type=Date)](https://star-history.com/#socrading/WeMM_Embedding_search)

---

<sub>本项目与腾讯官方无关，仅是基于其开源模型的本地化封装工具。</sub>