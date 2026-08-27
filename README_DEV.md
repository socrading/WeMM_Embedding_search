# WeMM-Embedding 本地图片语义检索工具 · 开发文档

> 面向：项目作者本人 + 后续 v2 贡献者
> 版本：v1.0 · 日期：2026-08-27

## 📑 目录

- 一、系统架构与模块划分
- 二、核心技术栈与环境配置
- 三、已解决的踩坑与关键约定
- 四、v2 预留接口与 TODO
- 五、测试计划
- 六、性能基准
- 七、故障排查手册

---

## 📐 一、系统架构与模块划分

### 整体数据流

```
[图片文件夹]
     ↓ walk_folder + 维度缓存
[候选列表]
     ↓ encode_inputs + _encode_with_timeout（GPU bf16）
[embedding tensor (CPU)]
     ↓ save_index
[data/image_embeddings.pt + image_paths.json 行号严格对齐]
                                                          ↓
[用户 query] → search_topk → numpy 内积 → Top-N 网格渲染
```

### 模块清单

| 模块 | 位置 | 职责 |
|---|---|---|
| `start.bat` | 项目根 | 一键启动器（v6：含 GPU torch 预装、健康检查、goto 流程） |
| `app.py` | 项目根 | Streamlit 主程序（约 786 行） |
| `_cached_load_model()` | app.py:125 | 模型加载 + bf16 转换 + 文本 warmup |
| `release_model()` | app.py | 卸载模型 + 清 CUDA 缓存 |
| `walk_folder()` | app.py | 文件扫描 + 维度缓存（Fix F） |
| `_encode_with_timeout()` | app.py:264 | 单项编码 + 60s 线程超时 |
| `encode_inputs()` | app.py:288 | 批量编码（带超时/进度/当前文件） |
| `run_incremental_index()` | app.py:305 | 增量索引核心（末尾追加/原地修改/墓碑化） |
| `search_topk()` | app.py:479 | 检索 + None 表示超时 |
| `render_sidebar()` / `render_results()` | app.py | UI 渲染 |
| `safe_load_json()` / `safe_save_json()` | app.py | 原子读写（用 .tmp + replace） |
| `load_dim_cache()` | app.py | 维度缓存读写 |

### 持久化数据布局

| 文件 | 内容 |
|---|---|
| `data/image_embeddings.pt` | `(N, dim) float32` 向量矩阵 |
| `data/image_paths.json` | 路径列表（与矩阵行号对齐，含墓碑 `""`） |
| `data/manifest.json` | `{path: {mtime, size}}` 用于增量 |
| `data/stats.json` | 索引元数据 |
| `data/dimensions_cache.json` | 维度缓存（Fix F 新增） |
| `models/<model-id>/` | HuggingFace 模型本地缓存 |

---

## 🛠 二、核心技术栈与环境配置

### 依赖表

| 类别 | 依赖 | 版本约束 | 备注 |
|---|---|---|---|
| **模型** | `tencent/WeMM-Embedding-9B` | 2B/4B/9B 三选一 | 9B 默认 |
| 模型库 | `transformers` | `==5.2.0` | 官方锁版 |
| 推理封装 | `sentence-transformers` | `==5.7.0` | 官方锁版 |
| **PyTorch** | `torch` + `torchvision` | 从 `pytorch.org/whl/cu121` | **必须从官方源** |
| 加速 | `accelerate` | `>=1.1.0` | 模型加载支持 |
| 视觉工具 | `qwen-vl-utils` | `==0.0.14` | 视频解码（依赖） |
| 平台 | `streamlit` | `>=1.32.0` | UI |
| 图像 | `pillow` + `pillow-heif` | `>=10.0.0` / `>=0.16.0` | HEIC 支持 |
| 数据 | `numpy` / `pandas` | `>=1.24.0` / `>=2.0.0` | 向量库 / CSV 导出 |
| 工具 | `tqdm` / `huggingface-hub` | `>=4.66.0` / `>=0.24.0` | 进度条 / 模型下载 |

### 镜像源约定

| 用途 | 镜像 / 来源 |
|---|---|
| PyTorch + torchvision | **必须** `https://download.pytorch.org/whl/cu121` |
| 其他 pip 包 | `https://pypi.tuna.tsinghua.edu.cn/simple` |
| HF 模型下载 | 可选 `HF_ENDPOINT=https://hf-mirror.com`（国内加速） |

### 硬件需求

- **最低**: NVIDIA GPU 16GB+（2B/4B 可行）
- **推荐**: RTX 4090 24GB（9B bf16 18GB 权重紧贴上限）
- 磁盘: 模型 ~18GB + 向量库 ~80MB / 万张

---

## 🪨 三、已解决的踩坑与关键约定

### 🔴 P0 · PyTorch 必须从 cu121 官方源

**问题**: PyPI 的 torch 包**只含 CPU 版**，直接 `pip install -r requirements.txt` 会装成 CPU 版，4090 用不了。
**约束**: `start.bat` 启动时检查 `torch.cuda.is_available()`，缺失则**单独**从官方源安装。

```bat
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

### 🔴 P0 · 行号严格对齐（末尾追加 + 墓碑化）

**约定**: `image_paths.json[i]` 与 `image_embeddings.pt[i]` **永远**行号对应。

- 新增 → 末尾 `append` + `np.vstack`
- 修改 → 原地覆盖 embedding，path 不变
- 删除 → path 置 `""`，embedding 行置零（**行号不变**）

**为何不用物理删除+重建**: 保证用户保存的搜索结果 CSV 索引持久有效。

### 🔴 P0 · CPU/NumPy 存向量库

**约定**: 向量库永远 CPU 侧 (`np.ndarray`)。检索时 `np.dot(emb, q)`。
GPU 显存**只**承载模型推理（约 18GB for 9B bf16）。避免 OOM。

### 🟡 P1 · cmd.exe 解析陷阱

**问题**: cmd 在 `if (...) else (...)` 多行块内对 echo 中的括号采用**贪婪配对**——把 `(CUDA 12.1)` 的 `)` 当成 if 块结束，触发 `此时不应有 from`。
**约束**: `start.bat` v6 起 **echo 中禁用括号**，全部用 `-` 破折号替代；改用 `goto` 跳转取代多行 if/else。
**不可用**: `chcp 65001`（Win11 中文环境偶发解析问题）、`^` 续行符（个别 cmd 版本陷阱）。

### 🟡 P1 · Streamlit 首次 Email 询问

**问题**: 首次运行 `streamlit run` 会问 Email 然后阻塞 stdin，端口不起监听。
**约束**:

```bat
set STREAMLIT_GATHER_USAGE_STATS=false
set STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
streamlit run app.py --server.headless=true --browser.gatherUsageStats=false
```

### 🟡 P1 · Qwen2-VL 文本编码懒初始化

**问题**: 9B 多模态模型首次纯文本调用会触发内部 text encoder 初始化，3+ 分钟。
**约束**: `load_model` 后立即 `model.encode(["warmup"])` 预热。模型加载多花 1-3 分钟，**但后续所有搜索瞬间完成**。

### 🟡 P1 · 编码助手函数返回类型变更必须同步所有调用方（Fix G 血泪）

**问题**: Fix D（搜索超时防护）把 `encode_inputs` 改成超时返回 `None`，但**只更新了 `search_topk` 一个调用方**。`run_incremental_index` 仍按成功处理去访问 `new_embs.shape`，触发 `AttributeError: 'NoneType' object has no attribute 'shape'`。**结果**：遇到任何编码超时的图片，整个 batch 崩溃，且由于 mtime/size 不变，下次重建还会卡在同一张图。

**教训**: 任何**改变 helper 函数返回类型/语义**的改动，**必须列出全部调用方**逐一更新——不能只改一个调用点就 commit。

**最终方案（Fix G**）**: `encode_inputs` 返回 `(embs, failed_indices)` 元组而非 `None`：
- 失败项用零向量占位（保持行号对齐）
- `failed_indices` 记录哪些 item 失败
- `search_topk`: 检测 `failed_indices` 非空 → 返回 `(None, None)` 触发 UI 红字
- `run_incremental_index`: 记录失败 → `st.warning` 列出前3个文件名 + **继续**后续文件
- 失败项**不写入** `paths` / `manifest`，后续会被当新增文件再次处理

**约定**: helper 函数的返回类型用 `Tuple[np.ndarray, list[int]]` 显式标注；调用方**必须同时解包两个返回值**。

### 🟡 P1 · 索引过程内存持续增长（Fix H 紧急修复）

**症状**: 编码 154 张图片时进程内存 ~47.5GB，159 张 ~50GB（约 315MB/张）。编码速度随内存增长显著下降。

**根因（推测）**: Qwen2-VL 内部图片特征缓存 / PyTorch CUDA caching allocator 不释放 / sentence-transformers 持有的中间张量。每张图 4096 维 × 4 字节 = 16KB 远小于 315MB，所以**不是向量库泄漏**，而是**模型推理过程中的临时大张量未被释放**。

**最终方案（Fix H**）：
1. `encode_inputs` 每张图编码完成后：
   - 用 `.copy()` 显式拥有 numpy 数据
   - `del result, np_arr` 立即释放原始 CUDA tensor
   - 每 5 张图强制 `gc.collect() + torch.cuda.empty_cache()`
2. `_encode_with_timeout` worker 完成后立即清理（无论成功还是超时）
3. 侧边栏加实时 **进程内存 / GPU 显存**显示（用 `psutil`），便于观察修复效果

**约定**: 
- 涉及大张量推理的循环**必须**周期性 `gc.collect()` + `empty_cache()`
- 任何返回大 tensor 的 helper，调用方**必须**显式 `del` 或重赋值为 `None`
- 用户体验侧：监控进程内存，>30GB 时给出醒目警告

### 🟢 P2 · 检索超时与失败显示

- 文本搜索 30s / 图片搜索 60s 超时
- 超时返回 `(None, None)`，UI 显示红字而非静默用零向量
- 两个搜索 tab 顶部有 `[🔄 重置搜索状态]` 自救按钮

### 🟢 P2 · 增量索引分批

- 一次最多处理 N 张（slider 50–2000）
- 基于 `(path, mtime, size)` 的 manifest 增量更新
- 修改文件原地覆盖，新增末尾追加
- 每天点一次可慢慢建完万级图库

---

## 🚧 四、v2 预留接口与 TODO

| 功能 | 接入点 | 实现思路 |
|---|---|---|
| **图片去重** | 新增 Tab 3，函数 `deduplicate_images()` | 先 `imagehash` pHash 找精确重复 → 再用嵌入聚类找近重复 (>0.95) |
| **批量移动** | Tab 3 选文件 → `move_files(paths, target)` | 操作前自动备份 manifest 到 `data/backup_<ts>/` 支持回滚 |
| **批量重命名** | Tab 3 选文件 + 模板输入 | 支持序号/日期/原文件名模板 |
| **缩略图缓存** | `data/thumbnails/` | 避免每次搜索都重新压缩图 |

### TODO 接入点（具体代码位置）

| 功能 | 在 `app.py` 中插入位置 |
|---|---|
| Tab 3 入口 | `main()` 函数中 `tab_text, tab_image = st.tabs(...)` 后 |
| 去重函数 | 紧邻 `search_topk` 后 |
| 备份/恢复 | 紧邻 `save_index` 后 |
| 移动/重命名 | 紧邻 `release_model` 后 |

### 已知 v1 限制

| 限制 | 影响 | v2 解决 |
|---|---|---|
| 索引单线程 | 万级以上很慢 | 加多进程/多 GPU 支持 |
| 无增量去重 | 用户两次索引同一目录产生重复向量 | 加 manifest 去重逻辑 |
| 文本编码超时 30s | 长中文描述可能误杀 | 改为可配置超时 |
| 进度每 batch 更新 | 当前 batch 跑完才更新一次 | 加 stream 每图回调 |

---

## 🧪 五、测试计划

### A. 启动流程测试

| 步骤 | 验证 | 通过标准 |
|---|---|---|
| 1. 双击 `start.bat` | cmd 窗口出现 | banner + [1/5] → [2/5]... |
| 2. Python 检查 | 输出 `Python 3.10.6` | 版本 ≥3.10 |
| 3. venv 创建/复用 | `.venv\Scripts\python.exe` 存在 | — |
| 4. GPU torch 安装 | `torch.cuda.is_available()` = True | RTX 4090 识别 |
| 5. 其他依赖 | streamlit 等 satisfied | — |
| 6. Streamlit 启动 | `http://localhost:8501` 可访问 | 浏览器打开 UI |

### B. 索引功能测试

| 场景 | 输入 | 验证 |
|---|---|---|
| 全新索引 | 小文件夹（5-10张） | `image_paths.json` 行号 = `image_embeddings.pt` 行数 |
| 增量索引 | 第二次点 [构建索引] | 队列剩余应减少，墓碑行不增加 |
| 修改文件 | 修改某图片 mtime | 该行 embedding 被原地替换，行号不变 |
| 删除文件 | 删一个已索引文件 | 该行变墓碑（path=""），行号保留 |
| 维度变更 | 切到 1024 维 | 警告并清空索引 |
| HEIC 文件 | 选 heic 文件类型 | HEIC 正常编码 |
| 大文件（>30MB） | 选大图 | 该文件被跳过 |
| **问题图片（编码超时）** | 放一张 model.encode 卡住的图 | **不崩溃**，UI 弹 `⚠ 跳过 X 张超时图片`，**继续处理后续文件**（Fix G 验证） |
| **多个问题文件** | 故意混入 3-5 张损坏图 | UI 列出前 3 个文件名，索引完成，行号仍对齐 |

### C. 搜索功能测试

| 场景 | 输入 | 验证 |
|---|---|---|
| 文本搜索（warmup 后） | "海边" | 1-3 秒出结果，匹配合理 |
| 文本搜索（首次） | "海边"（首次加载后） | ~3 分钟 warmup，之后瞬间 |
| 文本搜索（卡死模拟） | 需在编码路径加 sleep | 30s 后红字报错 |
| 图片反向搜索 | 上传 jpg | 1-3 秒出结果 |
| Top-N 调整 | Top-N = 5 | 显示 5 张图 |
| 列数调整 | 列数 = 6 | 网格变为 6 列 |
| CSV 导出 | 点 [导出 CSV] | 下载到本地，含路径+得分 |
| 重置按钮 | 点 [重置搜索状态] | UI 刷新，pending 清空 |

### D. 边界测试

| 场景 | 预期 |
|---|---|
| 空文件夹 | "未发现图片" 提示 |
| 全是损坏 jpg | PIL 跳过，记录到 manifest 不存在 |
| 删除大量已索引文件 | 大量墓碑行，下次索引清理（可选） |
| 同时打开两个浏览器窗口 | 两个窗口独立操作，互不干扰 |
| 长时间运行（>24h） | 内存稳定（CPU 向量库），无泄漏 |

### E. 自动化测试（v2 计划）

| 模块 | 测试 |
|---|---|
| `walk_folder` | 输入 mock 文件夹，验证输出列表正确 |
| `_encode_with_timeout` | mock 卡死的 model.encode，验证 60s 返回 "timeout" |
| `encode_inputs` 返回类型 | 验证返回 `(embs, failed_indices)` 元组，失败项用零向量 |
| `run_incremental_index` | 给定初始 manifest，验证 diff 逻辑；mock 编码超时验证跳过而非崩溃 |
| `search_topk` | 给定已知 embeddings，验证 top-k 正确性；mock 编码超时返回 `(None, None)` |
| 行号对齐 | 任意删除/新增后，paths[i] 与 emb[i] 仍对应 |

---

## 📊 六、性能基准

> 测试环境：RTX 4090 24G + Windows 11 + NVMe SSD + 8000 张 JPG（平均 3MB）

### 时间基准

| 操作 | 9B bf16 | 4B bf16 | 2B bf16 |
|---|---|---|---|
| 模型加载（含 warmup） | ~90-180s | ~50-80s | ~30-50s |
| 模型加载（不含 warmup） | ~30-50s | ~20-30s | ~15-20s |
| **warmup 文本编码（一次性）** | **~60-180s** | ~30-60s | ~15-30s |
| 单图编码（image→embedding） | ~0.5-1s | ~0.2-0.4s | ~0.1-0.2s |
| 单文本编码（warmup 后） | ~0.3-0.8s | ~0.2-0.4s | ~0.1-0.3s |
| 首次 `walk_folder`（8000 张） | ~3-5 分钟 | 同 | 同 |
| 二次 `walk_folder`（缓存命中） | **<5s** | 同 | 同 |
| 文本搜索（warmup 后） | ~1-3s | ~1-2s | ~0.5-1s |
| 图片搜索 | ~1-3s | ~1-2s | ~0.5-1s |

### 内存与显存

| 组件 | 占用 |
|---|---|
| 模型权重（9B bf16） | ~18GB GPU |
| 模型权重（4B bf16） | ~8GB GPU |
| 模型权重（2B bf16） | ~4GB GPU |
| 推理激活（单图） | ~0.5-1GB GPU（峰值） |
| 向量库（1 万张 × 4096 dim fp32） | ~160MB CPU RAM |
| 向量库（10 万张 × 4096 dim fp32） | ~1.6GB CPU RAM |

### 检索延迟（CPU NumPy）

| 索引大小 | 检索耗时 |
|---|---|
| 50 张 | <5ms |
| 1,000 张 | ~5ms |
| 10,000 张 | ~30ms |
| 100,000 张 | ~300ms（建议引入 FAISS） |

### 网络依赖（首装）

| 资源 | 大小 | 时间（中国网络） |
|---|---|---|
| torch+torchvision (cu121) | ~2.5GB | 5-15 分钟 |
| 其他 pip 包（清华源） | ~3GB | 2-5 分钟 |
| WeMM-Embedding-9B 模型 | ~18GB | 30-60 分钟（无 HF 镜像）/ 10-30 分钟（有） |

---

## 🆘 七、故障排查手册

### 启动阶段

| 症状 | 诊断命令 | 修复 |
|---|---|---|
| `Python is not installed or not on PATH` | `python --version` | 重装 Python 3.10+，勾选 "Add to PATH" |
| `Failed to create virtual environment` | `python -m venv .venv` | 可能是杀软拦截，加白名单 |
| `Cannot remove incomplete .venv` | 杀软扫描中 | 等待杀软完成 或加白名单 |
| `Failed to install GPU torch` | 检查 `--index-url` 是否正确 | 改用阿里云镜像 `--index-url https://mirrors.aliyun.com/pytorch-wheels/cu121` |
| `pip install failed`（非 torch） | 检查清华源是否可访问 | 临时切阿里云源 `pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple/` |
| `streamlit: command not found` | `where streamlit` | 重启 cmd 让 PATH生效，或用 `python -m streamlit run app.py` |

### 加载阶段

| 症状 | 诊断 | 修复 |
|---|---|---|
| 模型下载卡死 | 检查网络 | 设置 `setx HF_ENDPOINT https://hf-mirror.com` 重试 |
| 模型加载 OOM | `nvidia-smi` 看显存 | 切到 4B 或 2B 模型 |
| `trust_remote_code=True` 报错 | 模型路径不存在 | 删除 `models/<id>/` 重下 |
| warmup 文本编码超时 | cmd 看是否有 OOM | 重启 streamlit 释放显存后重试 |

### 索引阶段

| 症状 | 诊断 | 修复 |
|---|---|---|
| walk_folder 极慢 | 看是否首次（无缓存） | 等首次完成；后续会快 |
| 编码卡死不动 | sidebar 看 "正在处理" 提示 | 当前文件可能是问题文件，等 60s 超时 |
| `维度不一致` 报错 | 看 dim 选择 | 选相同维度或重建 |
| `Permission denied` 读取 .venv | 杀软扫描中 | 加白名单或等扫描结束 |
| 已索引数量不增加 | 看 cmd 是否有报错 | 贴错误信息排查 |
| `AttributeError: 'NoneType' object has no attribute 'shape'` | 索引过程中某张图编码超时崩溃（Fix D 残留 bug，Fix G 已修） | **升级到 v1.1+ 后会自动跳过该图片并继续**；否则把出问题的文件改名为 `.bad` 后排除 |

### 搜索阶段

| 症状 | 诊断 | 修复 |
|---|---|---|
| 浏览器 `localhost 拒绝连接` | 看 cmd 是否有 "Welcome to Streamlit" | 未启动，检查 cmd 报错 |
| 文本搜索 3+ 分钟无响应 | 应用未 warmup | 等首次 warmup 完成；或重启应用 |
| 文本搜索 30s 后红字 | 模型文本路径异常 | 点 [重置搜索状态] 重试 |
| 搜索结果相关性差 | 加前缀 `Find an image of...` | 勾选"加指令前缀"实验选项 |
| 搜索返回空 | 检查 `data/manifest.json` valid_count | 索引为空，需先构建 |
| Top-K 大于索引数 | 看设置 | 正常行为，自动收缩 |

### UI / 性能

| 症状 | 诊断 | 修复 |
|---|---|---|
| 浏览器空白 | 看 cmd | 重启 streamlit |
| cmd 窗口闪退 | `start.bat > log.txt 2>&1` | 看 log.txt 排查 |
| 单图编码极慢（>5s） | 看 GPU 利用率 | 若 GPU 占用低，可能是其他进程争抢 |
| 浏览器内存占用高 | F12 看 console | 已知问题，刷新页面 |

### 数据恢复

| 场景 | 操作 |
|---|---|
| 索引数据损坏 | 删 `data/`* 重建 |
| 维度缓存污染 | 删 `data/dimensions_cache.json` |
| 模型权重损坏 | 删 `models/<id>/` 重下（断点续传） |
| 误删已索引文件 | 重新跑索引，会自动墓碑化 |

### 获取帮助时需要的信息

向开发者求助时附上：
1. `start.bat > log.txt 2>&1` 的输出
2. `data/stats.json` 内容
3. 模型选择（9B/4B/2B）
4. 索引文件夹大小（文件数 + 总大小）
5. 是否使用 HF 镜像
6. 显卡型号和显存

---

## 📜 许可证

- 本项目代码遵循 MIT License
- WeMM-Embedding 模型权重遵循 Apache 2.0（Tencent 所有）
- 第三方依赖遵循各自 License

---

## 📦 版本历史

| 版本 | 日期 | 改动 |
|---|---|---|
| v1.0 | 2026-08-27 | 初版：完整功能 + 启动器 + README_DEV |
| v1.1 | 2026-08-27 | Fix G：`encode_inputs` 返回 `(embs, failed_indices)` 元组，索引遇超时图片不再崩溃 |
| v1.2 | 2026-08-27 | Fix H：每张图强制 `gc.collect + empty_cache`，侧边栏加进程内存监控；解决索引 154 张图内存涨到 47GB 的泄漏 |
| v1.3 | 2026-08-27 | Fix I/J：智能按需 resize（1024px 上限，用户可配置），从源头限流单图内存；图片编码前 PIL.thumbnail 缩放 |
| v1.4 | 2026-08-27 | 分页 + 缓存：搜索结果分页显示（每页 12/24/48/96），CSV 导出可选范围（当前页/全部），删除 Top-N 滑块；session_state 缓存搜索结果，翻页不重跑 |

## 📦 上传到 GitHub

### 推荐步骤

```bash
# 1. 在 GitHub 创建空仓库（不要勾选 README/.gitignore/license）

# 2. 本地初始化
cd D:\AI\WeMM_Embedding_search
git init
git add .
git commit -m "featv1.4: WeMM-Embedding 9B + Streamlit local image search"

# 3. 关联远程
git remote add origin https://github.com/socrading/WeMM_Embedding_search.git
git branch -M main
git push -u origin main
```

### `.gitignore` 已配置（自动排除）

- `models/`（18GB+）
- `.venv/`（数 GB 虚拟环境）
- `data/`（用户索引数据）
- `*.bak*` 与 `_backup_*/`（开发期中间备份）
- `__pycache__/`、`log.txt` 等临时文件

### 仓库结构（推送后用户看到）

```
WeMM-Embedding-Search/
├── .gitignore              # 已配置
├── app.py                  # 主程序 v1.4
├── start.bat               # 一键启动器 v6
├── requirements.txt        # 锁版本依赖
├── README.md               # 用户使用文档
├── README_DEV.md           # 开发文档（本文件）
├── LICENSE                 # （可选，建议 MIT）
└── models/                 # 用户首次运行自动下载
```

用户 clone 后只需：
1. 双击 `start.bat` → 自动装环境 + 下载模型
2. 配置图片文件夹 → 点 [构建索引]
3. 搜索

### README 中的"快速开始"应更新

`README.md` 中添加：

```markdown
## 🚀 快速开始（30 秒）

```powershell
git clone https://github.com/socrading/WeMM_Embedding_search.git
cd WeMM-Embedding-Search
double-click start.bat
```

首次启动会：
- 自动创建 Python 虚拟环境（.venv）
- 自动安装 PyTorch（CUDA 12.1）+ 其他依赖
- 自动从 HuggingFace 下载 WeMM-Embedding-9B 模型（约 18GB）
- 启动 Streamlit 在 http://localhost:8501
```

## 🗂 备份管理

当前快照：`D:\AI\WeMM_Embedding_search\_backup_v1.4\`（10 文件，~7MB）

历史快照：
- `_backup_v1.2/`（Fix H 后）
- `_backup_v1.3/`（Fix I/J 后）
- `_backup_v1.4/`（分页后，当前）

下次大版本前前记得手动备份。

## 📋 未来路线图（v2 展望）

| 阶段 | 功能 | 优先级 |
|---|---|---|
| v2.1 | 图片去重（pHash + 嵌入聚类） | 中 |
| v2.2 | 批量移动/重命名/删除 | 中 |
| v2.3 | 缩略图缓存 | 低 |
| v2.4 | FAISS 索引（10万+ 张提速） | 低 |
| v2.5 | 多 GPU 支持 | 低 |