# imgsearch — 本地以图搜图（CLIP 语义 + pHash 去重）

纯 CPU、可离线运行的本地图片相似搜索工具：

- 传入图片文件夹，建立增量索引，再传入一张图片搜索。
- **CLIP ViT-B/32（int8 ONNX）** 提供语义相似度；**dHash** 聚合近似重复图片。
- 内置 HTML 结果页（缩略图 + 分数 + 重复合并），点击可打开原图。
- 不依赖 torch/transformers/faiss；只需 `onnxruntime`、`numpy`、`Pillow`。
- 支持 HEIC/AVIF 等 Pillow 不支持的格式（自动调用本机 `ffmpeg` 解码）。
- 建立索引可中断，重跑自动续建；仅处理新增/修改/删除的文件。
- 10 万张以内使用 numpy 暴力检索即可，单次查询通常 < 1 秒。

## 安装

```powershell
pip install -r requirements.txt
```

首次使用会从 `hf-mirror.com`（失败后回退 `huggingface.co`）下载约 85MB 的
CLIP int8 模型到 `models/clip-vit-base-patch32/`，之后完全离线。
也可以手动执行：

```powershell
python -m imgsearch download
```

> 若无法联网：用 `index --no-model` / `search --mode hash` 使用纯 pHash 模式，
> 只找近似重复，不做语义搜索。

## 快速开始

```powershell
# 1. 建立索引（默认输出到 indexes/<文件夹名>）
python -m imgsearch index "D:\photos"

# 2. 搜索（自动使用上一次的索引）并打开 HTML 报告
python -m imgsearch search "D:\query.jpg" -k 12

# 3. 指定索引、只看语义结果、不自动开浏览器
python -m imgsearch search "D:\query.jpg" -i indexes\photos --mode clip --no-open
```

搜索时会记住最近使用的索引（`%USERPROFILE%\.imgsearch\config.json`），
报告默认写入 `reports/search_<图片名>_<时间戳>.html`。

## 命令说明

### index

```text
python -m imgsearch index <图片文件夹> [-o 索引目录] [--rebuild] [--no-model]
    [--batch 8] [--checkpoint-every 1000] [--checkpoint-seconds 120] [--threads N]
```

- 默认索引目录为 `indexes/<文件夹名>`。
- 按 `大小 + 修改时间` 复用旧向量，只处理新增/修改的文件，自动剔除已删除文件。
- 每批自动落盘；中断后再次执行同一命令会从断点继续。
- `--rebuild` 全量重建；`--no-model` 只建 pHash 索引。
- 损坏或无法解码的文件记录到 `<索引目录>/failures.json`，不影响其他图片。

### search

```text
python -m imgsearch search <查询图片> [-i 索引目录] [-k 12]
    [--mode combined|clip|hash] [--max-distance 6] [--min-score 0..1]
    [--exclude-self] [--json] [--report 路径] [--no-report] [--no-open]
```

- `combined`（默认）：CLIP 余弦排序，再用 dHash 汉明距离聚合同一图片的重复/变体。
- `clip`：纯语义相似，不做重复合并。
- `hash`：纯 pHash 检索，无需模型，适合找原图、压缩件、缩略图、轻微改色。
- 查询图本身在索引中时默认会命中自身，用 `--exclude-self` 排除。
- `--json` 输出机器可读结果（模型下载/警告走 stderr，不污染 JSON）。

### info / download

```powershell
python -m imgsearch info -i indexes\photos   # 索引数量、模型、更新时间、失败数
python -m imgsearch download --force          # 校验/重新下载模型
```

## 原理

1. **向量化**：图片解码为 RGB，CLIP 标准预处理（短边缩放 + 中心裁剪 224×224 +
   归一化），经 ONNX vision encoder 得到 512 维 `image_embeds`，L2 归一化后存盘。
2. **索引**：`index.npz` 保存向量、相对路径、大小、mtime 和 64 位 dHash；
   `manifest.json` 保存根目录、模型版本、维度等。写入采用临时文件 + 原子替换。
3. **查询**：`vectors @ query` 得到余弦相似度，取候选池后按 dHash 汉明距离 ≤ 阈值
   聚簇，每个簇保留分数最高的代表图，并标记“近似重复 ×N”。
4. **报告**：缩略图以 base64 内嵌到单个 HTML 文件，不依赖服务器或网络。

## 性能参考

在 i7-10700（8 核 16 线程，无 GPU，6GB 内存）实测：

| 项目 | 结果 |
| --- | --- |
| 建索引速度 | 约 29 张/秒（batch=8，含解码与 dHash） |
| 200 张建索引峰值内存 | 约 195 MB |
| 模型加载 | 约 1.5 秒 |
| 1 万张建索引 | 约 6 分钟 |
| 10 万张建索引 | 约 1 小时，向量占内存约 205 MB |

可通过 `--batch 16` 提高吞吐（内存充足时），`--threads` 限制 CPU 线程数。

## 常见问题

- **模型下载失败**：程序依次尝试 `hf-mirror.com` 与 `huggingface.co`，每个源重试 3 次，
  支持断点续传。也可手动下载
  `Xenova/clip-vit-base-patch32` 的 `onnx/vision_model_quantized.onnx`，
  放到 `models/clip-vit-base-patch32/vision_model_quantized.onnx`；
  或用环境变量 `IMGSEARCH_MODEL_DIR` 指向模型所在目录。
- **证书错误**：下载使用 `certifi` 证书链（随 Python 环境安装）。
- **HEIC/AVIF 打不开**：自动调用 `ffmpeg` 解码；请确保 `ffmpeg` 在 PATH 中。
- **近似重复阈值**：默认汉明距离 6。想更严格用 `--max-distance 2`，更宽松用 10。
- **索引位置**：默认在运行目录的 `indexes/`；图片文件夹本身不会被写入任何文件。
- **视频**：当前只索引图片。如需视频抽帧搜索，可基于 `ffmpeg` 扩展 `decoder.py`。

## 目录结构

```text
imgsearch/
  __main__.py   CLI：download / index / search / info
  embedder.py   CLIP ONNX 嵌入、dHash、模型下载（hf-mirror 优先）
  decoder.py    Pillow 解码 + ffmpeg 回退
  indexer.py    扫描、增量建库、断点续建、原子落盘
  searcher.py   余弦检索、pHash 聚簇合并
  report.py     自包含 HTML 结果页
requirements.txt
models/         模型缓存（自动创建）
indexes/        默认索引目录（自动创建）
reports/        默认 HTML 报告目录（自动创建）
```