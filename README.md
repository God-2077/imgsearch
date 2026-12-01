# imgsearch — 本地找原图与相似图片

在本地图库中用裁剪图找原图，或按画面内容找相似图片。支持纯 CPU 离线运行。

- 通过 `.env` 配置**一个或多个图片文件夹**，统一建立一个图库。
- 以文件内容 **SHA-256** 标识唯一图片。同内容副本共享缩略图、CLIP 向量和 dHash。
- 默认在图库中定位裁剪区域，对齐像素后将通过验证的原图排在前面。
- **CLIP ViT-B/32（int8 ONNX）** 提供语义相似度；**64 位 dHash** 聚合同图副本和近似重复图片。
- 索引保存为 SQLite 数据库，支持中断续建、增量更新、跨目录去重。
- 内置 HTML 结果页（缩略图 + 分数 + 副本/重复合并），点击可打开原图。
- 不依赖 torch/transformers/faiss；只需 `onnxruntime`、`numpy`、`Pillow`。
- 支持 HEIC/AVIF 等 Pillow 不支持的格式（自动调用本机 `ffmpeg` 解码）。

## 安装

```bash
pip install -r requirements.txt
```

首次使用会从 `hf-mirror.com`（失败后回退 `huggingface.co`）下载约 85MB 的
CLIP int8 模型到 `models/clip-vit-base-patch32/`，之后完全离线。
也可以手动执行：

```bash
python -m imgsearch download
```

> 首次离线建库时运行 `python -m imgsearch index --no-model`。默认搜索仍会验证局部匹配，
> 然后按 dHash 补足结果。

## 快速开始

```bash
# 1. 配置图片目录
cp .env.example .env
# 编辑 .env，例如：
# IMGSEARCH_IMAGE_DIRS=/sdcard/DCIM/Camera:/sdcard/Pictures

# 2. 建立/更新索引（不带目录参数时读取 .env）
python -m imgsearch index

# 3. 搜索（自动使用上次的索引）并打开 HTML 报告
python -m imgsearch search "/sdcard/Pictures/query.jpg" -k 12
```

搜索时会记住最近使用的索引（`~/.imgsearch/config.json`），报告默认写入
`reports/search_<图片名>_<时间戳>.html`。索引选择顺序：
`-i` > `.env` 的 `IMGSEARCH_INDEX_DIR` > 上次使用的索引。

## .env 配置

程序启动时读取**当前目录**的 `.env`；也可以用 `IMGSEARCH_ENV_FILE` 指定其他文件。
已存在的系统环境变量优先，`.env` 不会覆盖它们。

| 变量 | 说明 |
| --- | --- |
| `IMGSEARCH_IMAGE_DIRS` | 图片文件夹，可多个。`index` 不带目录参数时使用 |
| `IMGSEARCH_EXCLUDE_DIRS` | 建索引时跳过的目录，支持通配符 |
| `IMGSEARCH_INDEX_DIR` | 默认索引目录 |
| `IMGSEARCH_MODEL_DIR` | CLIP 模型目录 |
| `IMGSEARCH_THREADS` | onnxruntime CPU 线程数 |
| `IMGSEARCH_BATCH` | 推理批大小 |
| `IMGSEARCH_ENV_FILE` | 指定要加载的 `.env` 路径 |

多个目录的分隔方式（任选）：

```env
# 1. 平台路径分隔符：Termux/Linux/macOS 用 :，Windows 用 ;
IMGSEARCH_IMAGE_DIRS=/sdcard/DCIM/Camera:/sdcard/Pictures

# 2. 逗号
IMGSEARCH_IMAGE_DIRS=/sdcard/DCIM/Camera,/sdcard/Pictures

# 3. 重复写多行（路径里有逗号、冒号时推荐）
IMGSEARCH_IMAGE_DIRS=/sdcard/DCIM/Camera
IMGSEARCH_IMAGE_DIRS=/sdcard/我的 图片
```

`.env` 中的相对路径（包括 `IMGSEARCH_INDEX_DIR`）以 `.env` 所在目录为基准解析。

### 排除目录（可选）

`IMGSEARCH_EXCLUDE_DIRS` 用来跳过不需要索引的目录。匹配到目录后，整个子树都不扫描。

| 写法 | 匹配对象 |
| --- | --- |
| `/storage/emulated/0/Pictures/.thumbnails` | 绝对路径精确匹配 |
| `/storage/emulated/0/Android/data/*/cache` | 绝对路径通配 |
| `Pictures/cache*` | 相对每个图片根目录的路径 |
| `*/Screenshots` | 相对路径通配，`*` 可跨 `/`，即任意层级 |
| `.thumbnails`、`cache` | 不含 `/` 时，匹配任意层级下的同名目录 |

- 支持 `*` 和 `?` 通配符；`*` 可匹配任意字符（包括 `/`），`?` 匹配单个字符。
- 这里的相对规则以**图片根目录**为基准，不是以 `.env` 所在目录为基准。
- 绝对路径支持 `~`，`/sdcard` 等符号链接会先归一化，因此和 `/storage/emulated/0/...` 等效。
- 大小写行为跟随平台：Termux/Linux 区分大小写，Windows 不区分。
- 以 `.` 开头的隐藏目录本来就默认跳过，例如 `.thumbnails`；该配置主要用于非隐藏目录，
  或用来把排除规则显式写清楚。
- 排除后重新运行 `index`，旧索引中这些目录下的路径会自动清理，不需要 `--rebuild`。

```env
# 绝对路径
IMGSEARCH_EXCLUDE_DIRS=/storage/emulated/0/Pictures/.thumbnails

# 任意层级的 Screenshots 目录
IMGSEARCH_EXCLUDE_DIRS=*/Screenshots

# 图片根目录下的 cache 及其子目录
IMGSEARCH_EXCLUDE_DIRS=Pictures/cache*

# 只写名字：排除任意层级同名目录
IMGSEARCH_EXCLUDE_DIRS=.thumbnails

# 多个规则：分隔符与 IMGSEARCH_IMAGE_DIRS 相同
IMGSEARCH_EXCLUDE_DIRS=*/Screenshots,*/cache
# 或重复写多行（规则里含逗号等分隔符时推荐）
# IMGSEARCH_EXCLUDE_DIRS=Pictures/我的 缓存
# IMGSEARCH_EXCLUDE_DIRS=*/Screenshots
```

默认索引目录：

- 单目录：`indexes/<目录名>`；
- 多目录：`indexes/library`；
- 设置了 `IMGSEARCH_INDEX_DIR` 时优先使用它；
- `index -o <目录>` 优先级最高。

## 命令说明

### index

```text
python -m imgsearch index [图片文件夹 ...] [-o 索引目录] [--rebuild] [--no-model]
    [--exclude-dir 模式] [--batch 8] [--checkpoint-every 1000]
    [--checkpoint-seconds 120] [--threads N]
```

- 不传目录：使用 `.env` 中的 `IMGSEARCH_IMAGE_DIRS`。
- 传目录：本次索引同步这些目录；不再出现在列表中的旧目录会从图库移除。
- `--exclude-dir` 可重复，和 `.env` 的 `IMGSEARCH_EXCLUDE_DIRS` 合并生效；
  即使显式传了图片目录，配置中的排除规则仍然有效。通配符需要加引号，避免被 shell 展开。
- 按 `大小 + 修改时间` 复用旧记录；新增/修改文件先算内容 SHA-256。
- 数据库已有相同 SHA-256 和所需索引数据时，只新增路径引用。
- 本次扫描内的重复文件也只解码/推理一次。
- 每批自动提交；中断后再次执行同一命令会从断点继续。
- `--rebuild` 清空数据库全量重建。
- `--no-model` 建立 dHash 并补齐局部匹配缩略图，保留已有 CLIP 向量。之后运行 `index` 可补算缺失的 CLIP 向量。
- 损坏或无法解码的文件记录到数据库 `failures` 表，并导出 `failures.json`；
  不影响其他图片，`info` 可查看数量。
- 搜索、索引过程中会把重复命中数量打印出来，便于确认优化是否生效。

### search

```text
python -m imgsearch search <查询图片> [-i 索引目录] [-k 12]
    [--mode combined|clip|hash] [--max-distance 6] [--min-score 0..1]
    [--exclude-self] [--json] [--report 路径] [--no-report] [--no-open]
```

- `combined`（默认）优先显示标有「局部匹配」的结果，再按 CLIP 余弦相似度补足。CLIP 不可用时按 dHash 距离补足。
- `clip` 按 CLIP 余弦相似度快速检索相似画面。
- `hash` 按整图 dHash 距离快速检索压缩件、缩略图等近似重复图。
- `--min-score` 按 CLIP 余弦相似度筛选。CLIP 可用时也筛选局部匹配结果。
- 结果按**唯一内容**聚合：同一文件的多个副本显示为一张卡片，并列出所有路径。
- dHash 聚类合并的近似图片显示为「近似重复」，仍只占一个结果位。
- 查询图本身在索引中时默认会命中自身，用 `--exclude-self` 排除（只排除该路径；
  如果同一内容还有别的副本，副本仍会出现）。
- `--json` 每条结果包含 `path`（代表路径）、`paths`（全部同内容副本）、`dups`（近似重复路径）和 `dup_count`。
  `score` 是 CLIP 余弦相似度。通过局部验证的结果还包含 `crop_score`，表示对齐区域的灰度相关系数。

#### 为旧 SQLite 索引补齐缩略图

旧的 `index.db` 可以直接搜索。启用局部匹配时，从项目目录运行下面的命令，沿用已有图库的图片目录和索引目录：

```bash
python -m imgsearch index --no-model
```

如果原来通过命令行指定图库，补算时传入相同的图片目录和 `-o` 参数。成功后终端会显示「已补齐局部匹配缩略图」。
补算按唯一内容保存缩略图，保留已计算的 CLIP 向量；中断后可运行同一命令继续。

局部匹配会扫描全库的索引缩略图，耗时随图库大小增长。裁剪区域在缩略图上过小或缺乏纹理时，结果仍由 CLIP 或 dHash 补足。

### info / download

```bash
python -m imgsearch info -i indexes/library   # 根目录、唯一图片数、路径数、模型、失败数
python -m imgsearch download --force          # 校验/重新下载模型
```

## 数据模型

索引目录中是单个 SQLite 文件 `index.db`：

```text
roots    (id, path)                         图片根目录
images   (content_hash, dhash, vector, ...) 唯一图片：SHA-256 主键，向量/dHash 只存一份
crop_thumbnails (content_hash, width, height, pixels)
                                            最长边至多 64 像素的灰度缩略图
paths    (root_id, rel, size, mtime_ns, content_hash)
                                            文件路径，引用 images
failures (root_id, rel, error, updated_at)  无法读取/解码的文件
meta     (key, value)                       版本、模型、时间等
```

索引结束时会把失败明细导出为 `failures.json`，方便直接查看。

- `content_hash` 是**文件字节的 SHA-256**，用于跨路径、跨目录去重。
- `dhash` 是 64 位感知哈希，用于整图近似检索和重复聚类。不同压缩/尺寸的同图会得到不同
  SHA-256，但 dHash 通常仍能聚合。
- 删除文件只删除 `paths` 记录；没有任何路径引用的 `images` 记录会在索引结束时清理。

## 原理

1. **身份与去重**：扫描路径；新增/修改文件计算 SHA-256。已存在的 hash 直接复用向量。
2. **向量化**：新图片解码为 RGB，CLIP 标准预处理（短边缩放 + 中心裁剪 224×224 +
   归一化），经 ONNX vision encoder 得到 512 维向量，L2 归一化后存入 `images.vector`。
3. **索引**：SQLite 事务分批提交；写入采用 `meta` + 表结构，天然支持断点续建。
4. **查询**：在灰度缩略图上多尺度定位裁剪区域，在候选图上对齐并比较灰度结构和 RGB 像素。
   将通过验证的结果排在前面，再按检索模式补足结果，并按 dHash 汉明距离合并近似重复。
5. **报告**：缩略图以 base64 内嵌到单个 HTML 文件，不依赖服务器或网络。

## 性能参考

在 i7-10700（8 核 16 线程，无 GPU，6GB 内存）实测（v1 单目录数据）：

| 项目 | 结果 |
| --- | --- |
| 建索引速度 | 约 29 张/秒（batch=8，含解码与 dHash） |
| 200 张建索引峰值内存 | 约 195 MB |
| 模型加载 | 约 1.5 秒 |
| 1 万张建索引 | 约 6 分钟 |
| 10 万张建索引 | 约 1 小时，向量占内存约 205 MB |

v2 会增加内容哈希读取；重复图片、重复目录、重复文件的收益通常远大于这部分开销。
可通过 `--batch 16` 提高吞吐（内存充足时），`--threads` 限制 CPU 线程数。

## 常见问题

- **`.env` 没生效**：确认在 `.env` 所在目录运行，或设置
  `IMGSEARCH_ENV_FILE=/path/to/.env`；shell 中已存在的同名环境变量优先级更高。
- **图片目录暂时不可用**：`index` 会在扫描前报错并保留旧索引，不会误删记录；
  恢复挂载或从 `.env` 移除该目录后再运行。
- **旧索引怎么迁移**：v1 的 `index.npz` 不再读取。重新运行 `python -m imgsearch index`
  会建立 v2 的 `index.db`，旧文件可手动删除。首次需要重新计算一次 hash（已有 dHash/CLIP
  不会从旧文件导入）。
- **模型下载失败**：程序依次尝试 `hf-mirror.com` 与 `huggingface.co`，每个源重试 3 次，
  支持断点续传。也可手动下载
  `Xenova/clip-vit-base-patch32` 的 `onnx/vision_model_quantized.onnx`，
  放到 `models/clip-vit-base-patch32/vision_model_quantized.onnx`；
  或用环境变量 `IMGSEARCH_MODEL_DIR` 指向模型所在目录。
- **证书错误**：下载使用 `certifi` 证书链（随 Python 环境安装）。
- **HEIC/AVIF 打不开**：自动调用 `ffmpeg` 解码；请确保 `ffmpeg` 在 PATH 中。
- **近似重复阈值**：默认汉明距离 6。想更严格用 `--max-distance 2`，更宽松用 10。
- **如何排除缩略图/缓存目录**：配置 `IMGSEARCH_EXCLUDE_DIRS`，例如
  `IMGSEARCH_EXCLUDE_DIRS=*/Screenshots` 或 `IMGSEARCH_EXCLUDE_DIRS=*/cache`。
  `.thumbnails` 这类以 `.` 开头的隐藏目录默认已经跳过。排除后重新运行 `index`，
  旧索引中对应路径会自动清理。
- **索引位置**：默认在运行目录的 `indexes/`；图片文件夹本身不会被写入任何文件。
- **只想找 dHash 完全一致的图片**：`--max-distance 0`。注意这是感知哈希，不是文件内容
  hash；相同内容文件已自动合并为同一结果的多个路径。
- **视频**：当前只索引图片。如需视频抽帧搜索，可基于 `ffmpeg` 扩展 `decoder.py`。

## 目录结构

```text
imgsearch/
  __main__.py   CLI：download / index / search / info
  config.py     .env 与多目录配置
  embedder.py   CLIP ONNX 嵌入、dHash、模型下载（hf-mirror 优先）
  decoder.py    Pillow 解码 + ffmpeg 回退
  crop.py       裁剪区域定位与像素验证
  indexer.py    SQLite 图库、内容 hash 去重、增量/断点建库
  searcher.py   局部匹配与余弦排序、dHash 聚簇合并
  report.py     自包含 HTML 结果页
requirements.txt
.env.example     配置示例
models/          模型缓存（自动创建）
indexes/         默认索引目录（自动创建，单个 index.db）
reports/         默认 HTML 报告目录（自动创建）
```
