# imgsearch 在 Termux 上的安装笔记

记录本机（Termux / Android aarch64）安装依赖的过程、原因和验证方法。
Windows / Linux 桌面环境直接 `pip install -r requirements.txt` 即可，不需要本文。

## 环境

| 项目 | 值 |
| --- | --- |
| 设备平台 | Android aarch64（Termux） |
| Python | 3.14.10 |
| 虚拟环境 | `.venv`（`.venv/bin/python`） |
| pip | 26.3，默认清华镜像 `mirrors.tuna.tsinghua.edu.cn` |
| ffmpeg | 9.1（已在 PATH，用于 HEIC/AVIF 解码） |

## 关键结论

**不要在本环境的虚拟环境中执行 `pip install -r requirements.txt`。**
PyPI 上没有 Android 轮子，pip 会尝试源码编译，可能永久卡住且不退出。

正确做法：二进制扩展用 `pkg` 装 Termux 系统包，再让 venv 看到系统包；
纯 Python 包（如 `certifi`）仍可正常用 pip 安装。

## 为什么 pip 会卡

Termux 的 pip 只接受 Android 平台标签：

```text
cp314-cp314-android_24_arm64_v8a
cp314-cp314-android_23_arm64_v8a
...
```

而 PyPI 上 `onnxruntime`、`numpy`、`pillow` 的 Linux 轮子标签是 `manylinux_*`，
两者匹配不上。pip 找不到可用轮子后转向源码构建，在手机上非常慢，表现为长时间无输出、不退出。

实测快速失败（用 `--only-binary` 禁止源码构建）：

```console
$ .venv/bin/pip install --only-binary=:all: -r requirements.txt
ERROR: Could not find a version that satisfies the requirement onnxruntime>=1.20 (from versions: none)
ERROR: No matching distribution found for onnxruntime>=1.20
```

## 实际安装步骤

### 1. 安装系统 Python 包

```bash
pkg install -y python-numpy python-onnxruntime python-pillow
```

本机安装时 `python-numpy` 和 `python-onnxruntime` 已存在，只补装了 `python-pillow`。

### 2. 让 venv 使用系统包

编辑 `.venv/pyvenv.cfg`：

```ini
include-system-site-packages = true
```

（原值为 `false`。也可以在重建时直接 `python -m venv --system-site-packages .venv`。）

### 3. 安装 certifi（可选但建议）

`embedder.py` 下载模型时会尝试用 `certifi` 的证书链，缺失则回退系统证书。
`certifi` 是纯 Python 包，可以正常走 pip：

```bash
.venv/bin/pip install --only-binary=:all: certifi
```

## 当前版本

```text
numpy        2.5.5     满足 >=2.0
pillow       13.0.0    满足 >=10.0
onnxruntime  1.32.0    满足 >=1.20
certifi      2026.11.20
```

onnxruntime 可用 provider：

```text
NnapiExecutionProvider, XnnpackExecutionProvider, CPUExecutionProvider
```

## 验证

> 以下命令均在项目根目录执行。

### 导入检查

```bash
.venv/bin/python - <<'EOF'
import numpy, PIL, onnxruntime
print(numpy.__version__, PIL.__version__, onnxruntime.__version__)
print(onnxruntime.get_available_providers())
EOF
```

### 端到端冒烟测试

用生成的小图跑一遍建索引和搜索（模型已在 `models/clip-vit-base-patch32/`，约 86MB）：

```bash
T=/data/data/com.termux/files/usr/tmp/opencode/imgsearch-smoke
mkdir -p "$T/pics"
.venv/bin/python - "$T" <<'EOF'
import sys
from PIL import Image, ImageDraw
base = sys.argv[1]
for i, c in enumerate(((220, 30, 30), (30, 120, 220), (40, 180, 90))):
    im = Image.new("RGB", (320, 240), c)
    ImageDraw.Draw(im).rectangle([60 + i * 20, 50, 180 + i * 20, 170], fill="white")
    im.save(f"{base}/pics/pic{i}.jpg", quality=90)
EOF

.venv/bin/python -m imgsearch index "$T/pics" -o "$T/idx"
.venv/bin/python -m imgsearch search "$T/pics/pic0.jpg" -i "$T/idx" -k 3 --no-open --report "$T/report.html"
```

本机结果：

- 建索引 0.7 秒（3 张，512 维向量）
- 搜索 0.46 秒，Top-1 为查询图自身（相似度 0.9876）
- HTML 报告正常生成

## 日常使用

推荐在项目根目录建一个 `.env`（参考 `.env.example`），把常用图库都配进去：

```env
IMGSEARCH_IMAGE_DIRS=/sdcard/DCIM/Camera
IMGSEARCH_IMAGE_DIRS=/sdcard/Pictures
IMGSEARCH_INDEX_DIR=indexes/library
# 可选：跳过缩略图/缓存等目录（隐藏目录默认已跳过）
# IMGSEARCH_EXCLUDE_DIRS=*/Screenshots
# IMGSEARCH_EXCLUDE_DIRS=*/cache
```

之后不需要每次传目录：

```bash
# 建索引 / 增量更新（可中断，重跑续建；自动读取 .env）
.venv/bin/python -m imgsearch index

# 搜索并打开 HTML 报告（自动使用上次索引）
.venv/bin/python -m imgsearch search "/sdcard/DCIM/Camera/xxx.jpg" -k 12

# 查看图库：根目录、唯一图片数、路径数、失败数
.venv/bin/python -m imgsearch info

# 无模型、纯 dHash 模式；已有 CLIP 向量会保留，之后可补算
.venv/bin/python -m imgsearch index --no-model
.venv/bin/python -m imgsearch search "/sdcard/DCIM/Camera/xxx.jpg" --mode hash
```

也可以临时指定目录（本次同步的目录集合会替换图库中的旧目录）：

```bash
.venv/bin/python -m imgsearch index "/sdcard/DCIM/Camera" "/sdcard/Pictures"
```

v1 的 `index.npz` 不再读取，第一次升级后需要重新跑一次 `index` 生成 `index.db`。

Termux 访问共享存储需要先执行一次：

```bash
termux-setup-storage
```

## 重建虚拟环境

```bash
rm -rf .venv
python -m venv --system-site-packages .venv
pkg install -y python-numpy python-onnxruntime python-pillow
.venv/bin/pip install --only-binary=:all: certifi
```

## 已知问题

- **onnxruntime 警告**：启动时打印
  `UserWarning: Unsupported platform (android). ONNX Runtime supports Linux, macOS, AIX and Windows platforms, only.`
  这只是官方未声明支持 Android，CPU 推理实测正常，可忽略。
- **`pip list` 会列出系统包**：因为开启了 `include-system-site-packages`，
  `numpy`、`onnxruntime`、`protobuf` 等来自 Termux 系统目录，不是装在 venv 里的。
  用 `pip install` 安装的包仍然落在 `.venv/` 内。
- **偶尔需要纯 Python 包**：只要是 `py3-none-any` 轮子（如 `certifi`）就能装；
  带 C 扩展且没有 Android 轮子的包，应优先找 `pkg` 里对应的 `python-*` 包。
- **HEIC/AVIF**：依赖 PATH 中的 `ffmpeg`，本机已安装；缺失时执行 `pkg install ffmpeg`。
- **模型下载**：本机模型已存在，无需下载。若需重新获取：
  `.venv/bin/python -m imgsearch download --force`。