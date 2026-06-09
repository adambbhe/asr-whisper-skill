---
name: asr-whisper
description: >-
  本地 ASR 语音转写 — 基于 faster-whisper (CTranslate2 加速)，封装 tiny 模型，开箱即用。
  支持音频/视频文件转写为 SRT/TXT/JSON，无需网络请求，支持 CPU int8 推理。
---

# asr-whisper

本地语音转写 Skill，基于 `faster-whisper`（CTranslate2 加速引擎），封装 `tiny` 模型为开箱即用的 CLI 工具。

---

## 安装

### 方式 1：通过 uv pip 安装（推荐）

```bash
uv pip install faster-whisper av
```

### 方式 2：通过 pyproject.toml 管理依赖

```bash
cd <skill-path>
uv sync
```

安装后确认可用：

```bash
python3 asr_cli.py --version   # 或
asr-whisper transcribe audio.wav
```

---

## 核心能力

| 功能 | 说明 |
|------|------|
| **ASR 转写** | 音频/视频 → SRT 字幕 + TXT 纯文稿 + JSON 结构化 |
| **零配置** | 首次自动下载 tiny 模型 (~39MB)，无需注册 API |
| **CPU 推理** | int8 量化，~1GB 内存，无 GPU 也能跑 |
| **跨平台** | PyAV 音频解码，不依赖 ffmpeg 二进制 |
| **批量处理** | glob 模式批量转录，支持并发 |
| **VAD 过滤** | 自动过滤静音片段，提升文字稿可读性 |

---

## 快速开始

```bash
# 转写音频/视频（自动提取音频 + 转录）
asr-whisper transcribe lecture.mp4
asr-whisper transcribe recording.mp3 --output /tmp/

# 指定模型和语言
asr-whisper transcribe video.mp4 --model base --lang zh

# 只生成字幕（SRT）
asr-whisper transcribe audio.wav --srt-only

# 批量处理
asr-whisper transcribe --batch "*.mp4" --workers 4

# 预下载模型（首次转录自动下载，此命令可提前缓存）
asr-whisper download-model tiny
asr-whisper download-model base   # 中文推荐
```

---

## 工作流程

```
输入文件 (mp4/mp3/wav/...)
    │
    ▼
① 音频提取（PyAV）
    │ 不需要 ffmpeg 二进制
    ▼
② faster-whisper 转录（tiny 模型，int8 CPU）
    │ VAD 过滤静音
    ▼
③ 输出文件
    ├── *.srt   字幕（带时间戳）
    ├── *.txt   纯文字稿
    └── *.json  结构化数据（含 start/end）
```

---

## 命令详解

### transcribe

```bash
asr-whisper transcribe <文件> [选项]

选项:
  -o, --output <目录>      输出目录（默认: 同目录）
  -m, --model <模型>       tiny | base | small | medium（默认: tiny）
  -l, --lang <语言>        语言代码，如 zh/en/ja（默认: zh）
  --srt-only               只生成 SRT，不生成 TXT/JSON
  --keep-wav               保留中间 WAV 临时文件
  --task <任务>            transcribe（转写）或 translate（翻译为英文）
  --device <设备>          cpu | cuda（默认: cpu）
  --compute <精度>         int8 | int8_float16 | float16 | float32
  --initial-prompt <提示>  给模型的提示词，改善专有名词识别
  --batch <glob>           批量模式，如 "*.mp4"
  --workers <N>           批量并发数（默认: 2）
```

**示例：**

```bash
# 视频转写（自动提取音频）
asr-whisper transcribe 太卜风水术01.mp4

# 用 base 模型提高中文准确率
asr-whisper transcribe 太卜风水术01.mp4 --model base --lang zh

# 翻译为英文
asr-whisper transcribe chinese.mp4 --task translate --lang zh

# 改善专有名词识别
asr-whisper transcribe lecture.mp4 \
  --initial-prompt "本课程涉及以下术语：机器学习、神经网络、反向传播"

# 批量处理整个目录
asr-whisper transcribe --batch "**/*.mp4" --workers 4
```

### download-model

```bash
asr-whisper download-model [tiny|base|small|medium]
```

预下载模型到 `~/.cache/huggingface/`，避免首次转录时等待下载。

---

## 模型选择

| 模型 | 大小 | 内存 | 速度 | 推荐场景 |
|------|------|------|------|----------|
| **tiny** | ~39MB | ~1GB | 最快 | 快速测试、英文/数字 |
| **base** | ~74MB | ~1GB | 快 | **中文推荐**，准确率适中 |
| **small** | ~244MB | ~2GB | 中 | 高质量需求 |
| **medium** | ~769MB | ~5GB | 慢 | 最高精度，CPU 较慢 |

> **中文场景建议**：首次用 `tiny` 快速验证流程，正式使用用 `base`。
> GPU 用户加 `--device cuda --compute float16`，速度提升 5-8 倍。

---

## 输出文件

| 文件 | 内容 |
|------|------|
| `*.srt` | 字幕格式，含每段开始/结束时间戳 |
| `*.txt` | 纯文字，无时间戳，便于阅读 |
| `*.json` | 结构化数据，每段含 `start`、`end`、`text` 字段 |

---

## 与百度网盘技能集成

百度网盘视频下载后的转录步骤：

```bash
# 1. 百度网盘下载视频（参考 cli-anything-baidu-pan skill）
python3 baidu_pan_downloader.py "链接" --output /tmp/video.mp4

# 2. 用 asr-whisper 转录
asr-whisper transcribe /tmp/video.mp4 --model base

# 3. 输出文件在 /tmp/ 目录
#    video.srt   ← 字幕
#    video.txt   ← 文字稿
```

---

## 文件结构

```
asr-whisper-skill/
├── SKILL.md          ← 本文件（OpenClaw skill manifest）
├── asr_cli.py        ← 核心 CLI 脚本（入口点）
├── pyproject.toml    ← Python 依赖配置
└── README.md         ← 使用说明
```

---

## 依赖

| 包 | 版本 | 用途 |
|----|------|------|
| `faster-whisper` | ≥1.0.0 | ASR 推理引擎（CTranslate2 加速） |
| `av` (PyAV) | ≥10.0.0 | 音频解码，不依赖 ffmpeg 二进制 |
| `numpy` | ≥1.20 | 重采样和音频处理 |

> `faster-whisper` 会自动下载 Whisper 模型到 `~/.cache/huggingface/`。

---

## 常见问题

**Q: 提示 "需要 faster-whisper"**
```bash
uv pip install faster-whisper av
```

**Q: tiny 模型中文效果不好**
```bash
asr-whisper transcribe video.mp4 --model base --lang zh
```

**Q: 想用 GPU 加速**
```bash
# 需要 NVIDIA 显卡 + CUDA
asr-whisper transcribe video.mp4 --device cuda --compute float16
```

**Q: 模型下载慢/失败**
```bash
# 手动预下载
asr-whisper download-model tiny
# 或设置 HuggingFace 镜像
HF_ENDPOINT=https://hf-mirror.com asr-whisper transcribe audio.wav
```

**Q: 如何改善专有名词识别？**
```bash
asr-whisper transcribe lecture.mp4 \
  --initial-prompt "本课程涉及：卷积神经网络、池化层、损失函数"
```