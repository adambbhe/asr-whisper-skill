# asr-whisper

本地 ASR 语音转写 — 基于 `faster-whisper`（CTranslate2 加速），封装 `tiny` 模型，开箱即用。

## 功能特性

- 🎙️ **零配置转写** — 首次自动下载模型，无需 API Key
- ⚡ **CPU 推理** — int8 量化，~1GB 内存，无 GPU 也能跑
- 🎬 **多格式支持** — mp4/mp3/wav/m4a/FLAC 等音视频格式
- 📄 **多格式输出** — SRT 字幕 / TXT 纯文稿 / JSON 结构化
- 🔇 **VAD 过滤** — 自动过滤静音片段
- 📦 **批量处理** — glob 模式 + 并发转录
- 🔧 **跨平台** — PyAV 解码，不依赖 ffmpeg 二进制

## 安装

### 方式 1：直接 pip 安装

```bash
pip install faster-whisper av
```

### 方式 2：uv 管理（项目级隔离）

```bash
cd asr-whisper-skill
uv sync
```

## 快速开始

```bash
# 视频转写（自动提取音频 + 转录）
asr-whisper transcribe lecture.mp4

# 指定模型和语言
asr-whisper transcribe video.mp4 --model base --lang zh

# 只生成 SRT
asr-whisper transcribe audio.wav --srt-only

# 批量处理
asr-whisper transcribe --batch "*.mp4" --workers 4

# 预下载模型
asr-whisper download-model tiny
```

## 模型选择

| 模型 | 大小 | 内存占用 | 推荐场景 |
|------|------|----------|----------|
| **tiny** | ~39MB | ~1GB | 快速测试、英文 |
| **base** | ~74MB | ~1GB | **中文推荐** |
| **small** | ~244MB | ~2GB | 高质量需求 |
| **medium** | ~769MB | ~5GB | 最高精度 |

> GPU 用户加 `--device cuda --compute float16`，速度提升 5-8 倍。

## 输出文件

```
输入: lecture.mp4
输出:
  lecture.srt   ← 字幕（带时间戳）
  lecture.txt   ← 纯文字稿
  lecture.json  ← 结构化数据
```

## 与百度网盘技能集成

```bash
# 1. 下载视频（百度网盘 skill）
python3 baidu_pan_downloader.py "链接" --output /tmp/video.mp4

# 2. ASR 转录
asr-whisper transcribe /tmp/video.mp4 --model base

# 3. 生成讲义（officecli skill）
officecli docx create notes.docx
```

## 开发

```bash
# 安装开发依赖
uv sync --extra dev

# 运行测试
pytest

# 格式化
ruff format asr_cli.py
```

## 依赖

| 包 | 说明 |
|----|------|
| `faster-whisper` | ASR 推理引擎（CTranslate2 加速） |
| `av` | PyAV 音频解码，不依赖 ffmpeg |
| `numpy` | 重采样和音频处理 |

---

MIT License © shin-nosuke