#!/usr/bin/env python3
"""
ASR Whisper CLI — 本地 faster-whisper 语音转写
================================================
封装 faster-whisper tiny 模型，开箱即用，无需配置。

用法:
    asr-whisper transcribe <音频文件> [--output <目录>]
    asr-whisper transcribe <音/视频文件> [--output <目录>]
    asr-whisper download-model <model>
    asr-whisper --version

依赖:
    faster-whisper, av (PyAV)

模型说明:
    tiny    ~39MB  速度最快，英文/数字场景
    base    ~74MB  中文推荐，准确率高
    small   ~244MB 高质量需求
    medium  ~769MB 精度最高，CPU 慢

安装后首次运行自动下载模型到 ~/.cache/huggingface/
"""

import os
import re
import sys
import json
import glob
import argparse
import tempfile
import subprocess
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

# ---- 内部导入（支持 uv pip 安装）----
try:
    from faster_whisper import WhisperModel
except ImportError:
    # 尝试从环境变量指向的 venv 加载
    venv_python = os.environ.get("ASR_VENV_PYTHON")
    if venv_python and Path(venv_python).exists():
        os.execv(venv_python, [venv_python, __file__] + sys.argv[1:])
    raise ImportError("需要 faster-whisper: pip install faster-whisper")

# ============== 常量 ==============
DEFAULT_MODEL = "tiny"           # 开箱即用默认用 tiny，够快
CHINESE_MODEL = "base"           # 中文推荐模型
SUPPORTED_EXTS = {".mp4", ".mkv", ".avi", ".mov", ".flv", ".wmv",
                  ".mp3", ".wav", ".m4a", ".ogg", ".flac", ".aac",
                  ".ts", ".webm", ".mpg", ".mpeg"}

# ============== SRT 工具 ==============

def format_srt_time(seconds: float) -> str:
    """秒数 → SRT 时间格式 HH:MM:SS,mmm"""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds - int(seconds)) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_srt(segments: list, output_path: str):
    lines = []
    for i, seg in enumerate(segments, 1):
        start = format_srt_time(seg["start"])
        end = format_srt_time(seg["end"])
        text = seg["text"].strip()
        lines.append(f"{i}\n{start} --> {end}\n{text}\n")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def write_txt(segments: list, output_path: str):
    lines = [seg["text"].strip() for seg in segments if seg["text"].strip()]
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def write_json(segments: list, output_path: str):
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(segments, f, ensure_ascii=False, indent=2)


# ============== 音频提取 ==============

def extract_audio(video_path: str, output_wav: str, target_sr: int = 16000) -> bool:
    """从视频/音频提取 WAV（PyAV 解码 + numpy 重采样）

    不依赖外部 ffmpeg 二进制，跨平台兼容。
    """
    print(f"  [ASR] 提取音频 (PyAV)...")
    try:
        import av
        import numpy as np
    except ImportError:
        print("  [ASR] 缺少依赖: av (PyAV)")
        print("  [ASR] 安装: pip install av")
        return False

    try:
        container = av.open(video_path)
        audio_stream = container.streams.audio[0]
        src_sr = audio_stream.sample_rate
        src_channels = audio_stream.channels

        # 收集所有 PCM
        pcm_chunks = []
        for packet in container.demux(audio_stream):
            for frame in packet.decode():
                arr = frame.to_ndarray()
                pcm_chunks.append(arr)

        if not pcm_chunks:
            print("  [ASR] 未找到音频流")
            return False

        all_pcm = np.concatenate(pcm_chunks, axis=1)
        total_samples = all_pcm.shape[1]

        # 转单声道
        if src_channels > 1:
            mono = all_pcm.mean(axis=0)
        else:
            mono = all_pcm[0]

        # 重采样
        if src_sr != target_sr:
            new_len = int(total_samples * target_sr / src_sr)
            indices = np.linspace(0, total_samples - 1, new_len)
            mono = np.interp(indices, np.arange(total_samples), mono).astype(np.float32)
        else:
            mono = mono.astype(np.float32)

        # 归一化 → int16 PCM
        peak = np.abs(mono).max()
        if peak > 0:
            mono = mono / peak * 32767
        pcm_int16 = mono.astype(np.int16)

        # 写 WAV
        import wave, struct
        with wave.open(output_wav, 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(target_sr)
            wf.writeframes(pcm_int16.tobytes())

        container.close()
        size_mb = Path(output_wav).stat().st_size / 1024 / 1024
        print(f"  [ASR] 音频提取完成: {size_mb:.1f} MB")
        return True

    except Exception as e:
        print(f"  [ASR] 音频提取失败: {e}")
        return False


def get_duration_ffprobe(path: str) -> float:
    """用 ffprobe 获取媒体时长（秒），失败返回 0"""
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries",
             "format=duration", "-of", "json", path],
            capture_output=True, text=True, timeout=30
        )
        data = json.loads(result.stdout)
        return float(data["format"]["duration"])
    except Exception:
        return 0.0


# ============== 核心转录 ==============

def load_model(model_name: str, device: str = "cpu", compute_type: str = "int8"):
    """加载 faster-whisper 模型"""
    print(f"  [ASR] 加载模型: {model_name} ({device}/{compute_type})...")
    return WhisperModel(model_name, device=device, compute_type=compute_type)


def transcribe(
    audio_path: str,
    model: WhisperModel,
    language: str = "zh",
    task: str = "transcribe",
    initial_prompt: str = "",
    beam_size: int = 5,
) -> tuple[list, dict]:
    """执行转录，返回 (segments, info)"""
    print(f"  [ASR] 开始转录 (语言: {language})...")

    segments_gen, info = model.transcribe(
        audio_path,
        language=language,
        beam_size=beam_size,
        vad_filter=True,
        vad_parameters=dict(min_silence_duration_ms=500),
        initial_prompt=initial_prompt if initial_prompt else None,
        task=task,
    )

    result = []
    for seg in segments_gen:
        result.append({
            "start": round(seg.start, 2),
            "end": round(seg.end, 2),
            "text": seg.text,
        })

    info_dict = {
        "duration": info.duration or 0,
        "language": info.language or language,
        "language_probability": info.language_probability or 0,
    }
    print(f"  [ASR] 转录完成: {len(result)} 段 / {info_dict['duration']:.1f}秒")
    return result, info_dict


# ============== 主流程 ==============

def process_file(
    input_path: str,
    output_dir: str = None,
    model_name: str = DEFAULT_MODEL,
    language: str = "zh",
    srt_only: bool = False,
    keep_wav: bool = False,
    task: str = "transcribe",
    device: str = "cpu",
    compute_type: str = "int8",
    initial_prompt: str = "",
) -> bool:
    """处理单个音频/视频文件"""
    input_path = Path(input_path)
    if not input_path.exists():
        print(f"  [ASR] 文件不存在: {input_path}")
        return False

    suffix = input_path.suffix.lower()
    is_media = suffix in SUPPORTED_EXTS

    if output_dir:
        output_dir = Path(output_dir)
    else:
        output_dir = input_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    stem = input_path.stem
    print()
    print(f"  [ASR] 输入: {input_path.name} ({suffix})")

    # Step 1: 音频提取（视频需要）
    wav_path = output_dir / f"{stem}_audio.wav"
    if is_media:
        ok = extract_audio(str(input_path), str(wav_path))
        if not ok:
            return False
        audio_to_transcribe = str(wav_path)
    else:
        # 音频文件直接使用
        audio_to_transcribe = str(input_path)

    # Step 2: 加载模型并转录
    try:
        model = load_model(model_name, device, compute_type)
    except Exception as e:
        print(f"  [ASR] 模型加载失败: {e}")
        return False

    segments, info = transcribe(
        audio_to_transcribe,
        model,
        language=language,
        task=task,
        initial_prompt=initial_prompt,
    )

    if not segments:
        print("  [ASR] 无转录结果")
        return False

    # Step 3: 保存结果
    base_name = stem.replace("_full", "").replace("_audio", "")
    srt_path = output_dir / f"{base_name}.srt"
    txt_path = output_dir / f"{base_name}.txt"
    json_path = output_dir / f"{base_name}.json"

    write_srt(segments, str(srt_path))
    print(f"  [ASR] 保存: {srt_path}")

    if not srt_only:
        write_txt(segments, str(txt_path))
        print(f"  [ASR] 保存: {txt_path}")
        write_json(segments, str(json_path))
        print(f"  [ASR] 保存: {json_path}")

    # 清理临时 WAV
    if is_media and not keep_wav and wav_path.exists():
        wav_path.unlink()
        print(f"  [ASR] 清理临时文件")

    print(f"  [ASR] 完成: {input_path.name}")
    print(f"  [ASR]   时长: {info['duration']:.0f}秒 | 语言: {info['language']} ({info['language_probability']:.0%})")
    return True


# ============== CLI ==============

def cmd_transcribe(args):
    """transcribe 子命令"""
    files = []
    if args.batch:
        matched = sorted(glob.glob(args.batch))
        if not matched:
            print(f"  [ASR] 未找到匹配文件: {args.batch}")
            sys.exit(1)
        files = matched
    elif args.video:
        files = [args.video]
    else:
        print("  [ASR] 错误: 请指定文件路径或 --batch 模式")
        sys.exit(1)

    if args.workers > 1 and len(files) > 1:
        print(f"  [ASR] 批量处理: {len(files)} 个文件 (并发 {args.workers})")
        results = []
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futures = {
                ex.submit(
                    process_file,
                    f, args.output, args.model, args.lang,
                    args.srt_only, args.keep_wav, args.task,
                    args.device, args.compute_type, args.initial_prompt,
                ): f for f in files
            }
            for future in as_completed(futures):
                f = futures[future]
                try:
                    ok = future.result()
                    results.append((f, ok))
                except Exception as e:
                    print(f"  [ASR] {f}: {e}")
                    results.append((f, False))
        ok_count = sum(1 for _, ok in results if ok)
        print(f"\n  [ASR] 批量完成: {ok_count}/{len(files)} 成功")
        sys.exit(0 if ok_count == len(files) else 1)
    else:
        all_ok = True
        for f in files:
            ok = process_file(
                f, args.output, args.model, args.lang,
                args.srt_only, args.keep_wav, args.task,
                args.device, args.compute_type, args.initial_prompt,
            )
            if not ok:
                all_ok = False
        sys.exit(0 if all_ok else 1)


def cmd_download_model(args):
    """download-model 子命令：预下载模型"""
    print(f"  [ASR] 正在下载模型: {args.model} ...")
    try:
        WhisperModel(args.model, device="cpu", compute_type="int8")
        print(f"  [ASR] 模型下载完成: {args.model}")
    except Exception as e:
        print(f"  [ASR] 下载失败: {e}")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(
        prog="asr-whisper",
        description="本地 ASR 语音转写 — faster-whisper 封装，开箱即用",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    # transcribe
    tp = sub.add_parser("transcribe", help="转录音频/视频文件")
    tp.add_argument("video", nargs="?", help="音频/视频文件路径")
    tp.add_argument("--output", "-o", help="输出目录 (默认: 同目录)")
    tp.add_argument("--model", "-m", default=DEFAULT_MODEL,
                    choices=["tiny", "base", "small", "medium"],
                    help=f"Whisper 模型 (默认: {DEFAULT_MODEL})")
    tp.add_argument("--lang", "-l", default="zh", help="语言代码 (默认: zh)")
    tp.add_argument("--srt-only", action="store_true", help="只生成 SRT")
    tp.add_argument("--keep-wav", action="store_true", help="保留中间 WAV 文件")
    tp.add_argument("--task", default="transcribe", choices=["transcribe", "translate"],
                    help="transcribe=转写, translate=翻译为英文")
    tp.add_argument("--device", default="cpu", choices=["cpu", "cuda"],
                    help="运行设备 (默认: cpu)")
    tp.add_argument("--compute", default="int8",
                    choices=["int8", "int8_float16", "float16", "float32"],
                    help="计算精度 (默认: int8)")
    tp.add_argument("--initial-prompt", help="给模型的提示词，改善专有名词识别")
    tp.add_argument("--batch", help="批量模式: glob 模式，如 '*.mp4'")
    tp.add_argument("--workers", type=int, default=2, help="批量并发数 (默认: 2)")

    # download-model
    dm = sub.add_parser("download-model", help="预下载 Whisper 模型")
    dm.add_argument("model", nargs="?", default="tiny",
                    choices=["tiny", "base", "small", "medium"],
                    help="模型名称 (默认: tiny)")

    args = parser.parse_args()

    if args.cmd == "transcribe":
        cmd_transcribe(args)
    elif args.cmd == "download-model":
        cmd_download_model(args)


if __name__ == "__main__":
    main()