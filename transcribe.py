import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from datetime import timedelta

import torch
import whisper


def check_ffmpeg() -> None:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "ffmpeg was not found on PATH. Install ffmpeg first, then restart your terminal."
        )


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True)


def split_audio(input_file: Path, chunks_dir: Path, chunk_minutes: int) -> list[Path]:
    chunks_dir.mkdir(parents=True, exist_ok=True)

    chunk_seconds = chunk_minutes * 60
    output_pattern = str(chunks_dir / "chunk_%05d.wav")

    # Convert to 16 kHz mono WAV chunks. This is what Whisper effectively wants.
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_file),
        "-map",
        "0:a:0",
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        "-f",
        "segment",
        "-segment_time",
        str(chunk_seconds),
        "-reset_timestamps",
        "1",
        output_pattern,
    ]

    run(cmd)

    chunks = sorted(chunks_dir.glob("chunk_*.wav"))
    if not chunks:
        raise RuntimeError("No audio chunks were created. Check that the input file has an audio stream.")

    return chunks


def format_ts(seconds: float) -> str:
    td = timedelta(seconds=max(0, seconds))
    total_ms = int(td.total_seconds() * 1000)
    hours = total_ms // 3_600_000
    minutes = (total_ms % 3_600_000) // 60_000
    secs = (total_ms % 60_000) // 1000
    millis = total_ms % 1000
    return f"{hours:02}:{minutes:02}:{secs:02},{millis:03}"


def write_srt(segments: list[dict], output_path: Path) -> None:
    lines = []
    for i, seg in enumerate(segments, start=1):
        text = seg["text"].strip()
        if not text:
            continue

        lines.append(str(i))
        lines.append(f"{format_ts(seg['start'])} --> {format_ts(seg['end'])}")
        lines.append(text)
        lines.append("")

    output_path.write_text("\n".join(lines), encoding="utf-8")


def transcribe_chunks(
    chunks: list[Path],
    model_name: str,
    language: str | None,
    chunk_minutes: int,
    device: str,
) -> tuple[str, list[dict]]:
    print(f"Loading Whisper model: {model_name} on {device}")
    model = whisper.load_model(model_name, device=device)

    all_text_parts: list[str] = []
    all_segments: list[dict] = []

    chunk_seconds = chunk_minutes * 60
    fp16 = device == "cuda"

    for index, chunk in enumerate(chunks):
        offset = index * chunk_seconds
        print(f"\nTranscribing {chunk.name} with offset {offset}s")

        result = model.transcribe(
            str(chunk),
            language=language,
            task="transcribe",
            fp16=fp16,
            verbose=False,
            temperature=0,
            condition_on_previous_text=False,
        )

        text = result.get("text", "").strip()
        if text:
            all_text_parts.append(text)

        for seg in result.get("segments", []):
            all_segments.append(
                {
                    "id": len(all_segments),
                    "start": float(seg["start"]) + offset,
                    "end": float(seg["end"]) + offset,
                    "text": seg["text"].strip(),
                }
            )

    return "\n\n".join(all_text_parts), all_segments


def main() -> int:
    parser = argparse.ArgumentParser(description="Transcribe a large .m4a file locally with Whisper.")
    parser.add_argument("input", help="Path to input audio file, e.g. recording.m4a")
    parser.add_argument("--model", default="small", help="Whisper model: tiny, base, small, medium, large, turbo")
    parser.add_argument("--language", default=None, help="Language code, e.g. en, sv, de. Omit for auto-detect.")
    parser.add_argument("--chunk-minutes", type=int, default=15, help="Chunk size in minutes.")
    parser.add_argument("--out-dir", default="transcript_out", help="Output directory.")
    parser.add_argument("--keep-chunks", action="store_true", help="Keep generated WAV chunks.")
    parser.add_argument("--device", default=None, help="Force device: cuda or cpu. Default: auto.")

    args = parser.parse_args()

    input_file = Path(args.input).expanduser().resolve()
    if not input_file.exists():
        raise FileNotFoundError(f"Input file not found: {input_file}")

    if args.chunk_minutes < 1:
        raise ValueError("--chunk-minutes must be >= 1")

    check_ffmpeg()

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    chunks_dir = out_dir / "_chunks"
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    try:
        chunks = split_audio(input_file, chunks_dir, args.chunk_minutes)

        full_text, segments = transcribe_chunks(
            chunks=chunks,
            model_name=args.model,
            language=args.language,
            chunk_minutes=args.chunk_minutes,
            device=device,
        )

        stem = input_file.stem
        txt_path = out_dir / f"{stem}.txt"
        srt_path = out_dir / f"{stem}.srt"
        json_path = out_dir / f"{stem}.json"

        txt_path.write_text(full_text + "\n", encoding="utf-8")
        write_srt(segments, srt_path)
        json_path.write_text(
            json.dumps(
                {
                    "input": str(input_file),
                    "model": args.model,
                    "language": args.language,
                    "segments": segments,
                    "text": full_text,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        print("\nDone.")
        print(f"TXT : {txt_path}")
        print(f"SRT : {srt_path}")
        print(f"JSON: {json_path}")

    finally:
        if not args.keep_chunks and chunks_dir.exists():
            shutil.rmtree(chunks_dir, ignore_errors=True)

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        raise SystemExit(130)