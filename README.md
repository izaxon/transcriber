# Local Whisper Transcription

Transcribe large `.m4a` audio files locally using OpenAI Whisper and Python.

The script converts a large audio file into smaller WAV chunks, transcribes each chunk locally, and writes combined transcript output as:

* `.txt`
* `.srt`
* `.json`

## Requirements

* Python 3.10 or newer
* FFmpeg installed and available on your `PATH`
* Python dependencies from `requirements.txt`

## Install FFmpeg

### Windows with Chocolatey

```powershell
choco install ffmpeg
```

### Windows with Scoop

```powershell
scoop install ffmpeg
```

### Ubuntu / Debian / WSL

```bash
sudo apt update
sudo apt install ffmpeg
```

### macOS

```bash
brew install ffmpeg
```

Check that FFmpeg works:

```bash
ffmpeg -version
```

## Create a Python virtual environment

From the project folder:

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If activation is blocked, run:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

Then activate again:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Windows CMD

```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

### Linux / WSL / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
```

## Install Python dependencies

```bash
pip install -r requirements.txt
```

## `requirements.txt`

```txt
openai-whisper>=20240930
torch>=2.0.0
tqdm>=4.66.0
numpy>=1.24.0
```

For NVIDIA GPU/CUDA, install PyTorch from the official PyTorch CUDA wheel index instead of relying on the generic `torch` package.

Example for CUDA 12.1:

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install openai-whisper tqdm numpy
```

## Usage

Basic usage:

```bash
python transcribe_large_m4a.py "my_large_audio.m4a"
```

Swedish audio:

```bash
python transcribe_large_m4a.py "my_large_audio.m4a" --language sv
```

English audio:

```bash
python transcribe_large_m4a.py "my_large_audio.m4a" --language en
```

Use a better but slower model:

```bash
python transcribe_large_m4a.py "my_large_audio.m4a" --language sv --model medium
```

Use a faster model:

```bash
python transcribe_large_m4a.py "my_large_audio.m4a" --language sv --model turbo
```

Force GPU:

```bash
python transcribe_large_m4a.py "my_large_audio.m4a" --language sv --model turbo --device cuda
```

Force CPU:

```bash
python transcribe_large_m4a.py "my_large_audio.m4a" --language sv --model small --device cpu
```

## Output

By default, output is written to:

```text
transcript_out/
```

For an input file named:

```text
meeting.m4a
```

the output files will be:

```text
transcript_out/meeting.txt
transcript_out/meeting.srt
transcript_out/meeting.json
```

## Useful options

```bash
python transcribe_large_m4a.py "audio.m4a" --help
```

Available options:

```text
--model           Whisper model: tiny, base, small, medium, large, turbo
--language        Language code, for example sv, en, de
--chunk-minutes   Chunk size in minutes
--out-dir         Output directory
--keep-chunks     Keep generated WAV chunks
--device          Force device: cuda or cpu
```

## Recommended model choices

For CPU-only machines:

```bash
--model small
```

For faster but lower-quality transcription:

```bash
--model base
```

For better quality on a strong machine:

```bash
--model medium
```

For NVIDIA GPU:

```bash
--model turbo --device cuda
```

## Example

```bash
python transcribe_large_m4a.py "recording.m4a" --language sv --model small --chunk-minutes 15 --out-dir transcript_out
```

This will:

1. Split `recording.m4a` into 15-minute WAV chunks.
2. Transcribe each chunk locally.
3. Combine the results.
4. Write `.txt`, `.srt`, and `.json` files to `transcript_out`.

## Troubleshooting

### `ffmpeg was not found on PATH`

Install FFmpeg and restart your terminal.

Check:

```bash
ffmpeg -version
```

### PowerShell cannot activate `.venv`

Run:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

Then:

```powershell
.\.venv\Scripts\Activate.ps1
```

### CUDA is not used

Check whether PyTorch sees your GPU:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

If it prints:

```text
False
```

install the CUDA-enabled PyTorch package from the official PyTorch installation selector.

### Out of memory

Use a smaller model:

```bash
--model base
```

or:

```bash
--model small
```

Reduce the chunk size:

```bash
--chunk-minutes 5
```

### Transcription is slow

Use a smaller model:

```bash
--model base
```

or use a GPU:

```bash
--device cuda
```

## Deactivate the virtual environment

```bash
deactivate
```
