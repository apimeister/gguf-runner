To download models from Hugging Face, use the `resolve/main/<filename>` pattern.

Examples:
- `wget https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/main/Qwen3-4B-Instruct-2507-Q4_K_M.gguf`
- `wget https://huggingface.co/unsloth/Qwen3-Coder-Next-GGUF/resolve/main/Qwen3-Coder-Next-Q4_K_M.gguf`

## MiniCPM-V 4.6 Thinking (text, tools, images)

```bash
wget https://huggingface.co/openbmb/MiniCPM-V-4.6-Thinking-gguf/resolve/main/MiniCPM-V-4_6-Thinking-Q6_K.gguf
wget -O mmproj-MiniCPM-V-4_6-Thinking-F16.gguf \
  https://huggingface.co/openbmb/MiniCPM-V-4.6-Thinking-gguf/resolve/main/mmproj-model-f16.gguf
```

The language model is 630 MB and the vision sidecar 1.1 GB. The sidecar's local name carries the
model name, which is how discovery pairs the two files in one directory.

## Qwen3-ASR 1.7B (speech to text)

```bash
wget https://huggingface.co/ggml-org/Qwen3-ASR-1.7B-GGUF/resolve/main/Qwen3-ASR-1.7B-Q8_0.gguf
wget https://huggingface.co/ggml-org/Qwen3-ASR-1.7B-GGUF/resolve/main/mmproj-Qwen3-ASR-1.7B-Q8_0.gguf
```

The audio sidecar sits next to the model file and is found by name.

## Face detector and face encoder

Face actions use two dedicated GGUFs passed with `--face-detector` and `--face-model`; they do not
use a language model. The project does not bundle them. `gguf-runner` converts the OpenCV
model-zoo ONNX files (YuNet is MIT-licensed, SFace is Apache-2.0):

```bash
wget https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx
wget https://huggingface.co/opencv/face_recognition_sface/resolve/main/face_recognition_sface_2021dec.onnx

gguf-runner --face-convert-onnx face_detection_yunet_2023mar.onnx --face-detector face-yunet-2023mar-f32.gguf
gguf-runner --face-convert-onnx face_recognition_sface_2021dec.onnx --face-model face-sface-2021dec-f32.gguf
```

`--face-detector` names the output for a YuNet file and `--face-model` the output for an SFace
file. The converted files are about 0.2 MB and 38.5 MB, and weights stay float32. The same ONNX
file gives the same GGUF bytes on every platform:

| File | SHA-256 |
|---|---|
| `face_detection_yunet_2023mar.onnx` | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` |
| `face-yunet-2023mar-f32.gguf` | `ae35c173212cfc2bc4dd06753d5fda11d59ca5de43464e20b7d013bff04d44c6` |
| `face_recognition_sface_2021dec.onnx` | `0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79` |
| `face-sface-2021dec-f32.gguf` | `54fcf8faf85433ccc3bfda6e159601c2ef495a435be240980f7dae9e37fc7f67` |

Renaming an ONNX file to `.gguf` is not sufficient; see [Face Recognition](face-recognition.md) for
the contracts.

## Speaker embedding model

Speaker recognition actions that consume audio use a dedicated `speaker_xvector` GGUF passed with
`--speaker-model`; they do not use the language model or a multimodal sidecar. Existing indexes and
exported embeddings can be queried or updated without loading that GGUF. The model in use is
SpeechBrain's VoxCeleb x-vector, `speechbrain/spkrec-xvect-voxceleb` (Apache-2.0), converted to the
`speaker_xvector` layout: five TDNN layers over 24 mel bins at 16 kHz, statistics pooling, and one
segment layer that yields a 512-dimensional vector, 16.8 MB as F32, with its thresholds in the
GGUF metadata. A compatible model implements the metadata, tensor, and audio-frontend contract
documented in [Speaker Recognition](speaker-recognition.md).

Renaming an ONNX, ECAPA-TDNN, or other speaker model to `.gguf` is not sufficient. Its weights must
be converted to the documented `speaker_xvector` layout, and its training frontend must match the
runner's frontend. Keep the exact GGUF file used for enrollment: the profile index records its
fingerprint and rejects a different model.

## Qwen3-VL `mmproj` (vision encoder)

Qwen3-VL GGUF is split into two artifacts:
- LLM (`Qwen3VL-...*.gguf`)
- vision encoder sidecar (`mmproj-...*.gguf`)

For multimodal image/video use, download both.

Official Qwen repos:
- `https://huggingface.co/Qwen/Qwen3-VL-30B-A3B-Instruct-GGUF`
- `https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF`

Example downloads (30B Instruct):
- `wget https://huggingface.co/Qwen/Qwen3-VL-30B-A3B-Instruct-GGUF/resolve/main/Qwen3VL-30B-A3B-Instruct-Q4_K_M.gguf`
- `wget https://huggingface.co/Qwen/Qwen3-VL-30B-A3B-Instruct-GGUF/resolve/main/mmproj-Qwen3VL-30B-A3B-Instruct-Q8_0.gguf`

Example downloads (2B Instruct):
- `wget https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF/resolve/main/Qwen3VL-2B-Instruct-Q4_K_M.gguf`
- `wget https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF/resolve/main/mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf`

Placement:
- Place the `mmproj` file in the same directory as the model file.
- `gguf-runner` auto-discovers local `mmproj*.gguf` sidecars (no extra CLI flag).

## Qwen3.5 `mmproj` (vision encoder)

Qwen3.5 GGUF multimodal use also requires a sidecar:
- LLM (`Qwen3.5-...*.gguf`)
- vision encoder sidecar (`mmproj-Qwen3.5-...*.gguf`)

Example repo:
- `https://huggingface.co/unsloth/Qwen3.5-2B-GGUF`

Example downloads:
- `wget https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/Qwen3.5-2B-Q4_K_M.gguf`
- `wget https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/mmproj-Qwen3.5-2B-F16.gguf`

Notes:
- Use a same-family pair (`Qwen3.5` text model with `Qwen3.5` mmproj). Do not mix `Qwen3-VL` and `Qwen3.5` sidecars.
- Place the sidecar in the same directory as the model; discovery is automatic.

## Gemma3 `mmproj` (vision encoder)

Gemma3 GGUF multimodal use also requires a sidecar:
- LLM (`gemma-3-...*.gguf`)
- vision encoder sidecar (`mmproj-gemma-3-...*.gguf`, `clip.projector_type=gemma3`)

Notes:
- Use a same-checkpoint pair (for example, `gemma-3-4b-it` text model with `mmproj-gemma-3-4b-it` sidecar).
- Place the sidecar in the same directory as the model; discovery is automatic.
