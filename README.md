# gguf-runner

`gguf-runner` runs GGUF models on the CPU, in pure Rust. It is a library that puts text, vision,
speech, and face models inside a Rust program, and a command-line tool built on the same engine.

Weights are memory-mapped from a file or from bytes compiled into the binary. Inference uses the
CPU's vector instructions (NEON on AArch64; AVX2, AVX-VNNI, and AVX-512 on x86-64, chosen at
runtime), so a model runs wherever the binary runs: offline, with the data staying on the machine.

## Models

### In use

The engine is developed and tuned against this set:

| Capability | Model | Files | Source |
|---|---|---|---|
| Text, tool calls, image understanding | MiniCPM-V 4.6 Thinking (Q6_K) | `MiniCPM-V-4_6-Thinking-Q6_K.gguf` (630 MB), `mmproj-model-f16.gguf` (1.1 GB) | [openbmb/MiniCPM-V-4.6-Thinking-gguf](https://huggingface.co/openbmb/MiniCPM-V-4.6-Thinking-gguf) |
| Speech to text | Qwen3-ASR 1.7B (Q8_0) | `Qwen3-ASR-1.7B-Q8_0.gguf`, `mmproj-Qwen3-ASR-1.7B-Q8_0.gguf` | [ggml-org/Qwen3-ASR-1.7B-GGUF](https://huggingface.co/ggml-org/Qwen3-ASR-1.7B-GGUF) |
| Speaker recognition | x-vector, VoxCeleb | `speaker-xvector.gguf` (17 MB) | [speechbrain/spkrec-xvect-voxceleb](https://huggingface.co/speechbrain/spkrec-xvect-voxceleb), converted to the `speaker_xvector` layout |
| Face detection | YuNet 2023mar | `face-yunet-2023mar-f32.gguf` (0.2 MB) | [opencv/face_detection_yunet](https://huggingface.co/opencv/face_detection_yunet), converted with `--face-convert-onnx` |
| Face embeddings | SFace 2021dec | `face-sface-2021dec-f32.gguf` (38.5 MB) | [opencv/face_recognition_sface](https://huggingface.co/opencv/face_recognition_sface), converted with `--face-convert-onnx` |

A sidecar (`mmproj*.gguf`) sits next to its model file and is found by name.

### Language and vision models tested

Every model here has run through the engine. ✅ marks the inputs that were exercised, and the last
column names the hosts with a recorded benchmark in [docs/performance.md](docs/performance.md).

| Model | Family | Text | Images | Benchmarked on |
|---|---|---|---|---|
| `MiniCPM-V-4_6-Thinking-Q6_K.gguf` | MiniCPM-V 4.6 | ✅ | ✅ | 8700GE |
| `MiniCPM-V-4_6-Q4_K_M.gguf` | MiniCPM-V 4.6 | ✅ | ✅ | M5 |
| `SmolVLM-256M-Instruct-Q4_0.gguf` | SmolVLM (Idefics3) | ✅ | ✅ | |
| `Qwen3.5-0.8B-Q4_K_M.gguf` | Qwen3.5 | ✅ | ✅ | M2, M4, M5, N150, 8700GE |
| `Qwen3.5-2B-Q4_K_M.gguf` | Qwen3.5 | ✅ | ✅ | M2, M4, M5, N150, 8700GE |
| `Qwen3.5-35B-A3B-Q4_K_M.gguf` | Qwen3.5 MoE | ✅ | ✅ | M4 |
| `Qwen3-VL-2B-Instruct-Q4_K_M.gguf` | Qwen3-VL | | ✅ | M4 |
| `Qwen3-VL-30B-A3B-Instruct-Q4_K_M.gguf` | Qwen3-VL MoE | | ✅ | M4 |
| `Qwen3-0.6B-Q4_K_M.gguf` | Qwen3 | ✅ | | M4, N150, i5-1340P, Ultra 125H, 8700GE |
| `Qwen3-4B-Instruct-2507-Q4_K_M.gguf` | Qwen3 | ✅ | | M4, N150, i5-1340P, i5-13600K, Ultra 125H, 8700GE |
| `Qwen3-30B-A3B-Instruct-2507-Q4_K_S.gguf` | Qwen3 MoE | ✅ | | M4, N150, Ultra 125H, 8700GE |
| `Qwen3-235B-A22B-Instruct-2507-Q4_K_M.gguf` | Qwen3 MoE | ✅ | | 8700GE |
| `Qwen3-Coder-Next-Q4_K_M.gguf` | Qwen3 Next | ✅ | | M4, N150, Ultra 125H, 8700GE |
| `Qwen2.5-Coder-14B-Instruct-Q4_K_M.gguf` | Qwen2 | ✅ | | M4, i5-1340P |
| `gemma-3-4b-it-Q4_K_M.gguf` | Gemma 3 | ✅ | ✅ | M2, M4, i5-1340P, i5-13600K, 8700GE |
| `gemma-3-4b-it-qat-Q4_K_M.gguf` | Gemma 3 (QAT) | ✅ | ✅ | M5 |
| `Meta-Llama-3-8B-Instruct-Q4_K_M.gguf` | Llama 3 | ✅ | | M4, i5-1340P, i5-13600K, 8700GE |
| `Bonsai-1.7B-Q1_0.gguf` | Qwen3, 1-bit weights | ✅ | | tool-calling study in [docs/embedded-tools.md](docs/embedded-tools.md) |

Hosts: M2, M4, and M5 are Apple laptops; N150, i5-1340P, i5-13600K, and Ultra 125H are Intel
machines; 8700GE is an AMD Ryzen 7 PRO 8700GE. For tool calling, the 2B class and larger complete
the agent loop; the comparison is in [docs/embedded-tools.md](docs/embedded-tools.md). The
regression harness's smoke manifest (`regression/manifests/smoke-models.txt`) names four Mistral
models: Devstral Small 2507, Magistral Small 2507, and Ministral 3 at 3B and 14B.

### Speech, speaker, face, and embedding models

| Model | Purpose | Measured |
|---|---|---|
| `Qwen3-ASR-1.7B-Q8_0.gguf` | Speech to text | Audio pipeline on M5 in [docs/performance.md](docs/performance.md) |
| `Qwen3-ASR-0.6B-Q8_0.gguf` | Speech to text, smaller | |
| `speaker-xvector.gguf` (SpeechBrain VoxCeleb x-vector) | Speaker embeddings, identification, diarization | |
| `face-yunet-2023mar-f32.gguf` | Face detection | Within 0.001 pixels of OpenCV's reference ([docs/face-recognition.md](docs/face-recognition.md)) |
| `face-sface-2021dec-f32.gguf` | Face embeddings | Within 2e-6 per vector component of OpenCV's reference |
| `nomic-embed-text-v1.5.Q4_K_M.gguf` | Text embeddings for retrieval | [docs/rag.md](docs/rag.md) |

The loader reads the quantizations F32, F16, BF16, Q4_0 to Q8_0, Q2_K to Q6_K, and IQ4_NL.
[docs/features.md](docs/features.md) lists the families and tensor types and
[docs/downloading-models.md](docs/downloading-models.md) the download and conversion commands.

## Library

```toml
[dependencies]
gguf-runner = { git = "https://github.com/apimeister/gguf-runner.git", branch = "main" }
serde_json = "1"
```

`tag = "<release>"` in place of `branch` pins a release.

### Text

```rust
use gguf_runner::EmbeddedRuntime;
use std::path::Path;

let mut runtime = EmbeddedRuntime::load_from_file(Path::new("MiniCPM-V-4_6-Thinking-Q6_K.gguf"))?;
runtime.use_hidden_think_mode().set_context_size(8192);

let answer = runtime.generate_collect(&[], "What is a GGUF file?", "You are a concise assistant.")?;
println!("{answer}");
```

A runtime is loaded once and reused. Conversation history is a slice of `(user, assistant)` pairs
that the caller keeps; the runtime applies the model's chat template and trims to the context size.
Decoding is greedy by default, so the same input gives the same output; `set_temperature`,
`set_top_k`, `set_top_p`, `set_repeat_penalty`, and `set_sampling_seed` select sampling.

Reasoning models think before they answer. `use_hidden_think_mode` keeps the reasoning out of the
output and `set_hidden_think_token_cap` bounds it; `use_no_think_mode` skips it.

### Tools and streaming

A tool is a name, a description, an optional JSON Schema for its arguments, and a function:

```rust
use gguf_runner::Tool;
use serde_json::{Value, json};

struct Weather;

impl Tool for Weather {
    fn name(&self) -> &str {
        "get_weather"
    }
    fn description(&self) -> &str {
        "Current weather for a city."
    }
    fn parameters(&self) -> Option<String> {
        Some(r#"{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}"#.into())
    }
    fn call(&mut self, args: &Value) -> Result<Value, String> {
        Ok(json!({ "city": args["city"], "temperature": "22 °C", "condition": "sunny" }))
    }
}

let mut history = Vec::new();
let mut weather = Weather;
let stats = runtime.generate_with_tools_streaming(
    &mut history,
    "What is the weather in Paris?",
    "You are a helpful assistant.",
    &mut [&mut weather],
    8, // tool calls per request
    |token| print!("{token}"),
)?;
eprintln!("{} prompt tokens, {} generated", stats.prefill_tokens, stats.decode_tokens);
```

The runtime asks the model for the tool-call shape its chat template defines, runs the calls, feeds
the results back, and passes the final answer to the callback token by token. Each turn, with its
tool calls and results, is appended to `history`. [docs/embedded-tools.md](docs/embedded-tools.md)
covers the protocol.

### Images

```rust
let image = Path::new("photo.jpg");
let description = runtime.generate_with_image(image, "Describe this image in two sentences.", "")?;
let text = runtime.generate_with_image(image, "Which text is visible in this image?", "")?;
```

The vision sidecar loads with the first image. MiniCPM-V sees a large image as an overview plus a
grid of detail views, so small text stays readable. The runtime keeps the encoded views of the
image it saw last: the second question about `photo.jpg` reuses them and goes straight to the
language model.

### Speech to text

```rust
let mut asr = EmbeddedRuntime::load_from_file(Path::new("Qwen3-ASR-1.7B-Q8_0.gguf"))?;
let result = asr.transcribe_audio(
    Path::new("meeting-segment.wav"),
    "Project names: Everlock, Balder", // context: names and terms to expect
    Some("German"),                    // language; None lets the model detect it
)?;
println!("[{}] {}", result.language, result.transcript);
```

Input is RIFF/WAVE with integer PCM or IEEE float samples at any sample rate and channel count;
the runtime resamples to 16 kHz. One runtime transcribes any number of files. One call yields up
to 512 tokens of transcript, which fits segments of about 15 seconds cut at pauses; that segment
length also keeps the cost per second of audio flat. A forced language keeps short interjections
in that language, and the context string steers the spelling of names.

### Speaker recognition

```rust
use gguf_runner::SpeakerRuntime;

let speakers = SpeakerRuntime::load_from_file(Path::new("speaker-xvector.gguf"))?;
let index = Path::new("team.spkidx");

speakers.enroll_file(index, "alice", Path::new("alice.wav"), false)?;

let who = speakers.identify_file(index, Path::new("unknown.wav"))?;
match who.speaker_id {
    Some(id) => println!("{id} (score {:.2})", who.score.unwrap_or_default()),
    None => println!("unknown speaker"),
}

let meeting = speakers.diarize_file(Some(index), Path::new("meeting.wav"))?;
for segment in meeting.segments {
    println!("{:7.1}s to {:7.1}s  {}", segment.start_seconds, segment.end_seconds, segment.speaker_id);
}
```

The x-vector model turns a recording into a 512-dimensional voice vector; it runs on its own,
with no language model loaded.
A profile index keeps every enrolled recording and derives a quality-weighted profile per speaker,
so further recordings refine a profile. On top of that the runtime offers 1:1 verification,
open-set identification with an explicit "unknown", and diarization of a meeting recording into
speaker segments, with known speakers named from the index. `SpeakerIndexRuntime` works on an
index and exported vectors with the model unloaded. A voice match is an association between
recordings; [docs/speaker-recognition.md](docs/speaker-recognition.md) describes thresholds,
limits, and the model layout.

### Faces

```rust
use gguf_runner::{FaceDetector, FaceEncoder, FaceImage};

let detector = FaceDetector::load_from_file(Path::new("face-yunet-2023mar-f32.gguf"))?;
let encoder = FaceEncoder::load_from_file(Path::new("face-sface-2021dec-f32.gguf"))?;

let image = FaceImage::open(Path::new("group.jpg"))?;
for face in detector.detect(&image)? {
    let embedding = encoder.embed(&image, &face)?;
    println!("face at {:?}: {} values", face.bbox, embedding.vector.len());
}
```

The detector returns a box, five landmarks, and a score per face; the encoder returns one
128-dimensional vector per face. Vectors of the same person are similar across images
(`FaceEmbedding::cosine_similarity`); grouping them into people is the caller's part.
[docs/face-recognition.md](docs/face-recognition.md) has the details.

### Inside one binary

Every loader has a `load_from_bytes` form that takes `&'static [u8]`, so `include_bytes!` ships a
model inside the executable:

```rust
static MODEL: &[u8] = include_bytes!("../models/MiniCPM-V-4_6-Thinking-Q6_K.gguf");
static MMPROJ: &[u8] = include_bytes!("../models/mmproj-MiniCPM-V-4_6-Thinking-F16.gguf");

let mut runtime = EmbeddedRuntime::load_from_bytes(MODEL)?;
runtime.load_mmproj_from_bytes(MMPROJ)?;
```

- **Several callers.** `fork()` gives a second handle on the loaded model for another thread. The
  weights stay in memory once; each handle has its own settings and each generation its own KV
  cache.
- **Threads.** Kernels run on the rayon pool the call runs in. `ThreadPool::install` gives a
  handle its own pool, which is how an interactive lane and a background lane stay apart. One
  thread per physical core is a good pool size ([docs/performance.md](docs/performance.md)).
- **Memory.** `set_context_size` sizes the KV cache; the model's own context length is the default.
- **Static prompts.** `render_prefill_cache` snapshots the state after a fixed system prompt, at
  build time for example, and `load_prefill_cache` restores it for every prompt that starts with
  that prefix.
- **Documents.** `load_rag_from_embedded_docs` builds a retrieval index from markdown with an
  embedding model, and `generate` then adds the matching passages to each prompt
  ([docs/rag.md](docs/rag.md)).

## Command line

### Install

A prebuilt binary from [GitHub Releases](https://github.com/apimeister/gguf-runner/releases):

```bash
tar -xzf gguf-runner-<tag>-linux-amd64.tar.gz
```

Or from source:

```bash
cargo install --git https://github.com/apimeister/gguf-runner
```

`gguf-runner --show-features` prints the CPU features the binary was compiled with and the ones it
detects at runtime.

### First run

```bash
wget https://huggingface.co/openbmb/MiniCPM-V-4.6-Thinking-gguf/resolve/main/MiniCPM-V-4_6-Thinking-Q6_K.gguf
wget -O mmproj-MiniCPM-V-4_6-Thinking-F16.gguf \
  https://huggingface.co/openbmb/MiniCPM-V-4.6-Thinking-gguf/resolve/main/mmproj-model-f16.gguf

gguf-runner --model ./MiniCPM-V-4_6-Thinking-Q6_K.gguf --prompt "hello"

gguf-runner --model ./MiniCPM-V-4_6-Thinking-Q6_K.gguf \
  --image ./photo.jpg --prompt "Describe this image."
```

### Modes

**Oneshot** (the default) runs one prompt, writes the answer to stdout, and exits. It fits scripts
and pipelines:

```bash
SUMMARY=$(gguf-runner --model model.gguf --prompt "Summarize: $(cat notes.txt)")
```

**REPL** (`--mode repl`) loads the model once and keeps a conversation with history. `--prompt`
sends a first message. A status bar shows token count, speed, and context use.

| Command | Effect |
|---|---|
| `/help` | Show the commands |
| `/model` | Print the model path |
| `/image <path>` | Attach an image to the next prompt |
| `/images`, `/clear-images` | List or remove attached images |
| `/clear` | Reset history and attachments |
| `/exit`, `/quit` | Leave; `Ctrl+C` and `Esc` do the same |

### Options

| Option | Meaning |
|---|---|
| `--mode oneshot\|repl` | One request, or an interactive session |
| `--max-tokens 256` | Upper bound on generated tokens |
| `--context-size 4096` | Tokens of prompt and history the model keeps |
| `--temperature 0.7` | Sampling randomness; `0` is greedy |
| `--threads 8` | Worker threads; the number of physical cores is a good value |
| `--think yes\|no\|hidden` | Show the reasoning (default), skip it, or reason without showing it; `--think-cap` bounds hidden reasoning |
| `--allowed-tools <list>` | Tool names, `all`, or `none`; oneshot defaults to `none`, REPL to `all` |
| `--show-tokens`, `--show-timings`, `--profiling`, `--debug` | Throughput, timing, per-stage profile, and debug output on stderr |

### Agent tools

The model can read and write files, list directories, and run shell commands that are on an
allowlist: `read_file`, `list_dir`, `write_file`, `mkdir`, `rmdir`, `shell_list_allowed`,
`shell_exec`, `shell_request_allowed`.

```bash
gguf-runner --model model.gguf --mode repl \
  --tool-root ./my-project \
  --allow-shell-command cargo --allow-shell-command git
```

`--tool-root` confines file access to a directory; the working directory is the default.
`GGUF_ALLOW_SHELL_COMMANDS=cargo,git` sets the same allowlist from the environment. Settings also
load from `~/.gguf-runner/config.toml` and, with precedence, `./.gguf-runner/config.toml`:

```toml
[tools]
write_file = false
rmdir = false

[shell.cmd]
cargo = "Rust build and test tool"
git = "Version control"
```

In the REPL, a plain question takes the direct chat path and a prompt that names files,
directories, or allowed commands takes the agent loop.

### Image batches

One model load serves a JSONL manifest of `{id, path, prompt, system_prompt?}` records:

```bash
gguf-runner --model ./MiniCPM-V-4_6-Thinking-Q6_K.gguf --image-batch ./images.jsonl > results.jsonl
```

Paths resolve from the manifest's directory. Results come one JSON object per line in input order;
a failed record carries `status:"error"`, the batch continues, and the exit status is nonzero.

### Speech to text

```bash
gguf-runner --model ./Qwen3-ASR-1.7B-Q8_0.gguf --audio ./speech.wav \
  --audio-language German --prompt "Project names: Everlock, Balder"
```

The transcript goes to stdout. `--prompt` is the context hint. Other containers convert first:

```bash
ffmpeg -i input.mp3 -ar 16000 -ac 1 -c:a pcm_s16le speech.wav
```

A recording of any length becomes a manifest of short segments, transcribed with one model load:

```json
{"id":"seg-001","path":"audio/seg-001.wav","language":"German","context":"Project names: Everlock, Balder"}
{"id":"seg-002","path":"audio/seg-002.wav"}
```

```bash
gguf-runner --model ./Qwen3-ASR-1.7B-Q8_0.gguf --audio-batch ./batch.jsonl \
  --context-size 1024 > results.jsonl
```

`--context-size` of about `13 * seconds + 700` covers the longest segment and keeps the KV cache
small.

### Speaker recognition

```bash
# A voice vector as JSON
gguf-runner --speaker-model ./speaker-xvector.gguf --speaker-embed --audio ./alice.wav

# Create or refine a profile
gguf-runner --speaker-model ./speaker-xvector.gguf --speaker-index ./team.spkidx \
  --speaker-enroll alice --audio ./alice.wav

# Who is this?
gguf-runner --speaker-model ./speaker-xvector.gguf --speaker-index ./team.spkidx \
  --speaker-identify --audio ./unknown.wav
```

`--speaker-embedding-input` takes vectors saved from `--speaker-embed` in place of audio, with the
model unloaded. Verification, profile management, and meeting diarization are in
[docs/speaker-recognition.md](docs/speaker-recognition.md).

### Faces

```bash
gguf-runner \
  --face-detector ./face-yunet-2023mar-f32.gguf \
  --face-model ./face-sface-2021dec-f32.gguf \
  --face-embed --image ./a.jpg --image ./b.png
```

Output is one JSON line per image with a box, five landmarks, a score, and the vector for every
face; `--face-detect` returns boxes and landmarks.

### Inspect a GGUF

```bash
cargo run --example gguf_dump -- --model ./model.gguf --dump-kv --dump-tensors
```

## Scope

- CPU inference on GGUF files
- One process, with every model and every step inside it
- A readable implementation

## Docs

- [docs/features.md](docs/features.md): model families, tensor types, platform support
- [docs/performance.md](docs/performance.md): measurements per host and kernel
- [docs/downloading-models.md](docs/downloading-models.md): download and conversion commands
- [docs/embedded-tools.md](docs/embedded-tools.md): tool calling from the library
- [docs/rag.md](docs/rag.md): retrieval over embedded documents
- [docs/speaker-recognition.md](docs/speaker-recognition.md): speaker embeddings, profiles, diarization
- [docs/face-recognition.md](docs/face-recognition.md): face detection and embeddings
- [docs/module-structure.md](docs/module-structure.md): module layout
- [docs/tokenizer-benchmark.md](docs/tokenizer-benchmark.md): tokenizer benchmark flow

Suggestions and PRs are welcome.
