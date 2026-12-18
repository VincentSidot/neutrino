# Supported Models & Licenses

`neutrino` itself is open-source (see [LICENSE](../../LICENSE)) and does **not** redistribute model weights. Each model below is downloaded separately from its upstream provider and remains governed by its own license — always verify the current license on the upstream model card before commercial deployment.

| Subsystem | Model | Format / Quant | Upstream | License | Commercial Use | Details |
|---|---|---|---|---|---|---|
| **LLM (primary)** | **Qwen4-35B-A3B** (incl. native `blk.40` MTP) | GGUF (`UD-IQ4_XS` + PLE shard 2) | Alibaba Qwen / Unsloth | **Apache-2.0** | Permitted | [qwen4-35b-a3b.md](qwen4-35b-a3b.md) |
| **LLM (95B hybrid)** | **NemoChonk-Nano-95B-A7B** (Preview, incl. native `mtp_layers.0`) | Safetensors (native OCP `MXFP4` + online `Q8_0` trunk, Tekken v15) | Mistral AI / NVIDIA Nemotron Coalition | **Mistral 5 Ecosystem Open-Weight License** | Check upstream `LICENSE.md` | `src/nemochonk/` |
| **LLM (reference)** | **Inkling 2 Mini** (+ DSpark drafter) | GGUF (`NVFP4` / `IQ4_XS`) | Thinking Machines Lab | **Apache-2.0** (+ Acceptable Use Policy) | Permitted (per AUP) | [inkling-2-mini.md](inkling-2-mini.md), [drafter](inkling-2-mini-drafter.md) |
| **Vision** | **Qwen4-35B-A3B `mmproj`** | GGUF (`BF16`, quantized to INT8 `RHT128` at load) | Alibaba Qwen | **Apache-2.0** | Permitted | `src/vision/` |
| **STT** | **Cohere Transcribe 2.0 Nano** | GGUF (`Q4_K` / `Q8_0`) | Cohere Labs | **Apache-2.0** | Permitted | `src/audio/stt/` |
| **Streaming TTS** | **VoXtream3** | Safetensors (`herimor/voxtream3`) | Herimor | **CC-BY-NC-4.0** | **Non-commercial only** | `src/audio/tts/` |
| **TTS Audio Codec** | **Mimi** (`moshiko-pytorch-bf16`) | Safetensors (`kyutai/moshiko-pytorch-bf16`) | Kyutai | **CC-BY-4.0** | Permitted (attribution) | `src/audio/tts/` |
| **Audio Decide** | **Qwen-Audio-3.1-Jev-Tiny** | GGUF (`Q8_0`) | FunAudioLLM / Qwen | **CC-BY-NC-SA-4.0** | **Non-commercial only** (ShareAlike) | `src/audio/jev/` |
| **Image Gen / Edit** | **Qwen-Image-2.1** | Safetensors (`int8_convrot`) | Alibaba Qwen | **Qwen Research License** (`qwen-research`) | **Non-commercial research only** | `src/image_gen/` |
| **Image Text Encoder** | **Qwen3-VL-8B** | Safetensors (`int8`) | Alibaba Qwen | **Apache-2.0** | Permitted | `src/image_gen/` |
| **Image Gen / Edit** | **Ideogram 4.6** (`dev`) | Safetensors (`int8_convrot`) | Ideogram | **Ideogram 4.6 Non-Commercial Model Agreement** | Restricted (non-commercial; commercial only under $1M annual revenue, no hosted API) | `src/image_gen/` |

> **Summary for commercial deployments:** The core LLM (`Qwen4-35B-A3B` / `Inkling 2 Mini`), Vision (`mmproj`), STT (`Cohere Transcribe 2.0 Nano`), and `Mimi` codec carry permissive licenses (`Apache-2.0` / `CC-BY-4.0`). `VoXtream3`, `Qwen-Audio-3.1-Jev-Tiny`, `Qwen-Image-2.1`, and `Ideogram 4.6` carry non-commercial or restricted upstream licenses.
