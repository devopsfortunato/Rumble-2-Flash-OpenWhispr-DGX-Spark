# Credits

This repository is a self-contained serving recipe, OpenWhispr integration toolkit, and verification harness. Almost everything that makes it work was built by others. Its own work is licensed under the Apache License, Version 2.0 ([`LICENSE`](LICENSE)).

## Model

- **[Reson8/Rumble-2-Flash](https://huggingface.co/Reson8/Rumble-2-Flash)** by Reson8: the 0.5B `Qwen3-ASR` multilingual speech-to-text model (45 languages, native `<digits>`, `<nofiller>`, and `<noverbatim>` control tokens). Apache-2.0.
- **[Qwen3-ASR](https://huggingface.co/Qwen)** by the Qwen team: the underlying `Qwen3ASRForConditionalGeneration` architecture and processor support in Hugging Face `transformers`. Apache-2.0.

## Client

- **[OpenWhispr](https://github.com/OpenWhispr/openwhispr)** by the OpenWhispr contributors: the desktop voice dictation, live meeting note recording (with local AEC and speaker separation), local semantic search (MiniLM + Qdrant), and CLI bridge application.

## Optional Integrations

- **[LiteLLM](https://github.com/BerriAI/litellm)**: optional OpenAI-compatible gateway; an example entry for `rumble-2-flash` is in `litellm/rumble-entry.yaml`.
- Any OpenAI-compatible local LLM server for note generation, such as [Ollama](https://ollama.com), [vLLM](https://github.com/vllm-project/vllm), [llama.cpp](https://github.com/ggml-org/llama.cpp) (`llama-server`), or [LM Studio](https://lmstudio.ai).

## Runtime & Container

- **NVIDIA**: the [PyTorch container](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/pytorch) (`nvcr.io/nvidia/pytorch:26.07-py3`) the image is based on.
- **Hugging Face `transformers`**, **FastAPI**, **Uvicorn**, **FFmpeg**, and **libsndfile**: audio decoding, batching, and HTTP serving inside the container.
