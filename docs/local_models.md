# Running RadContour with a model on your own hardware

With a local model server, the scan, the rendered slices and the model's replies never leave your machine or network.
Any server that speaks the OpenAI Chat Completions API with image input works: vLLM, SGLang, Ollama, LM Studio,
llama.cpp (`llama-server`), Hugging Face TGI.

```bash
radcontour segment scan.nii.gz -p liver --base-url http://localhost:8000/v1                   # the server's first model
radcontour segment scan.nii.gz -p liver --base-url http://localhost:8000/v1 --model <name>     # a specific one
```

`--base-url` alone selects the local provider. `RADCONTOUR_BASE_URL` sets a default URL (used with
`--provider local`), and `RADCONTOUR_API_KEY` is sent if your server needs a key.

## What the server must handle

| need | why | if your server cannot |
|---|---|---|
| many images per request | a coarse localization call holds up to 50 images, a fine one up to 24, a contour call up to 16 | `--max-images N` splits the work into calls of at most N images |
| a long context | images plus captions; 30K to 60K tokens per call is common | raise the context length (`--max-model-len` in vLLM) or lower `--max-images` |
| long replies | outlines of 8 keyframes, plus reasoning on thinking models | `--max-tokens` (default 16000 for local servers) |

The reasoning-effort field is not sent to local servers (many reject it); force it with `--send-effort yes`.
Inline reasoning between `<think>` tags is removed from replies.

## Recipes

**vLLM** (Linux, NVIDIA GPU):

```bash
pip install vllm
vllm serve <hf-vision-model> --limit-mm-per-prompt '{"image": 64}' --max-model-len 65536
radcontour segment scan.nii.gz -p liver --base-url http://localhost:8000/v1
```

**Ollama** (Windows, macOS, Linux):

```bash
ollama pull <vision-model>
radcontour segment scan.nii.gz -p liver --base-url http://localhost:11434/v1 --model <vision-model> --max-images 16
```

**LM Studio**: load a vision model, start the server (Developer tab), then
`--base-url http://localhost:1234/v1 --model <model id shown in LM Studio>`.

**A server elsewhere on your network** (for example a GPU machine run by your research computing team): use its
address, e.g. `--base-url http://gpu-server.hospital.local:8000/v1`.

## Coordinates: check a new model first

Models write coordinates in one of two ways: in pixels of the image, or on a normalized 0-1000 grid (Gemini, Gemma,
Qwen-VL and several others). RadContour guesses from the model name. To check, run:

```bash
radcontour calibrate --base-url http://localhost:8000/v1 --model <name>
```

It draws ellipses at known places, asks for their boxes both ways (four small calls), prints the box IoU of each and
tells you which `--coords pixel|grid` to use. An IoU above 0.9 is good; below 0.7 the model will not localize well.

## What accuracy to expect

Accuracy follows the backbone. In the paper's backbone study (10 pelvic CT volumes, Dice x100), the best cloud models
reach 86 to 89, while the open-weight models we tested through an API reached 52 (GLM 5.3 Flash), 42 (Qwen3.8 27B),
41 (Qwen3.5 397B) and 33 or lower for smaller ones. Use the largest vision model your hardware runs, start with a scan
where you know the answer, and review results carefully. The `fast` preset (`--preset fast`) lowers the number of
calls by about a third.

## Troubleshooting

- **HTTP 400 / 413 / "too many images"**: lower `--max-images` (try 16, then 8).
- **Context length exceeded**: raise the server's context length, or lower `--max-images`.
- **Empty or cut-off replies**: raise `--max-tokens` (and the server's limit); thinking models spend tokens on reasoning.
- **Boxes in the wrong place**: run `radcontour calibrate` and pass the suggested `--coords`.
- **Slow**: calls for different targets run in parallel (`RADCONTOUR_MAX_CONCURRENT`, default 8); a single GPU
  server may serve them one by one.
