# Bonsai 8B MLX 1-bit demo

Tiny local REPL for `prism-ml/Bonsai-8B-mlx-1bit`.

This repo intentionally follows the smallest useful MLX path for this model:

```python
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_logits_processors, make_sampler

model, tokenizer = load("prism-ml/Bonsai-8B-mlx-1bit")
sampler = make_sampler(temp=0.35, top_p=0.9)
logits_processors = make_logits_processors(
    repetition_penalty=1.05,
    repetition_context_size=128,
)

for response in stream_generate(
    model,
    tokenizer,
    prompt=prompt,
    max_tokens=-1,
    sampler=sampler,
    logits_processors=logits_processors,
):
    print(response.text, end="", flush=True)
```

## Requirements

- Apple Silicon
- Full Xcode app selected as the active developer directory
- Metal Toolchain installed
- `uv`

If MLX fails with a Metal compiler error, run:

```bash
sudo xcode-select --switch /Applications/Xcode.app/Contents/Developer
sudo xcodebuild -license accept
xcodebuild -runFirstLaunch
xcodebuild -downloadComponent MetalToolchain
```

## Run

```bash
make start
```

Type prompts at `Prompt:`. Press `Ctrl-C` to stop generation or `Ctrl-D` to exit.

## Notes

- First run downloads model weights from Hugging Face.
- Prompts are standalone; the demo does not keep chat history.
