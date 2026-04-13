import sys

from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_logits_processors, make_sampler

MODEL_ID = "prism-ml/Bonsai-8B-mlx-1bit"
MAX_TOKENS = -1
# Mild sampling helps the model keep going without drifting too far off prompt.
TEMPERATURE = 0.35
TOP_P = 0.9
REPETITION_PENALTY = 1.05
REPETITION_CONTEXT_SIZE = 128

SAMPLER = make_sampler(temp=TEMPERATURE, top_p=TOP_P)
LOGITS_PROCESSORS = make_logits_processors(
    repetition_penalty=REPETITION_PENALTY,
    repetition_context_size=REPETITION_CONTEXT_SIZE,
)


def format_runtime_error(exc: Exception) -> str:
    message = str(exc).strip()

    if "bits 1 is not supported" in message:
        return (
            "The Prism MLX fork is not installed. This demo needs the 1-bit MLX "
            "build.\nRun `uv sync --extra onebit` or start the demo with `make start`."
        )

    if "Unable to build metal library from source" in message:
        return (
            "MLX could not compile Metal kernels for this 1-bit model.\n"
            "Make sure the full Xcode app is selected and finish Metal setup:\n"
            "  sudo xcodebuild -license accept\n"
            "  xcodebuild -runFirstLaunch\n"
            "  xcodebuild -downloadComponent MetalToolchain"
        )

    return message or exc.__class__.__name__


def generate_text(model, tokenizer, prompt: str) -> int:
    try:
        printed_text = False
        for response in stream_generate(
            model,
            tokenizer,
            prompt=prompt,
            max_tokens=MAX_TOKENS,
            sampler=SAMPLER,
            logits_processors=LOGITS_PROCESSORS,
        ):
            if not response.text:
                continue

            print(response.text, end="", flush=True)
            printed_text = True
    except KeyboardInterrupt:
        if printed_text:
            print()
        return 0
    except Exception as exc:
        print(format_runtime_error(exc), file=sys.stderr)
        return 1

    if printed_text:
        print()

    return 0


def run_repl(model, tokenizer) -> int:
    print("Ready. Press Ctrl-C to stop generation or Ctrl-D to exit.")

    while True:
        try:
            prompt = input("\nPrompt: ").strip()
        except (KeyboardInterrupt, EOFError):
            print()
            return 0

        if not prompt:
            continue

        if generate_text(model, tokenizer, prompt):
            return 1


def main() -> int:
    print(f"Loading {MODEL_ID}...")

    try:
        model, tokenizer = load(MODEL_ID)
    except Exception as exc:
        print(format_runtime_error(exc), file=sys.stderr)
        return 1

    if sys.stdin.isatty():
        return run_repl(model, tokenizer)

    prompt = sys.stdin.read().strip()
    if not prompt:
        print("No prompt provided.", file=sys.stderr)
        return 1

    return generate_text(model, tokenizer, prompt)


if __name__ == "__main__":
    raise SystemExit(main())
