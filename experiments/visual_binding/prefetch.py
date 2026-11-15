"""Download pinned Qwen2-VL assets before starting a GPU allocation."""
import argparse
from huggingface_hub import snapshot_download

DEFAULT_MODEL = "Qwen/Qwen2-VL-7B-Instruct"
DEFAULT_REVISION = "eed13092ef92e448dd6875b2a00151bd3f7db0ac"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--weights", action="store_true", help="Also download safetensors (large); default is processor/config only")
    args = parser.parse_args()
    if len(args.revision) != 40 or any(c not in "0123456789abcdef" for c in args.revision.lower()):
        parser.error("Use a 40-character immutable model commit SHA.")
    patterns = ["*.json", "*.txt", "*.jinja"]
    if args.weights:
        patterns.append("*.safetensors")
    print(snapshot_download(args.model, revision=args.revision, allow_patterns=patterns))

if __name__ == "__main__":
    main()
