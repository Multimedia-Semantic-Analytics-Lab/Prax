"""Download Prax model weights from Hugging Face (tyfeld/Prax).

By default, only downloads ``weights/*`` into ``./weights/`` so local GitHub
files (README, configs, scripts) are not overwritten. Pass ``--all`` to fetch
the entire Hugging Face repository snapshot.

Examples:
  python scripts/download.py
  python scripts/download.py --repo_id tyfeld/Prax --local_dir .
  python scripts/download.py --all --local_dir ./Prax_hf
"""

import argparse

from huggingface_hub import snapshot_download


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo_id", default="tyfeld/Prax")
    parser.add_argument("--local_dir", default=".")
    parser.add_argument(
        "--allow_patterns",
        nargs="*",
        default=None,
        help="HF glob patterns to fetch (default: weights/* unless --all is passed)",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Download the entire HF repository instead of only weights/*",
    )
    args = parser.parse_args()
    patterns = None if args.all else (args.allow_patterns or ["weights/*"])
    path = snapshot_download(
        repo_id=args.repo_id,
        local_dir=args.local_dir,
        allow_patterns=patterns,
    )
    print(f"Downloaded to {path}")


if __name__ == "__main__":
    main()
