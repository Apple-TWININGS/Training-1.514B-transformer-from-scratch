import itertools
import os

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

CANDS = [
    ("bigcode/starcoderdata", dict(data_dir="cpp")),
    ("bigcode/starcoderdata", dict(data_dir="java")),
    ("bigcode/the-stack-dedup", dict(data_dir="data/cpp")),
    ("bigcode/the-stack-dedup", dict(data_dir="data/java")),
    ("codeparrot/github-code", dict(languages=["C++"])),
    ("HuggingFaceTB/smollm-corpus", dict(name="cosmopedia-v2")),
]


def main() -> None:
    from datasets import load_dataset
    for repo, kw in CANDS:
        try:
            ds = load_dataset(repo, split="train", streaming=True, **kw)
            first = next(iter(ds))
            keys = list(first)
            size = len(str(first.get("content") or first.get("code") or first.get("text") or ""))
            print(f"✓ {repo} {kw} → keys={keys[:6]} 首条 {size} 字符")
        except Exception as exc:                       # noqa: BLE001
            print(f"✗ {repo} {kw} → {type(exc).__name__}: {str(exc)[:90]}")


if __name__ == "__main__":
    main()
