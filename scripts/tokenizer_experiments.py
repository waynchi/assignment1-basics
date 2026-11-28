from tempfile import TemporaryFile
import random
from pathlib import Path
import time
import numpy as np

from tests.adapters import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
END_OF_TEXT = "<|endoftext|>"


def iter_documents(corpus):
    parts = []
    for line in corpus:
        *complete, tail = line.split(END_OF_TEXT)
        for part in complete:
            parts.append(part)
            yield "".join(parts)
            parts.clear()
        parts.append(tail)
    if parts:
        yield "".join(parts)


def random_sample(input_filepath, samples=10) -> list[str]:
    if samples < 0:
        raise ValueError("samples must be nonnegative")
    if samples == 0:
        return []

    selected = []
    with open(input_filepath, encoding="utf-8", newline="") as corpus:
        documents = (doc for doc in iter_documents(corpus) if doc.strip())
        for count, document in enumerate(documents, start=1):
            if count <= samples:
                selected.append(document)
            else:
                index = random.randrange(count)
                if index < samples:
                    selected[index] = document

    if len(selected) < samples:
        raise ValueError(f"{input_filepath} contains fewer than {samples} documents")
    return selected


def report_compression(name, filename, tokenizer_prefix):
    documents = random_sample(ROOT / "data" / filename)

    tokenizer = Tokenizer.from_files(
        ROOT / f"{tokenizer_prefix}_vocab.txt",
        ROOT / f"{tokenizer_prefix}_merges.txt",
        [END_OF_TEXT],
    )
    byte_count = sum(len(document.encode("utf-8")) for document in documents)
    tokenizer_start = time.perf_counter()
    token_count = sum(len(tokenizer.encode(document)) for document in documents)
    tokenizer_end = time.perf_counter()
    elapsed_time = tokenizer_end - tokenizer_start
    print(
        f"{name}: {byte_count:,} bytes / {token_count:,} tokens = "
        f"{byte_count / token_count:.2f} bytes/token"
        f"time: {elapsed_time}"
        "bytes / second: {}".format(byte_count / elapsed_time)
    )


def tokenize_file(filename, tokenizer_prefix, out_filename):
    tokenizer = Tokenizer.from_files(
        ROOT / f"{tokenizer_prefix}_vocab.txt",
        ROOT / f"{tokenizer_prefix}_merges.txt",
        [END_OF_TEXT],
    )

    batch_size = 1000000
    tokens = []
    with open(filename, "r") as input_file:
        with TemporaryFile() as temp:
            documents = (doc for doc in iter_documents(input_file) if doc.strip())
            for doc in documents:
                tokens.extend(tokenizer.encode(doc))
                tokens.extend(tokenizer.encode(END_OF_TEXT))
                if len(tokens) > batch_size:
                    np.asarray(tokens, dtype=np.uint16).tofile(temp)
                    tokens.clear()

            np.asarray(tokens, dtype=np.uint16).tofile(temp)

            total_tokens = temp.tell() // 2
            temp.flush()

            ids = np.memmap(temp, dtype=np.uint16, mode="r", shape=(total_tokens,))

            np.save(out_filename, ids)


if __name__ == "__main__":
    # report_compression("TinyStories", "TinyStoriesV2-GPT4-train.txt", "ts")
    # report_compression("OpenWebText", "owt_train.txt", "owt")
    # report_compression("OpenWebText", "owt_train.txt", "ts")
    tokenize_file(
        "/home/waynechi/dev/cs336/assignment1-basics/data/owt_train.txt",
        "owt",
        "owt_train_tokens.npy",
    )
    tokenize_file(
        "/home/waynechi/dev/cs336/assignment1-basics/data/owt_valid.txt",
        "owt",
        "owt_valid_tokens.npy",
    )
    tokenize_file(
        "/home/waynechi/dev/cs336/assignment1-basics/data/TinyStoriesV2-GPT4-train.txt",
        "ts",
        "ts_train_tokens.npy",
    )
    tokenize_file(
        "/home/waynechi/dev/cs336/assignment1-basics/data/TinyStoriesV2-GPT4-valid.txt",
        "ts",
        "ts_valid_tokens.npy",
    )
