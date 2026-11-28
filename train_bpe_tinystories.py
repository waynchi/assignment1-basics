def write_bpe_dump(path, vocab, merges):
    with open(path, "w", encoding="utf-8") as out:
        out.write("Vocabulary\n")
        for token_id, token in sorted(vocab.items()):
            out.write(f"{token_id}\t{token!r}\n")

        out.write("\nMerges\n")
        for rank, (left, right) in enumerate(merges):
            out.write(f"{rank}\t{left!r} + {right!r}\n")


from tests.adapters import run_train_bpe

ts_vocab, ts_merges = run_train_bpe(
    "/home/waynechi/dev/cs336/assignment1-basics/data/TinyStoriesV2-GPT4-train.txt",
    10000,
    ["<|endoftext|>"],
)

write_bpe_dump("ts_bpe.txt", ts_vocab, ts_merges)

owt_vocab, owt_merges = run_train_bpe(
    "/home/waynechi/dev/cs336/assignment1-basics/data/owt_train.txt",
    10000,
    ["<|endoftext|>"],
)

write_bpe_dump("owt_bpe.txt", owt_vocab, owt_merges)
