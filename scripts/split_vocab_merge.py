import ast

texts = []


ts_filepath = "ts_bpe.txt"
ts_vocab = "ts_vocab.txt"
ts_merges = "ts_merges.txt"

owt_filepath = "owt_bpe.txt"
owt_vocab = "owt_vocab.txt"
owt_merges = "owt_merges.txt"


def split(in_filepath, vocab_filepath, merges_filepath):
    with (
        open(in_filepath, "r") as in_file,
        open(vocab_filepath, "w") as vocab_file,
        open(merges_filepath, "w") as merges_file,
    ):
        vocab_lines = True
        for line in in_file:
            if line == "Vocabulary\n":
                continue
            if line == "Merges\n":
                vocab_lines = False
                continue

            if vocab_lines:
                vocab_file.write(line)
            else:
                merges_file.write(line)


split(ts_filepath, ts_vocab, ts_merges)
split(owt_filepath, owt_vocab, owt_merges)
