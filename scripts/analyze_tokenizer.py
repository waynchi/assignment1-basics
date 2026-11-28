import ast

texts = []
with open("owt_bpe.txt", "r") as f:
    for line in f:
        line = line.rstrip("\n")
        if line == "Vocabulary":
            continue
        if line == "Merges":
            break

        try:
            number_str, raw_bytes_str = line.split("\t")
        except:
            continue
        try:
            texts.append(ast.literal_eval(raw_bytes_str).decode("utf-8"))
        except:
            continue

print("longest: " + max(texts, key=len))
