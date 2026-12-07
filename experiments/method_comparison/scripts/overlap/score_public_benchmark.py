"""Request official predictions only for records in the author's published benchmark."""
import csv
import hashlib
import re
import subprocess
from pathlib import Path

from audit_windows import HERE, fasta

ENDPOINT = "http://thegleelab.org/cgi-bin/yORI/SC.py"
PUBLIC_SHA256 = "4d22c4b10a6c95d53f66a261ba6849df9e3c6c3b5b05c2466dd7a97113cce902"
RESULT_ROW = re.compile(r"<tr>\s*<td>\s*\d+\s*</td>\s*<td>\s*(\w+)\s*</td>\s*<td>\s*([\w-]+)\s*</td>\s*<td>\s*([.\d]+)\s*</td>", re.I)


def main():
    path = HERE / "Ind-yORIpred.txt"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == PUBLIC_SHA256
    ids = [line[1:].strip() for line in path.read_text().splitlines() if line.startswith(">")]
    records = [(i, name, seq) for i, (name, seq) in enumerate(zip(ids, fasta(path)))
               if 200 <= len(seq) <= 2000 and set(seq) <= set("ACGT")]
    archive = HERE / "official_responses"
    archive.mkdir(exist_ok=True)
    scores = []
    for start in range(0, len(records), 50):
        batch = records[start:start+50]
        query = archive / f"public_{start:04}.fa"
        query.write_bytes("".join(f">public{i}\r\n{seq}\r\n" for i, _, seq in batch).encode("ascii"))
        response = query.with_suffix(".html")
        if not response.exists():
            # IDs omit the original positive/negative labels. Every sequence comes from the official file.
            html = subprocess.check_output(["curl.exe", "-fsS", "--max-time", "300",
                "--form-string", "Sequence=", "-F", "filename=@" + str(query) + ";filename=public.fa",
                ENDPOINT])
        else:
            html = response.read_bytes()
        found = RESULT_ROW.findall(html.decode("utf-8", "replace"))
        lookup = {ident:(label, float(prob)) for ident, label, prob in found}
        assert len(found) == len(lookup) == len(batch), (start, len(found), html[-500:])
        for i, name, _ in batch:
            label, score = lookup[f"public{i}"]
            assert label in ("ORI", "Non-ORI") and 0 <= score <= 1
            scores.append((name, label, score))
        response.write_bytes(html)
        print("Validated", len(scores), "official predictions", flush=True)
    with (HERE / "official_SC_scores.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["record", "official_class", "ori_probability"])
        out.writerows(scores)


if __name__ == "__main__":
    main()
