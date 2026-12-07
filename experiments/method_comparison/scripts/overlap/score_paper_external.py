"""Score the authorized eligible paper windows with the corresponding official server."""
import subprocess
import pandas as pd

from audit_windows import HERE
from score_public_benchmark import RESULT_ROW


def main():
    data = pd.read_csv(HERE/"paper_external_eligible.csv")
    audit = pd.read_csv(HERE/"paper_external_locus_audit.csv")
    assert set(data.id)==set(audit.loc[audit.eligible==1,"id"]) and data.id.is_unique
    assert (data.eligible==1).all() and set(data.code)=={"SC","SP"}
    saved = HERE/"paper_official_responses"
    saved.mkdir(exist_ok=True)
    rows = []
    for code, group in data.groupby("code"):
        group = group.sort_values("id")
        for start in range(0,len(group),50):
            batch = group.iloc[start:start+50]
            query = saved/f"{code}_{start:03}.fa"
            query.write_bytes("".join(f">{r.id}\r\n{r.sequence}\r\n" for r in batch.itertuples()).encode("ascii"))
            response = query.with_suffix(".html")
            if response.exists():
                html = response.read_bytes()
            else:
                html = subprocess.check_output(["curl.exe","-fsS","--max-time","300",
                    "--form-string","Sequence=","-F","filename=@"+str(query)+";filename=predict.fa",
                    "http://thegleelab.org/cgi-bin/yORI/"+code+".py"])
            pairs = RESULT_ROW.findall(html.decode("utf-8","replace"))
            assert len(pairs)==len(batch) and {k for k,_,_ in pairs}==set(batch.id)
            for name,label,prob in pairs:
                assert label in ("ORI","Non-ORI") and 0<=float(prob)<=1
                rows.append(dict(code=code,id=name,yoripred_prob=float(prob),yoripred_call=int(label=="ORI")))
            response.write_bytes(html)
            print(code,start,len(pairs),flush=True)
    pd.DataFrame(rows).to_csv(HERE/"paper_external_official_scores.csv",index=False)


if __name__=="__main__":
    main()
