"""Extend the retained S9 supplement with S10 and S11; preserve its existing worksheets."""
import argparse
import csv
from pathlib import Path
from xml.etree import ElementTree as E
from zipfile import ZipFile, ZIP_DEFLATED

NS="http://schemas.openxmlformats.org/spreadsheetml/2006/main"
REL="http://schemas.openxmlformats.org/officeDocument/2006/relationships"

def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def val(s):
    try:
        return int(s)
    except ValueError:
        try:
            return float(s)
        except ValueError:
            return s

def sheet(title, sections):
    root=E.Element("worksheet",xmlns=NS)
    cols=E.SubElement(root,"cols")
    for i,width in enumerate([32,31]+[24]*13,1):
        E.SubElement(cols,"col",min=str(i),max=str(i),width=str(width),customWidth="1")
    data=E.SubElement(root,"sheetData")
    merged=[]
    def add(values,role=None):
        n=len(data)+1
        row=E.SubElement(data,"row",r=str(n),ht="25" if role else "18",customHeight="1")
        for j,x in enumerate(values):
            style=role or (8 if isinstance(x,str) else 4 if isinstance(x,int) else 5)
            c=E.SubElement(row,"c",r=f"{chr(65+j)}{n}",s=str(style))
            if isinstance(x,str):
                c.set("t","inlineStr");E.SubElement(E.SubElement(c,"is"),"t").text=x
            else:
                E.SubElement(c,"v").text=str(x)
        if role in (1,7):
            merged.append(f"A{n}:J{n}")
    add([title],1)
    for subtitle,note,rows in sections:
        add([subtitle],1);add([note],7);add(list(rows[0]),3)
        for r in rows:
            add([val(str(x)) for x in r.values()])
        add([])
    merges=E.SubElement(root,"mergeCells",count=str(len(merged)))
    for ref in merged: E.SubElement(merges,"mergeCell",ref=ref)
    return E.tostring(root,encoding="utf-8",xml_declaration=True)

def build(template,results,out):
    ext=results/"external"
    cohorts=("paper_SC","paper_SP")
    comparison=[{"cohort":s,**r} for s in cohorts for r in read(ext/(s+"_comparison.csv"))]
    screen=[]
    groups={}
    for r in read(ext/"paper_external_locus_audit.csv"):
        groups.setdefault((r["code"], r["label"]), []).append(int(r["eligible"]))
    for (code,label),values in sorted(groups.items()):
        screen.append(dict(cohort="paper_"+code, label=label, screened=len(values),
                           stage="full eligibility", retained=sum(values)))
    # For PP and KL, screening stopped after all positives failed.
    groups={}
    for r in read(ext/"paper_external_50bp_screen.csv"):
        code={"GR00070001":"PP","GR00070005":"KL"}.get(r["species"])
        if code:
            groups.setdefault((code,r["label"]),[]).append(1-int(r["exact_50bp"]))
    for (code,label),values in sorted(groups.items()):
        screen.append(dict(cohort="paper_"+code, label=label, screened=len(values),
                           stage="50-bp screen only", retained=sum(values)))
    overlaps=[]
    groups={}
    for r in read(ext/"test_window_overlap.csv"):
        groups.setdefault((r["species"],r["label"]),[]).append(r)
    for (sp,l),rows in groups.items():
        overlaps.append(dict(species=sp,label=l,screened=len(rows),exact_50bp=sum(int(r["exact_50bp"]) for r in rows),
                             fully_contained=sum(int(r["shorter_fully_contained"]) for r in rows)))
    tabs=[("S10",sheet("Table S10. Repeated training on the original five-species partitions",[
        ("S10a. Test performance by training seed and species","Recall is a fraction. AP is average precision. Pooled metrics combine all 563 test windows.",read(results/"metrics_by_seed.csv")),
        ("S10b. Paired differences by seed","Full minus the indicated comparator. recall_pp is in percentage points. tradeoff = 1 indicates higher AUC and lower recall.",read(results/"paired_differences.csv")),
        ("S10c. Mean and sample SD of paired differences","n_auc_up_recall_down counts seeds meeting both conditions. All five seeds used the same partitions.",read(results/"paired_summary.csv")),
        ("S10d. Checkpoint and threshold selection","The epoch maximized pooled validation ROC-AUC. The threshold maximized validation MCC.",read(results/"validation_selection.csv"))
    ])),("S11",sheet("Table S11. Paired external comparison with yORIpred",[
        ("S11a. Paired scores and uncertainty","Study cohorts only. Intervals use 2,000 paired locus bootstrap draws. The published cohort is separate in S16e.",comparison),
        ("S11b. External eligibility by cohort and class","1 = positive. For PP and KL, retained means passed the first screen only. No positives passed.",screen),
        ("S11c. Sequence sharing in the original internal test set","Exact segment of at least 50 bp on either strand. Fully contained means one sequence occurs in full in the other.",overlaps)
    ]))]
    if template.resolve()==out.resolve():raise ValueError("Choose a new workbook path")
    with ZipFile(template) as src,ZipFile(out,"w",ZIP_DEFLATED) as dst:
        names=["xl/workbook.xml","xl/_rels/workbook.xml.rels","[Content_Types].xml"]
        wb,rel,ct=[src.read(k) for k in names]
        sheets=E.fromstring(wb).find("{"+NS+"}sheets")
        assert [x.get("name") for x in sheets]==["Audit",*[f"S{i}" for i in range(1,10)]]
        ids={x.get("Id") for x in E.fromstring(rel)}
        for idx,(name,xml) in enumerate(tabs,11):
            path=f"xl/worksheets/sheet{idx}.xml"
            assert path not in src.namelist()
            rid=next(f"rId{i}" for i in range(1,500) if f"rId{i}" not in ids);ids.add(rid)
            wb=wb.replace(b"</sheets>",f'<sheet name="{name}" sheetId="{idx}" r:id="{rid}"/></sheets>'.encode())
            rel=rel.replace(b"</Relationships>",f'<Relationship Id="{rid}" Type="{REL}/worksheet" Target="worksheets/sheet{idx}.xml"/></Relationships>'.encode())
            ct=ct.replace(b"</Types>",f'<Override PartName="/{path}" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/></Types>'.encode())
            dst.writestr(path,xml)
        mods=dict(zip(names,(wb,rel,ct)))
        for item in src.infolist(): dst.writestr(item,mods.get(item.filename,src.read(item)))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("template","results","output"):p.add_argument(name,type=Path)
    a=p.parse_args();build(a.template,a.results,a.output)
