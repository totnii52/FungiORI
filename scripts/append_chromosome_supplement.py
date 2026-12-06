"""Append Table S9 to the original WPS/Excel supplement without reserializing its sheets."""
import argparse
import csv
import json
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile, ZIP_DEFLATED

SPECIES = dict(zip([f"GR0007000{i}" for i in range(1, 6)],
                   ["P. pastoris","S. cerevisiae","C. glabrata","S. pombe","K. lactis"]))
NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
RNS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"

def records(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def worksheet(results):
    sheet = ET.Element("worksheet", xmlns=NS)
    views = ET.SubElement(sheet,"sheetViews")
    ET.SubElement(views,"sheetView",workbookViewId="0",showGridLines="0")
    columns=ET.SubElement(sheet,"cols")
    for i,width in enumerate([24,24,17,18,21,22,23,18,23,14,14,14,15,15],1):
        ET.SubElement(columns,"col",min=str(i),max=str(i),width=str(width),customWidth="1")
    data=ET.SubElement(sheet,"sheetData")
    merged=[]
    def add(values, role="data"):
        n=len(data)+1
        row=ET.SubElement(data,"row",r=str(n),ht="24" if role in ("title","header") else "17",customHeight="1")
        for i,value in enumerate(values):
            style= {"title":1,"header":3,"note":7}.get(role)
            if style is None:
                style=8 if isinstance(value,str) else 4 if isinstance(value,int) else 5
            cell=ET.SubElement(row,"c",r=f"{chr(65+i)}{n}",s=str(style))
            if isinstance(value,str):
                cell.set("t","inlineStr")
                ET.SubElement(ET.SubElement(cell,"is"),"t").text=value
            else:
                ET.SubElement(cell,"v").text=str(value)
        if role in ("title","note"):
            merged.append(f"A{n}:N{n}")
    metrics=records(results/"test_metrics.csv")
    run=json.loads((results/"final_metrics.json").read_text(encoding="utf-8"))
    add(["Table S9. Chromosome-held-out evaluation of FungiORI"],"title")
    add(["S9a. Internal test performance under the original stratified and chromosome-disjoint partitions"],"title")
    add(["Design","Species","Test N","Positive N","Negative N","Threshold","ROC-AUC","AP","MCC","F1","Accuracy","Precision","Recall","Specificity"],"header")
    for v in metrics:
        add([v["design"],v["species"],*[int(v[k]) for k in ["n","positive","negative"]],
             *[float(v[k]) for k in ["threshold","auc","ap","mcc","f1","accuracy","precision","recall","specificity"]]])
    add([f"One joint run per design (seed 42). New checkpoint: epoch {run['best_epoch']}; threshold {run['best_threshold']:.3f} selected by pooled validation MCC."],"note")
    add(["Different test loci and training-set sizes across designs; pooled values combine predictions across all five species."],"note")
    add([])
    add(["S9b. Integrity of the chromosome-disjoint partitions"],"title")
    add(["Species","Windows","Complete pairs","Unpaired IDs","Old split pairs¹","New split pairs¹","Cross-split overlaps","Shared chr","Shared exact/RC²"],"header")
    for v in records(results/"audit.csv"):
        add([SPECIES[v["species"]],*[int(v[k]) for k in ["windows","complete_groups","singleton_groups","original_cross_split_pairs","cross_split_origin_groups","cross_split_overlapping_window_pairs","shared_chromosomes","cross_split_exact_or_rc_sequences"]]])
    add(["¹ Matched controls separated from their source positives across training, validation, or test. Overlap is checked on the actual input interval."],"note")
    add(["² Within-species sequence groups found in multiple new partitions, including reverse complements."],"note")
    add([])
    add(["S9c. Chromosome assignments and window counts"],"title")
    add(["Species","Chromosome","Partition","Positive N","Negative N","Total N"],"header")
    for v in records(results/"chromosomes.csv"):
        pos,neg=int(v["positive"]),int(v["negative"])
        add([SPECIES[v["species"]],v["chromosome"],{"dev":"Validation","train":"Training","test":"Test"}[v["split"]],pos,neg,pos+neg])
    merges=ET.SubElement(sheet,"mergeCells",count=str(len(merged)))
    for ref in merged:
        ET.SubElement(merges,"mergeCell",ref=ref)
    ET.SubElement(sheet,"pageMargins",left=".25",right=".25",top=".4",bottom=".4",header=".15",footer=".15")
    ET.SubElement(sheet,"pageSetup",orientation="landscape",fitToWidth="1",fitToHeight="0")
    return ET.tostring(sheet,encoding="utf-8",xml_declaration=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("template",type=Path)
    p.add_argument("results",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    if args.output.resolve()==args.template.resolve():
        raise ValueError("Choose a new workbook path.")
    tab=worksheet(args.results)
    with ZipFile(args.template) as src:
        wb=src.read("xl/workbook.xml")
        root=ET.fromstring(wb)
        tabs=root.find(f"{{{NS}}}sheets")
        if [s.attrib["name"] for s in tabs]!=["Audit",*[f"S{i}" for i in range(1,9)]]:
            raise ValueError("Expected original nine-sheet supplement.")
        rels=src.read("xl/_rels/workbook.xml.rels")
        ids={e.attrib["Id"] for e in ET.fromstring(rels)}
        rid=next(f"rId{i}" for i in range(1,1000) if f"rId{i}" not in ids)
        path="xl/worksheets/sheet10.xml"
        if path in src.namelist():
            raise ValueError("Unexpected worksheet path collision")
        mods={"xl/workbook.xml":wb.replace(b"</sheets>",f'<sheet name="S9" sheetId="10" r:id="{rid}"/></sheets>'.encode()),
              "xl/_rels/workbook.xml.rels":rels.replace(b"</Relationships>",f'<Relationship Id="{rid}" Type="{RNS}/worksheet" Target="worksheets/sheet10.xml"/></Relationships>'.encode()),
              "[Content_Types].xml":src.read("[Content_Types].xml").replace(b"</Types>",f'<Override PartName="/{path}" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/></Types>'.encode())}
        with ZipFile(args.output,"w",ZIP_DEFLATED) as dest:
            for part in src.infolist():
                dest.writestr(part,mods.get(part.filename,src.read(part.filename)))
            dest.writestr(path,tab)

if __name__=="__main__":
    main()
