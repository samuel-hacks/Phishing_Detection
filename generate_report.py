"""
URLPhishNet Training Report Generator
Run from inside the project folder:
    python3 generate_report.py

Outputs:
  1. URLPhishNet_Training_Report.txt   ← opens in Notepad / TextEdit
  2. URLPhishNet_Training_Report.docx  ← opens in Microsoft Word
  3. full_training_report.csv          ← opens in Excel
"""

import json, os, glob, subprocess, sys, tempfile

CKPT_DIR   = "phishphresh/multiclass_brand/checkpoints"
OUTPUT_DIR = "phishphresh/multiclass_brand/logs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Load all epoch metrics ──────────────────────────────────────────────
epochs = []
for path in sorted(glob.glob(f"{CKPT_DIR}/epoch_*/metrics.json")):
    with open(path) as f:
        data = json.load(f)
    epochs.append(data)

if not epochs:
    print("❌ No metrics.json found. Run from project root folder.")
    sys.exit(1)

print(f"✅ Loaded {len(epochs)} epoch checkpoints")

best_f1   = max(epochs, key=lambda x: x["f1_macro"])
best_acc  = max(epochs, key=lambda x: x["accuracy"])
best_loss = min(epochs, key=lambda x: x["test_loss"])

hard_classes = ["facebook", "microsoft", "swisspass", "at&t",
                "other_phishing", "dhl", "internal revenue service", "metamask"]

per_class    = best_f1.get("per_class_acc", {})
sorted_cls   = sorted(per_class.items(), key=lambda x: x[1], reverse=True)
all_classes  = list(epochs[0].get("per_class_acc", {}).keys())

# ═══════════════════════════════════════════════════════════════════════
# 1. TXT REPORT (Notepad / TextEdit)
# ═══════════════════════════════════════════════════════════════════════
lines = []
def h(title):
    lines.append("\n" + "="*72)
    lines.append(f"  {title}")
    lines.append("="*72)

h("URLPhishNet — FULL TRAINING REPORT")
lines.append(f"  Total epochs trained : {len(epochs)}")
lines.append(f"  Best F1  epoch       : {best_f1['epoch']:3d}  ->  F1={best_f1['f1_macro']:.4f}  Acc={best_f1['accuracy']:.4f}")
lines.append(f"  Best Acc epoch       : {best_acc['epoch']:3d}  ->  Acc={best_acc['accuracy']:.4f}  F1={best_acc['f1_macro']:.4f}")
lines.append(f"  Best Loss epoch      : {best_loss['epoch']:3d}  ->  VLoss={best_loss['test_loss']:.6f}")

h("EPOCH-BY-EPOCH SUMMARY")
lines.append(f"  {'Epoch':>5}  {'TLoss':>9}  {'VLoss':>9}  {'Acc':>7}  {'F1':>7}  {'LR':>11}  {'Time(s)':>8}  Note")
lines.append("  " + "-"*72)
for e in epochs:
    note = ""
    if e["epoch"] == best_f1["epoch"]:   note += "BEST F1 "
    if e["epoch"] == best_acc["epoch"]:  note += "BEST ACC "
    if e["epoch"] == best_loss["epoch"]: note += "BEST LOSS"
    lines.append(
        f"  {e['epoch']:>5}  {e['train_loss']:>9.5f}  {e['test_loss']:>9.5f}  "
        f"{e['accuracy']:>7.4f}  {e['f1_macro']:>7.4f}  {e['lr']:>11.7f}  "
        f"{e['elapsed_s']:>8.1f}  {note}"
    )

h(f"BEST EPOCH {best_f1['epoch']} — PER-CLASS ACCURACY  (F1={best_f1['f1_macro']:.4f})")
lines.append(f"  {'Class':<38}  {'Accuracy':>8}  Grade")
lines.append("  " + "-"*58)
for cls, acc in sorted_cls:
    grade = "Excellent" if acc >= 0.90 else "Good" if acc >= 0.75 else "Fair" if acc >= 0.50 else "Poor"
    lines.append(f"  {cls:<38}  {acc:>8.4f}  {grade}")

h("HARD CLASSES — ACCURACY PROGRESSION ACROSS ALL EPOCHS")
lines.append("  " + f"{'Epoch':>5}  " + "  ".join(f"{c[:13]:>13}" for c in hard_classes))
lines.append("  " + "-"*100)
for e in epochs:
    pc  = e.get("per_class_acc", {})
    row = f"  {e['epoch']:>5}  "
    for c in hard_classes:
        val = pc.get(c)
        row += f"  {val:>13.4f}" if val is not None else f"  {'N/A':>13}"
    lines.append(row)

h("CLASSES ABOVE 90% ACCURACY (at best epoch)")
for cls, acc in sorted_cls:
    if acc >= 0.90:
        lines.append(f"  {cls:<38}  {acc:.4f}")

h("CLASSES BELOW 30% ACCURACY (at best epoch)")
for cls, acc in sorted_cls:
    if acc < 0.30:
        lines.append(f"  {cls:<38}  {acc:.4f}")

h("FINAL EPOCH SUMMARY")
last = epochs[-1]
lines.append(f"  Final epoch accuracy : {last['accuracy']:.4f}  ({last['accuracy']*100:.2f}%)")
lines.append(f"  Final epoch F1       : {last['f1_macro']:.4f}")
lines.append(f"  Final epoch VLoss    : {last['test_loss']:.6f}")

txt_path = os.path.join(OUTPUT_DIR, "URLPhishNet_Training_Report.txt")
with open(txt_path, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print(f"✅ TXT saved  -> {txt_path}")

# ═══════════════════════════════════════════════════════════════════════
# 2. CSV REPORT
# ═══════════════════════════════════════════════════════════════════════
csv_path = os.path.join(OUTPUT_DIR, "full_training_report.csv")
with open(csv_path, "w", encoding="utf-8") as f:
    f.write("epoch,train_loss,test_loss,accuracy,f1_macro,lr,elapsed_s," +
            ",".join(all_classes) + "\n")
    for e in epochs:
        pc  = e.get("per_class_acc", {})
        row = (f"{e['epoch']},{e['train_loss']:.6f},{e['test_loss']:.6f},"
               f"{e['accuracy']:.6f},{e['f1_macro']:.6f},{e['lr']:.8f},{e['elapsed_s']:.1f}," +
               ",".join(f"{pc.get(c,''):.4f}" if pc.get(c) is not None else "" for c in all_classes))
        f.write(row + "\n")
print(f"✅ CSV saved  -> {csv_path}")

# ═══════════════════════════════════════════════════════════════════════
# 3. WORD DOCX REPORT
# ═══════════════════════════════════════════════════════════════════════
docx_path = os.path.abspath(os.path.join(OUTPUT_DIR, "URLPhishNet_Training_Report.docx"))

# Prepare data as JSON for JS script
report_data = {
    "total_epochs": len(epochs),
    "best_f1":   {"epoch": best_f1["epoch"],   "f1": best_f1["f1_macro"],   "acc": best_f1["accuracy"]},
    "best_acc":  {"epoch": best_acc["epoch"],  "acc": best_acc["accuracy"],  "f1": best_acc["f1_macro"]},
    "best_loss": {"epoch": best_loss["epoch"], "loss": best_loss["test_loss"]},
    "epochs": [
        {
            "epoch":       e["epoch"],
            "train_loss":  round(e["train_loss"],  5),
            "test_loss":   round(e["test_loss"],   5),
            "accuracy":    round(e["accuracy"],    4),
            "f1_macro":    round(e["f1_macro"],    4),
            "lr":          round(e["lr"],          8),
            "elapsed_s":   round(e["elapsed_s"],   1),
            "is_best_f1":  e["epoch"] == best_f1["epoch"],
            "is_best_acc": e["epoch"] == best_acc["epoch"],
        }
        for e in epochs
    ],
    "per_class_best": [
        {"cls": cls, "acc": round(acc, 4),
         "grade": "Excellent" if acc >= 0.90 else "Good" if acc >= 0.75 else "Fair" if acc < 0.50 else "Fair"}
        for cls, acc in sorted_cls
    ],
    "hard_progression": [
        {
            "epoch": e["epoch"],
            "values": {c: round(e.get("per_class_acc", {}).get(c, 0), 4) for c in hard_classes}
        }
        for e in epochs
    ],
    "hard_classes": hard_classes,
    "above_90": [[cls, round(acc,4)] for cls, acc in sorted_cls if acc >= 0.90],
    "below_30": [[cls, round(acc,4)] for cls, acc in sorted_cls if acc  < 0.30],
    "last": {
        "accuracy": round(last["accuracy"], 4),
        "f1":       round(last["f1_macro"], 4),
        "loss":     round(last["test_loss"], 6),
    },
    "output_path": docx_path
}

data_json = json.dumps(report_data)

js_code = r"""
const { Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell,
        HeadingLevel, AlignmentType, BorderStyle, WidthType, ShadingType,
        VerticalAlign, PageNumber, Header, Footer } = require('docx');
const fs = require('fs');

const D = JSON.parse(process.argv[2]);

const border  = { style: BorderStyle.SINGLE, size: 1, color: "CCCCCC" };
const borders = { top: border, bottom: border, left: border, right: border };
const hdrBorder = { style: BorderStyle.SINGLE, size: 4, color: "2E75B6" };

function cell(text, opts = {}) {
  const isHdr = opts.isHeader || false;
  return new TableCell({
    borders,
    width:   { size: opts.width || 1500, type: WidthType.DXA },
    shading: isHdr ? { fill: "2E75B6", type: ShadingType.CLEAR }
                   : (opts.fill ? { fill: opts.fill, type: ShadingType.CLEAR } : undefined),
    margins: { top: 60, bottom: 60, left: 100, right: 100 },
    verticalAlign: VerticalAlign.CENTER,
    children: [new Paragraph({
      alignment: opts.center ? AlignmentType.CENTER : AlignmentType.LEFT,
      children: [new TextRun({
        text: String(text),
        bold:  isHdr || opts.bold || false,
        color: isHdr ? "FFFFFF" : (opts.color || "000000"),
        size:  opts.size || (isHdr ? 18 : 16),
        font:  "Arial"
      })]
    })]
  });
}

function heading(text, level) {
  return new Paragraph({
    heading: level,
    spacing: { before: 240, after: 120 },
    border:  level === HeadingLevel.HEADING_1
             ? { bottom: { style: BorderStyle.SINGLE, size: 6, color: "2E75B6", space: 1 } }
             : undefined,
    children: [new TextRun({ text, bold: true, font: "Arial",
      size: level === HeadingLevel.HEADING_1 ? 36 : 26,
      color: level === HeadingLevel.HEADING_1 ? "1F3864" : "2E75B6" })]
  });
}

function para(text, opts = {}) {
  return new Paragraph({
    spacing: { before: 60, after: 60 },
    children: [new TextRun({ text, font: "Arial", size: opts.size || 20,
      bold: opts.bold || false, color: opts.color || "000000" })]
  });
}

function kv(label, value) {
  return new Paragraph({
    spacing: { before: 40, after: 40 },
    children: [
      new TextRun({ text: label + ": ", bold: true, font: "Arial", size: 20, color: "2E75B6" }),
      new TextRun({ text: String(value), font: "Arial", size: 20 })
    ]
  });
}

const children = [];

// ── TITLE PAGE ──────────────────────────────────────────────────────────
children.push(new Paragraph({
  alignment: AlignmentType.CENTER,
  spacing: { before: 480, after: 120 },
  children: [new TextRun({ text: "URLPhishNet", bold: true, font: "Arial", size: 72, color: "1F3864" })]
}));
children.push(new Paragraph({
  alignment: AlignmentType.CENTER,
  spacing: { before: 0, after: 80 },
  children: [new TextRun({ text: "Training Report", bold: true, font: "Arial", size: 48, color: "2E75B6" })]
}));
children.push(new Paragraph({
  alignment: AlignmentType.CENTER,
  spacing: { before: 0, after: 480 },
  children: [new TextRun({ text: `52-Class Phishing Detection Model  |  ${D.total_epochs} Epochs`, font: "Arial", size: 24, color: "595959" })]
}));

// ── OVERVIEW ────────────────────────────────────────────────────────────
children.push(heading("1. Training Overview", HeadingLevel.HEADING_1));
children.push(kv("Total epochs trained", D.total_epochs));
children.push(kv("Best F1 epoch",  `Epoch ${D.best_f1.epoch}  —  F1=${D.best_f1.f1.toFixed(4)}   Acc=${D.best_f1.acc.toFixed(4)}`));
children.push(kv("Best Accuracy epoch", `Epoch ${D.best_acc.epoch}  —  Acc=${D.best_acc.acc.toFixed(4)}   F1=${D.best_acc.f1.toFixed(4)}`));
children.push(kv("Best Loss epoch", `Epoch ${D.best_loss.epoch}  —  VLoss=${D.best_loss.loss.toFixed(6)}`));

// ── EPOCH TABLE ─────────────────────────────────────────────────────────
children.push(heading("2. Epoch-by-Epoch Summary", HeadingLevel.HEADING_1));

const epochRows = [
  new TableRow({ children: [
    cell("Epoch",    { isHeader:true, width:900 }),
    cell("Train Loss",{ isHeader:true, width:1400 }),
    cell("Val Loss",  { isHeader:true, width:1400 }),
    cell("Accuracy",  { isHeader:true, width:1400 }),
    cell("F1 Macro",  { isHeader:true, width:1400 }),
    cell("LR",        { isHeader:true, width:1460 }),
    cell("Time (s)",  { isHeader:true, width:1200 }),
    cell("Note",      { isHeader:true, width:1400 }),
  ]})
];

D.epochs.forEach(e => {
  const note = (e.is_best_f1 ? "BEST F1 " : "") + (e.is_best_acc ? "BEST ACC" : "");
  const fill = e.is_best_f1 ? "E2EFDA" : (e.is_best_acc ? "DEEAF1" : undefined);
  epochRows.push(new TableRow({ children: [
    cell(e.epoch,                       { width:900,  fill, center:true }),
    cell(e.train_loss.toFixed(5),        { width:1400, fill }),
    cell(e.test_loss.toFixed(5),         { width:1400, fill }),
    cell((e.accuracy*100).toFixed(2)+"%",{ width:1400, fill }),
    cell(e.f1_macro.toFixed(4),          { width:1400, fill }),
    cell(e.lr.toFixed(6),                { width:1460, fill }),
    cell(e.elapsed_s.toFixed(1),         { width:1200, fill }),
    cell(note,                           { width:1400, fill, bold: !!note, color: note ? "375623" : "000000" }),
  ]}));
});

children.push(new Table({
  width: { size: 9560, type: WidthType.DXA },
  columnWidths: [900,1400,1400,1400,1400,1460,1200,1400],
  rows: epochRows
}));

// ── PER CLASS BEST ───────────────────────────────────────────────────────
children.push(heading(`3. Per-Class Accuracy at Best Epoch (Epoch ${D.best_f1.epoch})`, HeadingLevel.HEADING_1));

const gradeColor = { Excellent: "375623", Good: "1F4E79", Fair: "7F6000", Poor: "C00000" };
const gradeFill  = { Excellent: "E2EFDA", Good: "DEEAF1", Fair: "FFF2CC", Poor: "FCE4D6" };

const clsRows = [
  new TableRow({ children: [
    cell("Class",    { isHeader:true, width:3800 }),
    cell("Accuracy", { isHeader:true, width:1600 }),
    cell("Grade",    { isHeader:true, width:1600 }),
  ]})
];
D.per_class_best.forEach(r => {
  const g = r.acc >= 0.90 ? "Excellent" : r.acc >= 0.75 ? "Good" : r.acc >= 0.50 ? "Fair" : "Poor";
  clsRows.push(new TableRow({ children: [
    cell(r.cls,                         { width:3800, fill: gradeFill[g] }),
    cell((r.acc*100).toFixed(2)+"%",    { width:1600, fill: gradeFill[g], center:true }),
    cell(g,                             { width:1600, fill: gradeFill[g], bold:true, color: gradeColor[g] }),
  ]}));
});

children.push(new Table({
  width: { size: 7000, type: WidthType.DXA },
  columnWidths: [3800,1600,1600],
  rows: clsRows
}));

// ── HARD CLASSES ─────────────────────────────────────────────────────────
children.push(heading("4. Hard Classes — Accuracy Progression", HeadingLevel.HEADING_1));
children.push(para("Tracks the 8 hardest classes across all epochs.", { color: "595959" }));

const hcols = D.hard_classes;
const hWidths = [700, ...hcols.map(() => 1100)];
const hTotal  = hWidths.reduce((a,b)=>a+b,0);

const hardRows = [
  new TableRow({ children: [
    cell("Epoch", { isHeader:true, width:700 }),
    ...hcols.map(c => cell(c.length>10 ? c.slice(0,10)+"…" : c, { isHeader:true, width:1100 }))
  ]})
];
D.hard_progression.forEach(e => {
  hardRows.push(new TableRow({ children: [
    cell(e.epoch, { width:700, center:true }),
    ...hcols.map(c => {
      const v = e.values[c] || 0;
      const fill = v >= 0.75 ? "E2EFDA" : v >= 0.50 ? "FFF2CC" : v >= 0.25 ? "FCE4D6" : "F2DCDB";
      return cell((v*100).toFixed(1)+"%", { width:1100, center:true, fill });
    })
  ]}));
});

children.push(new Table({
  width: { size: hTotal, type: WidthType.DXA },
  columnWidths: hWidths,
  rows: hardRows
}));

// ── ABOVE 90 / BELOW 30 ──────────────────────────────────────────────────
children.push(heading("5. Final Summary", HeadingLevel.HEADING_1));
children.push(kv("Final epoch accuracy", (D.last.accuracy*100).toFixed(2)+"%"));
children.push(kv("Final epoch F1",       D.last.f1.toFixed(4)));
children.push(kv("Final epoch VLoss",    D.last.loss.toFixed(6)));

children.push(heading("Classes Above 90% Accuracy", HeadingLevel.HEADING_2));
D.above_90.forEach(([cls,acc]) => {
  children.push(para(`  ${cls}  —  ${(acc*100).toFixed(2)}%`, { color: "375623" }));
});

children.push(heading("Classes Below 30% Accuracy", HeadingLevel.HEADING_2));
D.below_30.forEach(([cls,acc]) => {
  children.push(para(`  ${cls}  —  ${(acc*100).toFixed(2)}%`, { color: "C00000" }));
});

// ── BUILD DOC ─────────────────────────────────────────────────────────────
const doc = new Document({
  styles: {
    default: { document: { run: { font: "Arial", size: 20 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 36, bold: true, font: "Arial", color: "1F3864" },
        paragraph: { spacing: { before: 360, after: 120 }, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 26, bold: true, font: "Arial", color: "2E75B6" },
        paragraph: { spacing: { before: 240, after: 80 }, outlineLevel: 1 } },
    ]
  },
  sections: [{
    properties: {
      page: { size: { width: 12240, height: 15840 }, margin: { top:1080,right:1080,bottom:1080,left:1080 } }
    },
    headers: { default: new Header({ children: [
      new Paragraph({ border: { bottom: { style: BorderStyle.SINGLE, size:4, color:"2E75B6", space:1 } },
        children: [new TextRun({ text: "URLPhishNet Training Report", bold:true, font:"Arial", size:18, color:"2E75B6" })] })
    ]})},
    footers: { default: new Footer({ children: [
      new Paragraph({ border: { top: { style: BorderStyle.SINGLE, size:4, color:"2E75B6", space:1 } },
        alignment: AlignmentType.CENTER,
        children: [
          new TextRun({ text: "Page ", font:"Arial", size:16, color:"595959" }),
          new TextRun({ children: [new PageNumber()], font:"Arial", size:16, color:"595959" }),
        ]
      })
    ]})},
    children
  }]
});

Packer.toBuffer(doc).then(buf => {
  fs.writeFileSync(D.output_path, buf);
  console.log("DOCX_OK:" + D.output_path);
}).catch(e => { console.error("DOCX_ERR:" + e.message); process.exit(1); });
"""

js_path = os.path.join(tempfile.gettempdir(), "gen_urlphishnet_report.js")
with open(js_path, "w") as f:
    f.write(js_code)

print("⏳ Generating Word document...")
result = subprocess.run(
    ["node", js_path, data_json],
    capture_output=True, text=True
)

if "DOCX_OK:" in result.stdout:
    print(f"✅ DOCX saved -> {docx_path}")
else:
    print("❌ Word generation failed:")
    print(result.stdout)
    print(result.stderr)
    print("   (TXT and CSV reports were still saved successfully)")

print(f"\n📁 All reports saved to: {OUTPUT_DIR}/")
print(f"   URLPhishNet_Training_Report.txt  ← open in Notepad / TextEdit")
print(f"   URLPhishNet_Training_Report.docx ← open in Microsoft Word")
print(f"   full_training_report.csv         ← open in Excel / Numbers")