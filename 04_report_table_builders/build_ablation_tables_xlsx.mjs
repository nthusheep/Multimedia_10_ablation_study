import fs from "node:fs/promises";
import path from "node:path";
import { SpreadsheetFile, Workbook } from "@oai/artifact-tool";

const root = path.resolve(".");
const outDir = path.join(root, "reports");
const outPath = path.join(outDir, "ablation_study_tables_academic_corrected.xlsx");

const COLORS = {
  navy: "#0B2545",
  blue: "#1F4D78",
  header: "#E8EEF5",
  subheader: "#F2F4F7",
  light: "#F8FAFC",
  border: "#C9D2DC",
  text: "#111827",
  muted: "#5B6675",
  green: "#DFF3E4",
  yellow: "#FFF3CD",
};

const axisTables = [
  {
    sheet: "01_Data_Quality",
    title: "Table 1. Effect of landmark data quality",
    note:
      "Data Quality is a data-cleaning diagnostic. It compares earlier noisy/clean landmark runs and is not a same-split mpc3000 ablation.",
    headers: ["Setting", "Source / Run", "Score", "Acc", "Target Acc", "FA Rate", "FP16 Size", "Local Proxy"],
    rows: [
      ["Noisy / before cleaning", "N4_landmark_advanced_correct_seed2026", 0.7220, 0.9390, 0.9172, 0.0247, 0.163, 72.83],
      ["Clean landmark data", "P2_project_mapping_landmark_clean_npz_seed1234", 0.9731, 0.9923, 0.9966, 0.0160, 0.163, 87.90],
    ],
    conclusion:
      "Data cleaning is the dominant factor: model size stays nearly identical, while target accuracy and challenge-style score improve sharply.",
    widths: [24, 42, 11, 11, 13, 11, 12, 13],
    percentCols: [4, 5, 6],
    decimalCols: [3, 7, 8],
    highlightRows: [3],
  },
  {
    sheet: "02_NA_Label",
    title: "Table 2. N/A label design",
    note:
      "AllCat training predicts all 34 HaGRIDv2 categories first, then maps non-target categories back to N/A for challenge evaluation.",
    headers: ["Setting", "Run", "Tuned Score", "Tuned Acc", "Target Acc", "FA Rate", "Size"],
    rows: [
      ["Collapsed N/A, 6-way", "ablation_collapsed_focal_weight_mpc3000_e30_eval", 0.7953, 0.9884, 0.9513, 0.0051, 0.419],
      ["34-class AllCat, map to N/A", "ablation_allcat_focal_weight_mpc3000_e30_eval", 0.8200, 0.9901, 0.9533, 0.0035, 0.426],
    ],
    conclusion:
      "Fine-grained 34-class hard-negative modeling gives a cleaner N/A boundary than collapsing all non-target gestures into one class.",
    widths: [28, 46, 13, 12, 12, 10, 10],
    percentCols: [4, 5, 6],
    decimalCols: [3, 7],
    highlightRows: [3],
  },
  {
    sheet: "03_Loss",
    title: "Table 3. Loss design",
    note:
      "Loss and class weighting are compared as an engineering bundle. A fully isolated loss-vs-weight analysis would require CE+weight and Focal+no-weight runs.",
    headers: ["Setting", "Run", "Tuned Score", "Tuned Acc", "Target Acc", "FA Rate", "Size"],
    rows: [
      ["AllCat + Focal + class weight", "ablation_allcat_focal_weight_mpc3000_e30_eval", 0.8200, 0.9901, 0.9533, 0.0035, 0.426],
      ["AllCat + CE + no class weight", "ablation_allcat_ce_noweight_mpc3000_e30_eval", 0.8220, 0.9901, 0.9553, 0.0038, 0.426],
    ],
    conclusion:
      "Plain CE is slightly better in this balanced setting; focal loss and class weighting do not clearly improve the local challenge score.",
    widths: [31, 46, 13, 12, 12, 10, 10],
    percentCols: [4, 5, 6],
    decimalCols: [3, 7],
    highlightRows: [3],
  },
  {
    sheet: "04_Threshold",
    title: "Table 4. Reject threshold calibration",
    note:
      "Argmax directly selects the highest-probability class. Tuned threshold introduces rejection rules to reduce false triggers under the -2 false-trigger penalty.",
    headers: ["Model", "Argmax Score", "Tuned Score", "Argmax FA", "Tuned FA", "Effect"],
    rows: [
      ["Collapsed N/A + Focal", 0.3680, 0.7953, 0.0474, 0.0051, "Huge improvement"],
      ["AllCat + Focal Medium", 0.8000, 0.8200, 0.0031, 0.0035, "Better target recall"],
      ["AllCat + CE Medium", 0.8053, 0.8220, 0.0037, 0.0038, "Best tuned score"],
      ["AllCat + Focal Small", 0.7913, 0.8113, 0.0034, 0.0044, "Better total score"],
      ["AllCat + Focal Large", 0.7960, 0.8160, 0.0035, 0.0038, "Mild improvement"],
    ],
    conclusion:
      "Threshold tuning is essential for the challenge metric, especially for the collapsed N/A model where argmax produces many false triggers.",
    widths: [28, 14, 14, 12, 12, 24],
    percentCols: [4, 5],
    decimalCols: [2, 3],
    highlightRows: [4],
  },
  {
    sheet: "05_Capacity_Size",
    title: "Table 5. Model capacity and size trade-off under fixed training setting",
    note:
      "This is the clean size/capacity ablation: all rows use AllCat + Focal + class weight and differ only in MLP hidden dimensions.",
    headers: ["Capacity", "Hidden Dims", "Size", "Size Points", "Tuned Score", "Tuned Acc", "Target Acc", "FA Rate", "Proxy Total / 90"],
    rows: [
      ["Small", "128,64", 0.172, 29.48, 0.8113, 0.9894, 0.9540, 0.0044, 78.16],
      ["Medium", "256,128,64", 0.426, 28.72, 0.8200, 0.9901, 0.9533, 0.0035, 77.92],
      ["Large", "512,256,128", 1.156, 26.53, 0.8160, 0.9898, 0.9533, 0.0038, 75.49],
    ],
    conclusion:
      "Under the fixed AllCat + Focal setting, Medium has the best tuned score, but Small has the best size-aware proxy total.",
    widths: [12, 16, 10, 13, 13, 12, 12, 10, 15],
    percentCols: [6, 7, 8],
    decimalCols: [3, 4, 5, 9],
    highlightRows: [5],
  },
  {
    sheet: "06_Final_Selection",
    title: "Table 6. Final candidate selection summary",
    note:
      "This table is not a clean ablation because label design, loss, and capacity are mixed. Use it only as a final model-selection summary.",
    headers: ["Candidate", "Role", "Size", "Size Points", "Tuned Score", "Proxy Total / 90"],
    rows: [
      ["AllCat + CE Medium", "Best pure tuned score", 0.426, 28.72, 0.8220, 78.04],
      ["AllCat + Focal Small", "Best size-performance trade-off", 0.172, 29.48, 0.8113, 78.16],
      ["AllCat + Focal Medium", "Balanced focal baseline", 0.426, 28.72, 0.8200, 77.92],
      ["Collapsed N/A + Focal Medium", "N/A design baseline", 0.419, 28.74, 0.7953, 76.46],
    ],
    conclusion:
      "Use AllCat + CE Medium if prioritizing pure local score; use AllCat + Focal Small if prioritizing size-aware proxy total.",
    widths: [28, 34, 10, 13, 13, 16],
    percentCols: [],
    decimalCols: [3, 4, 5, 6],
    highlightRows: [5],
  },
];

const overviewHeaders = ["Axis", "Best / Key Setting", "Key Metric", "Main Interpretation"];
const overviewRows = [
  ["Data Quality", "Clean landmark data", "Score 0.9731; Acc 99.23%", "Data cleaning is the largest observed performance driver."],
  ["N/A Label Design", "34-class AllCat then map to N/A", "Tuned Score 0.8200; FA 0.35%", "Fine-grained hard-negative modeling improves N/A rejection."],
  ["Loss Design", "AllCat + CE + no class weight", "Tuned Score 0.8220", "Plain CE slightly outperforms the focal/weighted bundle in this balanced setup."],
  ["Reject Threshold", "Tuned threshold", "Collapsed model score 0.3680 to 0.7953", "Reject calibration is critical because false triggers receive -2 points."],
  ["Capacity / Size", "Small vs Medium vs Large under AllCat + Focal", "Small proxy 78.16; Medium tuned score 0.8200", "This is the clean size/capacity ablation because only hidden dimensions change."],
  ["Final Selection", "CE Medium vs Focal Small", "Best tuned score 0.8220 vs best proxy 78.16", "This is a model-selection summary, not a clean ablation axis."],
];

function colLetter(n) {
  let s = "";
  while (n > 0) {
    const mod = (n - 1) % 26;
    s = String.fromCharCode(65 + mod) + s;
    n = Math.floor((n - mod) / 26);
  }
  return s;
}

function rangeAddress(startRow, startCol, rowCount, colCount) {
  const endRow = startRow + rowCount - 1;
  const endCol = startCol + colCount - 1;
  return `${colLetter(startCol)}${startRow}:${colLetter(endCol)}${endRow}`;
}

function writeTable(sheet, config) {
  const totalCols = config.headers.length;
  const lastCol = colLetter(totalCols);

  const title = sheet.getRange(`A1:${lastCol}1`);
  title.merge();
  title.values = [[config.title]];
  title.format.fill = { color: COLORS.navy };
  title.format.font = { bold: true, color: "#FFFFFF", size: 14 };
  title.format.horizontalAlignment = "left";
  title.format.verticalAlignment = "middle";
  title.format.rowHeight = 28;

  const subtitle = sheet.getRange(`A2:${lastCol}2`);
  subtitle.merge();
  subtitle.values = [[config.conclusion]];
  subtitle.format.fill = { color: COLORS.light };
  subtitle.format.font = { italic: true, color: COLORS.text, size: 10 };
  subtitle.format.wrapText = true;
  subtitle.format.rowHeight = 34;

  const data = [config.headers, ...config.rows];
  const tableAddress = rangeAddress(4, 1, data.length, totalCols);
  const tableRange = sheet.getRange(tableAddress);
  tableRange.values = data;
  tableRange.format.borders = { preset: "all", style: "thin", color: COLORS.border };
  tableRange.format.verticalAlignment = "middle";
  tableRange.format.wrapText = true;

  const header = sheet.getRange(`A4:${lastCol}4`);
  header.format.fill = { color: COLORS.header };
  header.format.font = { bold: true, color: COLORS.text };
  header.format.horizontalAlignment = "center";

  const body = sheet.getRange(rangeAddress(5, 1, config.rows.length, totalCols));
  body.format.fill = { color: "#FFFFFF" };
  body.format.font = { color: COLORS.text, size: 10 };

  for (let r = 0; r < config.rows.length; r += 1) {
    if (r % 2 === 1) {
      sheet.getRange(rangeAddress(5 + r, 1, 1, totalCols)).format.fill = { color: COLORS.light };
    }
  }

  for (const row of config.highlightRows ?? []) {
    sheet.getRange(rangeAddress(row, 1, 1, totalCols)).format.fill = { color: COLORS.green };
  }

  for (const col of config.percentCols ?? []) {
    sheet.getRange(rangeAddress(5, col, config.rows.length, 1)).setNumberFormat("0.00%");
    sheet.getRange(rangeAddress(5, col, config.rows.length, 1)).format.horizontalAlignment = "right";
  }
  for (const col of config.decimalCols ?? []) {
    sheet.getRange(rangeAddress(5, col, config.rows.length, 1)).setNumberFormat("0.0000");
    sheet.getRange(rangeAddress(5, col, config.rows.length, 1)).format.horizontalAlignment = "right";
  }

  const noteRow = 5 + config.rows.length + 1;
  const note = sheet.getRange(`A${noteRow}:${lastCol}${noteRow}`);
  note.merge();
  note.values = [[`Note. ${config.note}`]];
  note.format.fill = { color: COLORS.subheader };
  note.format.font = { color: COLORS.muted, size: 9, italic: true };
  note.format.wrapText = true;
  note.format.rowHeight = 36;

  for (let i = 0; i < config.widths.length; i += 1) {
    sheet.getRange(`${colLetter(i + 1)}:${colLetter(i + 1)}`).format.columnWidth = config.widths[i];
  }

  sheet.getRange(`A1:${lastCol}${noteRow}`).format.borders = {
    top: { style: "thin", color: COLORS.border },
    bottom: { style: "thin", color: COLORS.border },
    left: { style: "thin", color: COLORS.border },
    right: { style: "thin", color: COLORS.border },
  };
  sheet.freezePanes.freezeRows(4);
  try {
    const excelTable = sheet.tables.add(tableAddress, true, `${config.sheet.replace(/[^A-Za-z0-9]/g, "")}Table`);
    excelTable.style = "TableStyleMedium2";
    excelTable.showFilterButton = true;
  } catch (err) {
    console.warn(`table-warning ${config.sheet}: ${err.message}`);
  }
}

function writeOverview(sheet) {
  sheet.getRange("A1:D1").merge();
  sheet.getRange("A1:D1").values = [["Ablation Study Tables — Academic Summary"]];
  sheet.getRange("A1:D1").format.fill = { color: COLORS.navy };
  sheet.getRange("A1:D1").format.font = { bold: true, color: "#FFFFFF", size: 15 };
  sheet.getRange("A1:D1").format.rowHeight = 30;

  sheet.getRange("A2:D2").merge();
  sheet.getRange("A2:D2").values = [[
    "Use this sheet as a report-facing index. Each following worksheet contains one ablation axis with the corresponding academic table, note, and interpretation.",
  ]];
  sheet.getRange("A2:D2").format.fill = { color: COLORS.light };
  sheet.getRange("A2:D2").format.font = { italic: true, color: COLORS.text, size: 10 };
  sheet.getRange("A2:D2").format.wrapText = true;
  sheet.getRange("A2:D2").format.rowHeight = 34;

  const data = [overviewHeaders, ...overviewRows];
  const range = sheet.getRange(`A4:D${4 + data.length - 1}`);
  range.values = data;
  range.format.borders = { preset: "all", style: "thin", color: COLORS.border };
  range.format.wrapText = true;
  range.format.verticalAlignment = "middle";
  sheet.getRange("A4:D4").format.fill = { color: COLORS.header };
  sheet.getRange("A4:D4").format.font = { bold: true, color: COLORS.text };
  sheet.getRange("A5:D10").format.fill = { color: "#FFFFFF" };
  for (let r = 6; r <= 10; r += 2) sheet.getRange(`A${r}:D${r}`).format.fill = { color: COLORS.light };

  sheet.getRange("A:A").format.columnWidth = 20;
  sheet.getRange("B:B").format.columnWidth = 34;
  sheet.getRange("C:C").format.columnWidth = 26;
  sheet.getRange("D:D").format.columnWidth = 58;
  sheet.freezePanes.freezeRows(4);
  try {
    const excelTable = sheet.tables.add(`A4:D${4 + data.length - 1}`, true, "OverviewTable");
    excelTable.style = "TableStyleMedium2";
    excelTable.showFilterButton = true;
  } catch (err) {
    console.warn(`table-warning Overview: ${err.message}`);
  }
}

const workbook = Workbook.create();
const overview = workbook.worksheets.getOrAdd("Overview", { renameFirstIfOnlyNewSpreadsheet: true });
writeOverview(overview);

for (const config of axisTables) {
  const sheet = workbook.worksheets.add(config.sheet);
  writeTable(sheet, config);
}

const summary = await workbook.inspect({
  kind: "workbook,sheet,table",
  tableMaxRows: 8,
  tableMaxCols: 8,
  tableMaxCellChars: 80,
});
console.log(summary.ndjson);

const errors = await workbook.inspect({
  kind: "match",
  searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A",
  options: { useRegex: true, maxResults: 100 },
  summary: "formula error scan",
});
console.log(errors.ndjson);

await fs.mkdir(outDir, { recursive: true });
for (const item of [
  { sheetName: "Overview", range: "A1:D10" },
  ...axisTables.map((t) => ({
    sheetName: t.sheet,
    range: `A1:${colLetter(t.headers.length)}${t.rows.length + 6}`,
  })),
]) {
  try {
    await workbook.render({ sheetName: item.sheetName, range: item.range, format: "png", scale: 2 });
  } catch (err) {
    console.warn(`render-warning ${item.sheetName}: ${err.message}`);
  }
}

const output = await SpreadsheetFile.exportXlsx(workbook);
await output.save(outPath);
console.log(`saved=${outPath}`);
