// Markdown → Word (.docx) for the submission documents (Start Here, Reflective Summary).
//   cd docs/submission ; node md_to_docx.js <input.md> <output.docx>
// Handles: headings (#, ##, ###), paragraphs whose lines are wrapped in the source (joined back together),
// bullet and numbered lists (with wrapped continuation lines; numbering continues within one list),
// tables (| a | b |), **bold**, *italic*, `code`, [text](url) links, and "---" rules (ignored).
const fs = require("fs");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, LevelFormat, AlignmentType, ExternalHyperlink,
  Table, TableRow, TableCell, WidthType, BorderStyle, ShadingType,
} = require("docx");

const [src, out] = process.argv.slice(2);
const lines = fs.readFileSync(src, "utf8").replace(/\r/g, "").split("\n");
const FONT = "Arial", SIZE = 22, BLUE = "2A78D6";

function runs(text, base = {}) {
  const out = [];
  const re = /(\*\*[^*]+\*\*|\*[^*\s][^*]*\*|`[^`]+`|\[[^\]]+\]\([^)]+\)|https?:\/\/[^\s)|]+)/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), ...base }));
    const t = m[0];
    if (t.startsWith("**")) out.push(new TextRun({ text: t.slice(2, -2), bold: true, ...base }));
    else if (t.startsWith("`")) out.push(new TextRun({ text: t.slice(1, -1), font: "Consolas", ...base }));
    else if (t.startsWith("[")) {
      const [, label, url] = t.match(/\[([^\]]+)\]\(([^)]+)\)/);
      out.push(new ExternalHyperlink({ link: url, children: [new TextRun({ text: label, style: "Hyperlink", ...base })] }));
    } else if (t.startsWith("http")) {
      out.push(new ExternalHyperlink({ link: t, children: [new TextRun({ text: t, style: "Hyperlink", ...base })] }));
    } else out.push(new TextRun({ text: t.slice(1, -1), italics: true, ...base }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), ...base }));
  return out;
}

function table(rows) {
  const cells = rows.filter(r => !/^\|\s*:?-{3,}/.test(r))
    .map(r => r.trim().replace(/^\||\|$/g, "").split("|").map(c => c.trim()));
  const n = Math.max(...cells.map(r => r.length));
  const widths = n === 2 ? [32, 68] : Array(n).fill(100 / n);
  const border = { style: BorderStyle.SINGLE, size: 4, color: "C3C2B7" };
  return new Table({
    width: { size: 100, type: WidthType.PERCENTAGE },
    rows: cells.map((r, i) => new TableRow({
      tableHeader: i === 0,
      children: Array.from({ length: n }, (_, j) => new TableCell({
        width: { size: widths[j], type: WidthType.PERCENTAGE },
        borders: { top: border, bottom: border, left: border, right: border },
        shading: i === 0 ? { type: ShadingType.CLEAR, color: "auto", fill: "EEF4FC" } : undefined,
        margins: { top: 60, bottom: 60, left: 100, right: 100 },
        children: [new Paragraph({ children: runs(r[j] || "", i === 0 ? { bold: true, size: 20 } : { size: 20 }) })],
      })),
    })),
  });
}

const children = [];
let numberedInstance = 0, inNumbered = false;
let i = 0;
while (i < lines.length) {
  const t = lines[i].trim();
  if (!t || t === "---") { i++; inNumbered = false; continue; }
  const h = t.match(/^(#{1,3}) (.*)$/);
  if (h) {
    const level = [HeadingLevel.TITLE, HeadingLevel.HEADING_1, HeadingLevel.HEADING_2][h[1].length - 1];
    children.push(new Paragraph({ heading: level, children: runs(h[2]) }));
    i++; inNumbered = false; continue;
  }
  if (t.startsWith("|")) {
    const rows = [];
    while (i < lines.length && lines[i].trim().startsWith("|")) rows.push(lines[i++].trim());
    children.push(table(rows), new Paragraph({ spacing: { after: 120 }, children: [] }));
    inNumbered = false; continue;
  }
  const bullet = t.match(/^[-*] (.*)$/), num = t.match(/^\d+\. (.*)$/);
  // gather wrapped continuation lines: until a blank line, a heading, a table, or a new list item
  let text = bullet ? bullet[1] : num ? num[1] : t;
  i++;
  while (i < lines.length) {
    const nx = lines[i].trim();
    if (!nx || /^(#{1,3} |\||[-*] |\d+\. |---$)/.test(nx)) break;
    if (/^\*\*[^*]+:\*\*/.test(nx)) break;                 // "**Label:** value" lines stay on their own line
    text += " " + nx; i++;
  }
  if (bullet) {
    children.push(new Paragraph({ numbering: { reference: "bullets", level: 0 }, spacing: { after: 80 }, children: runs(text) }));
    inNumbered = false;
  } else if (num) {
    if (!inNumbered) numberedInstance++;
    inNumbered = true;
    children.push(new Paragraph({ numbering: { reference: "numbers", level: 0, instance: numberedInstance },
      spacing: { after: 80 }, children: runs(text) }));
  } else {
    children.push(new Paragraph({ spacing: { after: 140 }, children: runs(text) }));
    inNumbered = false;
  }
}

const doc = new Document({
  styles: {
    default: { document: { run: { font: FONT, size: SIZE } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", run: { font: FONT, size: 36, bold: true }, paragraph: { spacing: { after: 240 } } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 28, bold: true, color: BLUE }, paragraph: { spacing: { before: 280, after: 120 } } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 24, bold: true }, paragraph: { spacing: { before: 200, after: 100 } } },
    ],
  },
  numbering: { config: [
    { reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] },
    { reference: "numbers", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 540, hanging: 360 } } } }] },
  ] },
  sections: [{ properties: { page: { margin: { top: 1080, bottom: 1080, left: 1080, right: 1080 } } }, children }],
});
Packer.toBuffer(doc).then(b => { fs.writeFileSync(out, b); console.log("wrote", out); });
