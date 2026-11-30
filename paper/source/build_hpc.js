// Project 6 deck from the A100 results (data_hpc.json, written by prep_hpc.py). Usage: node build_hpc.js <out.pptx>
const pptxgen = require("pptxgenjs");
const fs = require("fs");
const path = require("path");
const { applyTheme } = require(process.env.PPTX_SKILL + "/scripts/apply_theme.js");

const D = JSON.parse(fs.readFileSync(path.join(__dirname, "data_hpc.json"), "utf8"));
const OUT = process.argv[2] || "deck.pptx";

const THEME = {
  name: "Needle",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1B2430", lt1: "FFFFFF", dk2: "0F4C5C", lt2: "EEF3F4",
    accent1: "E09F3E", accent2: "0F4C5C", accent3: "9AA5AE", accent4: "5F6B76",
    accent5: "C8553D", accent6: "5B8E7D", hlink: "0F4C5C", folHlink: "5F6B76",
  },
};
const HEX = { ink: "1B2430", teal: "0F4C5C", amber: "E09F3E", grey: "9AA5AE", dgrey: "5F6B76", rust: "C8553D", mist: "EEF3F4", green: "5B8E7D", white: "FFFFFF", line: "D5DCDF" };
const MCOL = { chung: HEX.grey, lts_bert: HEX.dgrey, anchoral_lr_query: "9CC3CC", anchoral_lr_oracle: "5C93A1", qsb: HEX.amber, qsb_bert: HEX.teal, qsb_auto: "F2C27D", qsb_auto_hy: HEX.green, seals: HEX.rust, keyword_llm: "D9A59A", qsb_synth: "B5762A", qsb_anchor: "7FA89A" };
const MNAME = { chung: "Chung (random+LR)", lts_bert: "LTS (BERT)", anchoral_lr_query: "AnchorAL, query start", anchoral_lr_oracle: "AnchorAL, oracle start", qsb: "QSB (LR)", qsb_bert: "QSB+BERT", qsb_auto: "QSB-Auto (LR)", qsb_auto_hy: "QSB-Auto hybrid", seals: "SEALS (kNN, query seeds)", keyword_llm: "Qwen keyword rules", qsb_synth: "QSB, Qwen synthetic seeds", qsb_anchor: "QSB-Anchor" };
const SHORT = { chung: "Chung", lts_bert: "LTS", anchoral_lr_query: "AnchorAL-Q", anchoral_lr_oracle: "AnchorAL-O", qsb: "QSB", qsb_bert: "QSB+BERT", qsb_auto: "QSB-Auto", qsb_auto_hy: "Auto hybrid", seals: "SEALS", keyword_llm: "Keywords", qsb_synth: "QSB-Synth", qsb_anchor: "QSB-Anchor" };

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Finding rare positives fast";
pres.author = "Project 6 team";
const C = pres.SchemeColor;

// ---------------------------------------------------------------- layouts
pres.defineSlideMaster({
  title: "TITLE_DARK",
  background: { color: HEX.ink },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.0, w: 11.7, h: 1.6, fontSize: 44, bold: true, color: C.background1, valign: "bottom", align: "left", fontFace: THEME.headFontFace }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 3.8, w: 11.7, h: 2.4, fontSize: 20, color: "CADCE0", valign: "top" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: HEX.white },
  margin: [0.5, 0.6, 0.6, 0.6],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.95, fontSize: 28, bold: true, color: C.text1, valign: "middle", fontFace: THEME.headFontFace }, text: "" } },
  ],
  slideNumber: { x: 12.45, y: 7.0, w: 0.5, h: 0.3, fontSize: 10, color: HEX.dgrey },
});

function content(section, title) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  return s;
}
function txt(s, text, o) { s.addText(text, { isTextBox: true, margin: 0, fontSize: 15, color: HEX.ink, valign: "top", ...o }); }
function card(s, x, y, w, h, fill) { s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: fill || HEX.mist }, line: { color: fill || HEX.mist }, rectRadius: 0.08 }); }
function outline(s, x, y, w, h) { s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: HEX.white }, line: { color: HEX.line, width: 1 }, rectRadius: 0.08 }); }
const f2 = v => v.toFixed(2), f3 = v => v.toFixed(3);
const comma = v => Math.round(v).toLocaleString("en-US");
const G = D.gold.overall, Q = D.llm.overall;
const chartBase = () => ({
  catAxisLabelColor: HEX.dgrey, valAxisLabelColor: HEX.dgrey, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
  dataLabelFontFace: "+mn-lt", titleFontFace: "+mn-lt", legendFontFace: "+mn-lt", catAxisLabelFontSize: 11, valAxisLabelFontSize: 11, dataLabelFontSize: 11,
  valGridLine: { color: "E3E8EA", size: 0.5 }, catGridLine: { style: "none" }, showLegend: false, showValue: true, dataLabelColor: HEX.ink,
  titleColor: HEX.ink, titleFontSize: 14, showTitle: true,
});
function sign(cond, m, b, k) { const r = D[cond].sign[`${m}|${b}|${k}`]; return r; }
function wl(cond, m, b, k) { const r = sign(cond, m, b, k); return `${r.w}–${r.l}`; }
function pfmt(p) { if (p < 1e-3) { const e = Math.floor(Math.log10(p)); return `p<1e${e + 1}`; } return `p=${p.toFixed(p < 0.01 ? 3 : 2)}`; }
const tbl = { border: { type: "solid", pt: 0.5, color: HEX.line }, valign: "middle", color: HEX.ink, fontFace: "Calibri" };
const head = cells => cells.map(t => ({ text: t, options: { bold: true, color: HEX.white, fill: { color: HEX.teal } } }));

const ppcChung = G.qsb.ppc_true / G.chung.ppc_true, ppcLts = G.qsb.ppc_true / G.lts_bert.ppc_true;
const spdE2E = G.lts_bert.t_total_s / G.qsb.t_total_s, spdQ = G.lts_bert.t_per_query_reused_emb_s / G.qsb.t_per_query_reused_emb_s;
const WG = D.gold.wins, WQ = D.llm.wins;
const N = D.n_runs_per_method;
const M3 = ["ppc_true", "kinds_coverage", "proxy_f1"];

// ---------------------------------------------------------------- 1 title
pres.addSection({ title: "Opening" });
let s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Opening" });
s.addText("Finding rare positives fast", { placeholder: "title" });
s.addText("Reproducing Chung et al. (SIGMOD 2026), LTS (SIGMOD 2025), AnchorAL (NAACL 2024) and SEALS (AAAI 2022) on the QSB datasets, and testing whether QSB beats them on positives per LLM call, kinds found and gold F1 at query-engine speed\nProject 6, Direction B · NYU Data Engineering · November 2026 · all runs on NYU Burst A100s", { placeholder: "body" });
s.addNotes("Question from the handout: can we get LTS-quality proxies at query-engine speed when positives are needles? We re-implemented both papers faithfully, added AnchorAL as a third baseline, and ran everything on the same data, labels and budgets on A100 GPUs.");

// ---------------------------------------------------------------- 2 answer up front
s = content("Opening", "Yes: QSB beats both papers on all three values, 3× faster than LTS");
const stats = [
  [`${ppcChung.toFixed(1)}×`, `true positives per LLM call vs Chung (${ppcLts.toFixed(1)}× vs LTS)`],
  [`+${f2(G.qsb.kinds_coverage - G.chung.kinds_coverage)}`, `kinds covered vs Chung, share of 20 positive clusters (+${f2(G.qsb.kinds_coverage - G.lts_bert.kinds_coverage)} vs LTS)`],
  [`+${f2(G.qsb.proxy_f1 - G.chung.proxy_f1)}`, `gold F1 vs Chung, QSB with an LR proxy (+${f2(G.qsb.proxy_f1 - G.lts_bert.proxy_f1)} vs LTS)`],
  [`${spdE2E.toFixed(1)}×`, `faster than LTS end to end on an A100; ${spdQ.toFixed(0)}× once embeddings exist`],
];
stats.forEach(([big, lab], i) => {
  const x = 0.6 + i * 3.05;
  card(s, x, 1.6, 2.85, 2.9);
  txt(s, big, { x: x + 0.25, y: 1.9, w: 2.4, h: 1.1, fontSize: 52, bold: true, color: HEX.teal, fontFace: THEME.headFontFace });
  txt(s, lab, { x: x + 0.25, y: 3.15, w: 2.4, h: 1.25, fontSize: 14, color: HEX.dgrey });
});
txt(s, [
  { text: `Above both papers on all three values in ${WG.qsb.all3} of ${WG.qsb.n} settings with gold labels, ${WQ.qsb.all3} of ${WQ.qsb.n} with real Qwen2.5-14B labels`, options: { bold: true, breakLine: true } },
  { text: `Every gold-label loss is in the two common-positive settings (Toxic 7.9%, Shark 5.5%), where QSB-Auto recovers the F1. `, options: {} },
  { text: `Our switching variant, QSB-Switch, has the best gold F1 of all methods (${f3(G.qsb_switch.proxy_f1)}). SEALS still finds the most positives per call (${f3(G.seals.ppc_true)}): no single method tops all three values.`, options: { color: HEX.rust } },
], { x: 0.6, y: 4.85, w: 12.1, h: 1.7, fontSize: 16 });
s.addNotes(`All numbers are gold-label means over ${N} paired runs per method. Positives per call is always counted with the gold labels, never the labeler's answers (on Shark's pool these are the labels shipped with LTS; only its 499 test ads are expert-labelled). The F1 card uses QSB with its cheap LR proxy, the handout's main configuration; QSB+BERT adds a little F1 at the cost of one BERT fine-tune.`);

// ---------------------------------------------------------------- 3 the papers
pres.addSection({ title: "Background" });
s = content("Background", "Both papers break at needle prevalence, for different reasons");
const papers = [
  ["Chung et al., SIGMOD 2026", "Random 200–1,000 rows → LLM labels → balanced LR on embeddings; fall back to the LLM if the proxy's training accuracy is more than 0.1 below the LLM's",
    `At 0.5% positives, 500 random labels hold 1–5 positives. The fallback check still passes in ${Math.round((1 - D.gold.chung_fallback_rate) * 100)}% of runs: 97% accuracy on a 99%-negative sample is easy.`],
  ["Barbosa et al. (LTS), SIGMOD 2025", "LDA topics + one-cluster Thompson bandit; reward = new BERT beats the best F1 on ~500 expert rows; bert-base fine-tuned every round",
    `With few positives the first BERT already scores a high weighted F1, so later rounds rarely beat it: ${D.gold.lts_accepted.toFixed(1)} of 10 rounds rewarded on average, and the bandit samples almost blindly.`],
];
papers.forEach(([h, what, why], i) => {
  const x = 0.6 + i * 6.15;
  card(s, x, 1.55, 5.9, 4.9);
  txt(s, h, { x: x + 0.3, y: 1.8, w: 5.3, h: 0.5, fontSize: 20, bold: true, color: HEX.teal, fontFace: THEME.headFontFace });
  txt(s, "What it does", { x: x + 0.3, y: 2.45, w: 5.3, h: 0.35, fontSize: 13, bold: true, color: HEX.dgrey });
  txt(s, what, { x: x + 0.3, y: 2.8, w: 5.3, h: 1.5, fontSize: 16 });
  txt(s, "Why it fails on needles", { x: x + 0.3, y: 4.35, w: 5.3, h: 0.35, fontSize: 13, bold: true, color: HEX.rust });
  txt(s, why, { x: x + 0.3, y: 4.7, w: 5.3, h: 1.6, fontSize: 16 });
});
s.addNotes("Both failures share a root: neither sampler goes looking for positives before it has some. Chung samples uniformly; LTS rewards F1 improvements that cannot be measured without positives.");

// ---------------------------------------------------------------- 4 setup
s = content("Background", "Same data, labels, budget and hardware for every method");
const rows = [
  ["Dataset", "Rows", "Positive =", "Positive rates run"],
  ["Toxic Conversations", "99,583", "toxic (human label)", "7.9% (natural), 1%, 0.5%"],
  ["Jigsaw threat", "159,571", "threat", "0.30% (natural)"],
  ["Jigsaw severe", "159,571", "threat, identity hate, severe toxic", "1.9% (natural), 0.5%"],
  ["LTS Shark (eBay)", "14,990", "real shark / ray / chimaera product", "5.5% (natural), 1%, 0.5%"],
].map((r, i) => r.map(c => ({ text: c, options: { bold: i === 0, color: i === 0 ? HEX.white : HEX.ink, fill: { color: i === 0 ? HEX.teal : (i % 2 ? HEX.white : HEX.mist) } } })));
s.addTable(rows, { ...tbl, x: 0.6, y: 1.55, w: 7.6, colW: [2.0, 1.1, 2.4, 2.1], fontSize: 14, rowH: 0.72 });
txt(s, [
  { text: "Headline budgets 500 and 2,000 LLM labels, plus 1,000 and 5,000 for a budget curve; QSB's 30% gold test split (Shark: 499 expert ads)", options: { bullet: true, breakLine: true } },
  { text: "Chung, LTS, AnchorAL and SEALS re-implemented from the papers and released code; Qwen also wrote keyword rules and synthetic positives", options: { bullet: true, breakLine: true } },
  { text: "LTS gets a free 500-row expert set with up to 20% positives, as in its paper", options: { bullet: true, breakLine: true } },
  { text: "Two label sources: gold labels (Shark pool: LTS's shipped labels), and Qwen2.5-14B answering every row", options: { bullet: true, breakLine: true } },
  { text: "NYU Burst: A100 40 GB for BERT, embeddings and Qwen; CPU nodes for the LR-only methods", options: { bullet: true } },
], { x: 8.6, y: 1.55, w: 4.1, h: 5.2, fontSize: 14, paraSpaceAfter: 8 });
const AH = D.a100_hours;
txt(s, `${N} runs per method and label source at the headline budgets (9 settings × 2 budgets × ${D.n_seeds} seeds), ${N} more for the budget curve. About ${Math.round(AH.headline + AH.budget_curve + AH.qwen_labelling)} A100-hours of measured compute.`, { x: 0.6, y: 5.45, w: 7.6, h: 0.9, fontSize: 14, color: HEX.dgrey });
s.addNotes("Deviations are applied equally or in the baselines' favour: MiniLM replaces Gecko or MPNet embeddings for every embedding method; LTS gets dynamic padding and fp16, which only make it faster; AnchorAL uses the same LR proxy as QSB and Chung.");

// ---------------------------------------------------------------- 5 QSB
pres.addSection({ title: "Method" });
s = content("Method", "QSB: five changes that make the cluster bandit find needles");
const steps = [
  ["Query seeds", "10% of budget on rows nearest the query, ≤3 per cluster"],
  ["50 k-means clusters", "prior from each centroid's similarity to the query"],
  ["Reward = positive", "never stuck at zero, unlike an F1 gain"],
  ["Per-slot draws", "rank by LR prob. + kNN-of-positives bonus"],
  ["15% random", "unbiased rows for calibration and a prevalence estimate"],
];
steps.forEach(([h, d], i) => {
  const x = 0.6 + i * 2.48;
  card(s, x, 1.6, 2.28, 2.5);
  s.addShape(pres.shapes.OVAL, { x: x + 0.2, y: 1.8, w: 0.55, h: 0.55, fill: { color: HEX.amber }, line: { color: HEX.amber } });
  txt(s, String(i + 1), { x: x + 0.2, y: 1.8, w: 0.55, h: 0.55, fontSize: 18, bold: true, color: HEX.ink, align: "center", valign: "middle" });
  txt(s, h, { x: x + 0.2, y: 2.5, w: 1.95, h: 0.45, fontSize: 16, bold: true, color: HEX.teal });
  txt(s, d, { x: x + 0.2, y: 2.95, w: 1.95, h: 1.05, fontSize: 13, color: HEX.ink });
});
outline(s, 0.6, 4.45, 5.95, 2.2);
txt(s, "QSB+BERT", { x: 0.85, y: 4.65, w: 5.5, h: 0.4, fontSize: 17, bold: true, color: HEX.teal });
txt(s, "QSB's labelled rows, then ONE bert-base fine-tune with LTS's recipe. BERT never enters the sampling loop.", { x: 0.85, y: 5.1, w: 5.5, h: 1.3, fontSize: 15 });
outline(s, 6.75, 4.45, 5.95, 2.2);
txt(s, "QSB-Auto (new)", { x: 7.0, y: 4.65, w: 5.5, h: 0.4, fontSize: 17, bold: true, color: HEX.teal });
txt(s, "Lower bound on prevalence = labelled positives + 95% bound from the random 15% × rows left. Above 2%: random share → 70%, and (hybrid) a BERT proxy. Tuned on 20 Newsgroups only.", { x: 7.0, y: 5.1, w: 5.5, h: 1.4, fontSize: 15 });
s.addNotes("QSB-Auto's threshold (2%) and random share (70%) were chosen on the 20 Newsgroups dev task at seeds 100-102 only. On the A100 runs it switched on every natural Toxic and Shark run and on none of the needle settings.");

// ---------------------------------------------------------------- 6 overall gold
pres.addSection({ title: "Results" });
s = content("Results", `QSB finds ${ppcLts.toFixed(1)}–${ppcChung.toFixed(0)}× more positives per call and covers more kinds`);
const MM = ["chung", "lts_bert", "anchoral_lr_query", "qsb", "qsb_bert"];
const metrics = [["ppc_true", "True positives per LLM call", "0.000"], ["kinds_coverage", "Kinds covered (share of 20)", "0.00"], ["proxy_f1", "Gold F1 of the proxy", "0.00"]];
metrics.forEach(([k, t, fmt], i) => {
  s.addChart(pres.charts.BAR, [{ name: t, labels: MM.map(m => SHORT[m]), values: MM.map(m => +G[m][k].toFixed(3)) }], {
    ...chartBase(), x: 0.5 + i * 4.15, y: 1.45, w: 4.0, h: 4.55, barDir: "col", title: t,
    chartColors: MM.map(m => MCOL[m]), dataLabelPosition: "outEnd", valAxisHidden: true, valGridLine: { style: "none" },
    dataLabelFormatCode: fmt, catAxisLabelFontSize: 10, valAxisMaxVal: Math.max(...MM.map(m => G[m][k])) * 1.18, valAxisMinVal: 0,
  });
});
txt(s, `Gold labels, means over ${N} runs. QSB vs LTS, paired wins–losses: positives/call ${wl("gold", "qsb", "lts_bert", "ppc_true")}, kinds ${wl("gold", "qsb", "lts_bert", "kinds_coverage")}, F1 ${wl("gold", "qsb", "lts_bert", "proxy_f1")}; vs Chung: ${wl("gold", "qsb", "chung", "ppc_true")}, ${wl("gold", "qsb", "chung", "kinds_coverage")}, ${wl("gold", "qsb", "chung", "proxy_f1")}. All p < 1e-5.`,
  { x: 0.6, y: 6.15, w: 12.1, h: 0.7, fontSize: 13, color: HEX.dgrey });
s.addNotes("Sign tests are paired over the (setting, budget, seed) runs. AnchorAL with the query start is shown here; its oracle start, which is handed 5 known positives, is compared separately on the AnchorAL slide.");

// ---------------------------------------------------------------- 7 win map
s = content("Results", "With gold labels it wins all three at every needle setting");
const settingsOrder = [
  ["jigsaw_threat|natural", "Jigsaw threat", "0.30%"], ["toxic_conv|0.005", "Toxic", "0.5%"], ["jigsaw_severe|0.005", "Jigsaw severe", "0.5%"],
  ["lts_shark|0.005", "Shark", "0.5%"], ["toxic_conv|0.01", "Toxic", "1%"], ["lts_shark|0.01", "Shark", "1%"],
  ["jigsaw_severe|natural", "Jigsaw severe", "1.9%"], ["lts_shark|natural", "Shark", "5.5%"], ["toxic_conv|natural", "Toxic", "7.9%"],
];
function verdict(cond, key, m) {
  const r = D[cond].per_setting[key];
  const lost = [["ppc_true", "pos/call"], ["kinds_coverage", "kinds"], ["proxy_f1", "F1"]]
    .filter(([k]) => !(r[m][k] > r.chung[k] && r[m][k] > r.lts_bert[k])).map(([, n]) => n);
  return lost.length ? { text: "lost " + lost.join(", "), options: { fill: { color: "F6DCD6" } } } : { text: "wins all 3", options: { fill: { color: "FBE7C6" } } };
}
const hdr7 = head(["Dataset", "Positives", "Gold, 500", "Gold, 2,000", "Qwen, 500", "Qwen, 2,000", "F1 at 2,000 (gold): Chung / LTS / QSB"]);
const body7 = settingsOrder.map(([k, name, rate]) => {
  const r = D.gold.per_setting[k + "|2000"];
  return [{ text: name }, { text: rate }, verdict("gold", k + "|500", "qsb"), verdict("gold", k + "|2000", "qsb"), verdict("llm", k + "|500", "qsb"), verdict("llm", k + "|2000", "qsb"),
    { text: `${f2(r.chung.proxy_f1)} / ${f2(r.lts_bert.proxy_f1)} / ${f2(r.qsb.proxy_f1)}` }];
});
s.addTable([hdr7, ...body7], { ...tbl, x: 0.6, y: 1.45, w: 12.1, colW: [1.75, 1.05, 1.55, 1.55, 1.55, 1.55, 3.1], fontSize: 12, rowH: 0.46 });
txt(s, "Sorted by positive rate. “wins all 3” = above Chung AND LTS on true positives per call, kinds and F1 (mean of 5 seeds). Qwen columns: every label comes from Qwen2.5-14B.", { x: 0.6, y: 6.25, w: 12.1, h: 0.6, fontSize: 12, color: HEX.dgrey });
s.addNotes("With gold labels the only losses are F1 in the two common-positive settings: QSB over-exploits a few rich clusters there and its LR proxy is trained on a positive-heavy sample. With Qwen labels two more settings slip on one value.");

// ---------------------------------------------------------------- 8 Qwen labeler
s = content("Results", "A real LLM labeler: Qwen2.5-14B read all 434,000 rows");
const QT = [["lts_shark", "LTS Shark"], ["toxic_conv", "Toxic"], ["jigsaw_threat", "Jigsaw threat"], ["jigsaw_severe", "Jigsaw severe"]];
const hdr8 = head(["Task", "Rows", "Qwen says yes", "Precision", "Recall", "F1 vs human"]);
const body8 = QT.map(([t, n]) => { const q = D.qwen[t]; return [{ text: n }, { text: comma(q.rows) }, { text: comma(q.positive) }, { text: f2(q.precision) }, { text: f2(q.recall) }, { text: f2(q.f1), options: { bold: true } }]; });
s.addTable([hdr8, ...body8], { ...tbl, x: 0.6, y: 1.5, w: 7.4, colW: [1.7, 1.15, 1.35, 1.05, 1.0, 1.15], fontSize: 14, rowH: 0.6 });
card(s, 8.4, 1.5, 4.3, 4.6);
txt(s, "What it means for the comparison", { x: 8.65, y: 1.7, w: 3.9, h: 0.4, fontSize: 16, bold: true, color: HEX.teal });
txt(s, [
  { text: "Shark: Qwen agrees with the experts (F1 0.89)", options: { bullet: true, breakLine: true } },
  { text: "Toxicity tasks: Qwen over-calls, 3–5 false alarms per true positive", options: { bullet: true, breakLine: true } },
  { text: "Every method buys from the same Qwen answers; positives per call is still counted with the gold labels, so false alarms cannot inflate it", options: { bullet: true, breakLine: true } },
  { text: `Cost: ${D.qwen_s_per_row.toFixed(4)} s per row batched on one A100; ~${Math.round(Q.qsb.tok_per_call)} tokens per call`, options: { bullet: true } },
], { x: 8.65, y: 2.2, w: 3.85, h: 3.8, fontSize: 14, paraSpaceAfter: 6 });
txt(s, "Temperature 0, the same few-shot prompts as the Gemini calibration; texts cut at 2,000 characters. 2 of 434k answers did not parse.", { x: 0.6, y: 4.75, w: 7.4, h: 0.8, fontSize: 13, color: HEX.dgrey });
s.addNotes("Precision and recall are against the human labels of every row (Shark: the 499 expert test ads). Qwen is a real, imperfect labeler, which tests whether the ranking survives the label noise a deployed system would see.");

// ---------------------------------------------------------------- 9 Qwen results
s = content("Results", "With Qwen's noisy labels, QSB still leads the papers on every value");
const MQ = ["chung", "lts_bert", "anchoral_lr_query", "qsb", "qsb_auto_hy"];
metrics.forEach(([k, t, fmt], i) => {
  s.addChart(pres.charts.BAR, [{ name: t, labels: MQ.map(m => SHORT[m]), values: MQ.map(m => +Q[m][k].toFixed(3)) }], {
    ...chartBase(), x: 0.5 + i * 4.15, y: 1.45, w: 4.0, h: 4.55, barDir: "col", title: t,
    chartColors: MQ.map(m => MCOL[m]), dataLabelPosition: "outEnd", valAxisHidden: true, valGridLine: { style: "none" },
    dataLabelFormatCode: fmt, catAxisLabelFontSize: 10, valAxisMaxVal: Math.max(...MQ.map(m => Q[m][k])) * 1.18, valAxisMinVal: 0,
  });
});
txt(s, `Qwen labels, means over ${N} runs; positives counted with gold labels. QSB vs LTS: ${wl("llm", "qsb", "lts_bert", "ppc_true")}, ${wl("llm", "qsb", "lts_bert", "kinds_coverage")}, ${wl("llm", "qsb", "lts_bert", "proxy_f1")}; vs AnchorAL (query start): ${wl("llm", "qsb", "anchoral_lr_query", "ppc_true")}, ${wl("llm", "qsb", "anchoral_lr_query", "kinds_coverage")}, ${wl("llm", "qsb", "anchoral_lr_query", "proxy_f1")} (positives, kinds, F1).`,
  { x: 0.6, y: 6.15, w: 12.1, h: 0.7, fontSize: 13, color: HEX.dgrey });
s.addNotes(`Under Qwen labels QSB's true positives per call drops from ${f3(G.qsb.ppc_true)} to ${f3(Q.qsb.ppc_true)}, because Qwen's false alarms feed the bandit wrong rewards; the baselines drop too, and AnchorAL drops most.`);

// ---------------------------------------------------------------- 10 AnchorAL
s = content("Results", "vs AnchorAL: more positives and kinds; F1 ties on clean labels");
const hdr10 = head(["QSB (LR) vs", "Labels", "Positives / call", "Kinds", "Gold F1", "QSB above on all 3"]);
const rowsA = [];
[["anchoral_lr_query", "AnchorAL, query start (fair)"], ["anchoral_lr_oracle", "AnchorAL, oracle start (5 free positives)"]].forEach(([b, name]) => {
  [["gold", "gold"], ["llm", "Qwen"]].forEach(([cond, lab]) => {
    const cells = M3.map(k => {
      const r = sign(cond, "qsb", b, k);
      const good = r.w > r.l && r.p < 0.05, bad = r.l > r.w && r.p < 0.05;
      return { text: `${r.w}–${r.l}  (${r.mean >= 0 ? "+" : ""}${(k === "ppc_true" ? r.mean : r.mean).toFixed(3)})`, options: { fill: { color: good ? "FBE7C6" : bad ? "F6DCD6" : HEX.white } } };
    });
    rowsA.push([{ text: name }, { text: lab }, ...cells, { text: `${D[cond].above_anchor_all3["qsb|" + b]} of 18` }]);
  });
});
s.addTable([hdr10, ...rowsA], { ...tbl, x: 0.6, y: 1.5, w: 12.1, colW: [3.3, 0.9, 2.1, 2.1, 2.1, 1.6], fontSize: 13, rowH: 0.55 });
txt(s, "Cells: paired wins–losses over 90 runs (mean difference). Shaded: significant at p < 0.05, amber = QSB better, red = AnchorAL better.", { x: 0.6, y: 4.4, w: 12.1, h: 0.5, fontSize: 12, color: HEX.dgrey });
card(s, 0.6, 5.0, 12.1, 1.45);
txt(s, [
  { text: "Same LR proxy and labels for both. ", options: { bold: true } },
  { text: `AnchorAL picks the most uncertain rows near labelled anchors, which is good for F1 but not for finding positives. With clean labels and 5 positives handed to it, it edges QSB on F1 (${f3(sign("gold", "qsb", "anchoral_lr_oracle", "proxy_f1").mean)}). With Qwen labels it degrades sharply (true positives per call ${f3(G.anchoral_lr_query.ppc_true)} → ${f3(Q.anchoral_lr_query.ppc_true)}): uncertainty sampling likely keeps buying the borderline rows the LLM gets wrong.`, options: {} },
], { x: 0.85, y: 5.15, w: 11.6, h: 1.2, fontSize: 14 });
s.addNotes("AnchorAL's paper uses BERT-base; anchoring is model-agnostic, so we used the benchmark's LR proxy to compare samplers rather than classifiers. Its CPU runs take about 3 minutes for all 18 settings of one seed. The explanation of its drop under Qwen labels is a hypothesis; we did not test it directly.");

// ---------------------------------------------------------------- 10b QSB-Anchor
{
  const ch = D.anchor_choice.chosen_params;
  s = content("Results", "QSB-Anchor: a small F1 gain on clean labels, a loss on noisy ones");
  const hdrQA = head(["QSB-Anchor vs plain QSB", "Positives / call", "Kinds", "Gold F1", "Above both papers on all 3"]);
  const rowsQA = [["gold", "Gold labels"], ["llm", "Qwen labels"]].map(([cond, lab]) => {
    const cells = M3.map(k => {
      const r = sign(cond, "qsb_anchor", "qsb", k);
      const good = r.w > r.l && r.p < 0.05, bad = r.l > r.w && r.p < 0.05;
      return { text: `${r.w}–${r.l}  (${r.mean >= 0 ? "+" : ""}${r.mean.toFixed(3)}, ${pfmt(r.p)})`, options: { fill: { color: good ? "FBE7C6" : bad ? "F6DCD6" : HEX.white } } };
    });
    return [{ text: lab }, ...cells, { text: `${D[cond].wins.qsb_anchor.all3} of 18 (QSB: ${D[cond].wins.qsb.all3})` }];
  });
  s.addTable([hdrQA, ...rowsQA], { ...tbl, x: 0.6, y: 1.5, w: 12.1, colW: [2.6, 2.6, 2.3, 2.6, 2.0], fontSize: 13, rowH: 0.55 });
  txt(s, "Paired wins–losses over 90 runs (mean difference, sign-test p). Red = QSB-Anchor significantly worse.", { x: 0.6, y: 3.25, w: 12.1, h: 0.4, fontSize: 12, color: HEX.dgrey });
  const bc = D.gold.by_common, sa = sign("gold", "qsb_anchor", "anchoral_lr_oracle", "proxy_f1");
  card(s, 0.6, 3.8, 5.9, 2.9);
  txt(s, "How it works", { x: 0.85, y: 4.0, w: 5.4, h: 0.4, fontSize: 16, bold: true, color: HEX.teal });
  txt(s, `QSB fills ${Math.round((1 - ch.anc_frac) * 100)}% of each batch; ${Math.round(ch.anc_frac * 100)}% goes to the most uncertain rows near k-means++ anchors among the ${ch.anc_classes === "pos" ? "positives found so far" : "labelled rows"}. Share and anchor classes were picked on 20 Newsgroups only, by a rule fixed in advance (best F1 keeping ≥90% of QSB's positives per call and its kinds).`,
    { x: 0.85, y: 4.45, w: 5.4, h: 2.1, fontSize: 14 });
  card(s, 6.8, 3.8, 5.9, 2.9);
  txt(s, "What it shows", { x: 7.05, y: 4.0, w: 5.4, h: 0.4, fontSize: 16, bold: true, color: HEX.teal });
  txt(s, [
    { text: `Clean labels, common positives: F1 ${f2(bc["1|qsb"].proxy_f1)} → ${f2(bc["1|qsb_anchor"].proxy_f1)}; the gap to AnchorAL's oracle start is no longer significant (${sa.w}–${sa.l})`, options: { bullet: true, breakLine: true } },
    { text: "Qwen labels: likely because uncertain rows are where the LLM errs most, so the extra picks feed the bandit wrong rewards", options: { bullet: true, breakLine: true } },
    { text: "Not a better default: plain QSB stays the recommendation; QSB-Auto hybrid remains the stronger fix for common positives", options: { bullet: true } },
  ], { x: 7.05, y: 4.45, w: 5.45, h: 2.2, fontSize: 13, paraSpaceAfter: 4 });
  s.addNotes("QSB-Anchor ran on CPU nodes, while QSB's loop ran on the A100 nodes' CPUs, so their loop times are not comparable; QSB-Anchor does slightly more work than QSB (the anchor search adds about 0.2 s per run in a local test).");
}

// ---------------------------------------------------------------- 10c Direction B baselines
{
  s = content("Results", "SEALS finds more positives; QSB keeps the higher gold F1");
  const hdrB = head(["QSB (LR) vs", "Labels", "Positives / call", "Kinds", "Gold F1", "Above both papers on all 3"]);
  const rowsB = [];
  [["seals", "SEALS (kNN pool, query seeds)"], ["keyword_llm", "Keyword rules written by Qwen"], ["qsb_synth", "QSB seeded by Qwen's synthetic positives"]].forEach(([b, name]) => {
    [["gold", "gold"], ["llm", "Qwen"]].forEach(([cond, lab]) => {
      const cells = M3.map(k => {
        const r = sign(cond, b === "qsb_synth" ? "qsb_synth" : "qsb", b === "qsb_synth" ? "qsb" : b, k);
        // always shown from QSB's side: positive = plain QSB better
        const w = b === "qsb_synth" ? r.l : r.w, l = b === "qsb_synth" ? r.w : r.l, mean = b === "qsb_synth" ? -r.mean : r.mean;
        const good = w > l && r.p < 0.05, bad = l > w && r.p < 0.05;
        return { text: `${w}–${l}  (${mean >= 0 ? "+" : ""}${mean.toFixed(3)})`, options: { fill: { color: good ? "FBE7C6" : bad ? "F6DCD6" : HEX.white } } };
      });
      rowsB.push([{ text: name }, { text: lab }, ...cells, { text: `${D[cond].wins[b].all3} of 18 (QSB ${D[cond].wins.qsb.all3})` }]);
    });
  });
  s.addTable([hdrB, ...rowsB], { ...tbl, x: 0.6, y: 1.45, w: 12.1, colW: [3.3, 0.8, 2.05, 1.85, 1.85, 2.25], fontSize: 12, rowH: 0.42 });
  txt(s, "Cells: plain QSB's paired wins–losses over 90 runs (mean difference). Amber = QSB significantly better, red = the other method significantly better (p < 0.05).", { x: 0.6, y: 4.45, w: 12.1, h: 0.4, fontSize: 11, color: HEX.dgrey });
  const PT = D.gold.per_task;
  card(s, 0.6, 4.95, 5.9, 2.0);
  txt(s, "Why SEALS is ahead on positives", { x: 0.85, y: 5.1, w: 5.4, h: 0.35, fontSize: 15, bold: true, color: HEX.teal });
  txt(s, `It labels the likeliest positives among the 100 nearest neighbours of every labelled row, with no random or exploration slots. That buys more positives (Jigsaw threat ${f3(PT["jigsaw_threat|seals"].ppc_true)} vs ${f3(PT["jigsaw_threat|qsb"].ppc_true)}) but a less calibrated proxy: QSB's F1 is higher on Shark (${f2(PT["lts_shark|qsb"].proxy_f1)} vs ${f2(PT["lts_shark|seals"].proxy_f1)}) and Toxic. With Qwen labels F1 ties.`,
    { x: 0.85, y: 5.5, w: 5.4, h: 1.4, fontSize: 13 });
  const AS = D.assets, cens = Object.values(AS.tasks).reduce((a, t) => a + t.censored_keywords, 0), nkw = Object.values(AS.tasks).reduce((a, t) => a + t.n_keywords, 0);
  card(s, 6.8, 4.95, 5.9, 2.0);
  txt(s, "What Qwen's own assets show", { x: 7.05, y: 5.1, w: 5.4, h: 0.35, fontSize: 15, bold: true, color: HEX.teal });
  txt(s, [
    { text: `Keyword rules: ${f3(G.keyword_llm.ppc_true)} positives per call, F1 ${f2(G.keyword_llm.proxy_f1)}; ${cens} of ${nkw} keywords came back censored with asterisks, so they never match real text`, options: { bullet: true, breakLine: true } },
    { text: `Synthetic seeds help QSB (+${f3(sign("gold", "qsb_synth", "qsb", "ppc_true").mean)} per call) even though ${AS.shark_synth_violations.clear} of 20 Shark examples break the task's own exclusions (fossils, single teeth, a sculpture)`, options: { bullet: true } },
  ], { x: 7.05, y: 5.5, w: 5.45, h: 1.4, fontSize: 12, paraSpaceAfter: 3 });
  s.addNotes("SEALS (Coleman et al., AAAI 2022) is the handout's Direction B baseline: QSB's first 10% of labels come from the query's nearest rows, then each batch of 25 takes the rows with the highest LR probability from the 100-nearest-neighbour pool of all labelled rows. Same LR proxy as QSB. QSB seeded by Qwen's synthetic positives beats both papers on all three values in 15 of 18 settings with gold labels (plain QSB 14). The explanation of its edge (no exploration slots) is consistent with QSB spending 15% of the budget on random rows, but we did not ablate it. Qwen wrote the keywords and 20 synthetic positives per task from the same task definition used for labelling, in one A100 run of about 8 minutes.");
}

// ---------------------------------------------------------------- 10d budget curve
{
  s = content("Results", "More labels narrow the gap, but QSB stays ahead of both papers");
  const BUD = D.budgets, BC = D.gold.budget_curve;
  const LM = ["chung", "lts_bert", "seals", "qsb", "qsb_bert"];
  const bm = [["ppc_true", "True positives per LLM call"], ["kinds_coverage", "Kinds covered (share of 20)"], ["proxy_f1", "Gold F1 of the proxy"]];
  bm.forEach(([k, t], i) => {
    const LMk = k === "proxy_f1" ? LM : LM.filter(m => m !== "qsb_bert"); // QSB+BERT buys the same rows as QSB
    s.addChart(pres.charts.LINE, LMk.map(m => ({ name: SHORT[m], labels: BUD.map(b => b.toLocaleString("en-US")), values: BUD.map(b => +BC[`${b}|${m}`][k].toFixed(3)) })), {
      ...chartBase(), x: 0.5 + i * 4.15, y: 1.4, w: 4.0, h: 3.9, title: t, showValue: false, chartColors: LMk.map(m => MCOL[m]),
      lineSize: 2, lineDataSymbol: "circle", lineDataSymbolSize: 6, valAxisMinVal: 0, valAxisLabelFormatCode: k === "ppc_true" ? "0.00" : "0.0",
      catAxisTitle: "LLM labels", showCatAxisTitle: true, catAxisTitleFontSize: 10, catAxisTitleColor: HEX.dgrey, catAxisTitleFontFace: "+mn-lt",
    });
  });
  txt(s, LM.map((m, i) => ({ text: `■ ${SHORT[m]}${m === "qsb_bert" ? " (F1 only: same rows as QSB)" : ""}   `, options: { color: MCOL[m], bold: true } })), { x: 0.6, y: 5.3, w: 12.1, h: 0.35, fontSize: 12, align: "center" });
  const bw = (c, b) => D[c].budget_wins[`${b}|qsb`].all3;
  const g5 = b => BC[`${b}|qsb`];
  card(s, 0.6, 5.75, 12.1, 1.2);
  txt(s, [
    { text: `QSB above both papers on all three values: gold ${BUD.map(b => bw("gold", b)).join(" / ")} of 9 settings, Qwen ${BUD.map(b => bw("llm", b)).join(" / ")} (500 / 1,000 / 2,000 / 5,000 labels). `, options: { bold: true } },
    { text: `At 5,000 labels QSB still finds ${(g5(5000).ppc_true / BC["5000|chung"].ppc_true).toFixed(1)}× Chung's positives per call (${(g5(500).ppc_true / BC["500|chung"].ppc_true).toFixed(0)}× at 500), but LTS's F1 (${f2(BC["5000|lts_bert"].proxy_f1)}) nears QSB's (${f2(g5(5000).proxy_f1)}) and kinds converge; QSB+BERT gives the best F1 there (${f2(BC["5000|qsb_bert"].proxy_f1)}).`, options: {} },
  ], { x: 0.85, y: 5.85, w: 11.6, h: 1.05, fontSize: 13 });
  s.addNotes("Gold labels, mean of 45 runs per point (9 settings × 5 seeds). The budget curve answers why the headline uses 500 and 2,000: they are the papers' own operating points; past 2,000 labels the needle problem gets easier for every method, and a BERT proxy becomes worth its cost.");
}

// ---------------------------------------------------------------- 10e QSB-Switch
{
  const SW = D.switch, BC = D.gold.budget_curve, BUD = D.budgets;
  s = content("Results", "QSB-Switch: best gold F1 at every budget, by switching");
  const modes = [
    ["F1 mode (default)", "QSB seeded by LLM-written examples; BERT proxy when the labeler passes an audit and positives are common or the budget is ≥ 2,000; LR otherwise"],
    ["Positives mode", "Greedy exploitation of the neighbours of known positives (SEALS-style), for review queues where matches matter most"],
    ["Kinds mode", "QSB with synthetic seeds, LR and 5% random rows (from the design-value sweep), for exploring a new predicate"],
  ];
  modes.forEach(([h, d], i) => {
    const x = 0.6 + i * 4.1;
    card(s, x, 1.45, 3.9, 1.75, i === 0 ? "FBE7C6" : HEX.mist);
    txt(s, h, { x: x + 0.2, y: 1.55, w: 3.5, h: 0.4, fontSize: 15, bold: true, color: HEX.teal });
    txt(s, d, { x: x + 0.2, y: 1.95, w: 3.55, h: 1.2, fontSize: 12 });
  });
  const others = ["chung", "lts_bert", "seals", "anchoral_lr_oracle", "anchoral_lr_query", "qsb", "qsb_bert", "qsb_auto_hy", "qsb_anchor", "qsb_synth", "keyword_llm"];
  const bestOther = (b, k) => others.reduce((a, m) => (BC[`${b}|${m}`] && BC[`${b}|${m}`][k] > a[1] ? [m, BC[`${b}|${m}`][k]] : a), ["", -1]);
  const hdr = head(["Gold labels, mean of 45 runs", ...BUD.map(b => b.toLocaleString("en-US") + (b === 1000 || b === 5000 ? " (fresh)" : ""))]);
  const rowsS = [
    [{ text: "QSB-Switch F1", options: { bold: true } }, ...BUD.map(b => ({ text: f3(BC[`${b}|qsb_switch`].proxy_f1), options: { bold: true, fill: { color: BC[`${b}|qsb_switch`].proxy_f1 >= bestOther(b, "proxy_f1")[1] - 1e-9 ? "FBE7C6" : HEX.white } } }))],
    [{ text: "Best other method's F1" }, ...BUD.map(b => { const [m, v] = bestOther(b, "proxy_f1"); return { text: `${f3(v)} (${SHORT[m]})` }; })],
    [{ text: "QSB-Switch kinds / best other" }, ...BUD.map(b => ({ text: `${f2(BC[`${b}|qsb_switch`].kinds_coverage)} / ${f2(bestOther(b, "kinds_coverage")[1])}` }))],
    [{ text: "QSB-Switch positives per call / SEALS" }, ...BUD.map(b => ({ text: `${f3(BC[`${b}|qsb_switch`].ppc_true)} / ${f3(BC[`${b}|seals`].ppc_true)}` }))],
  ];
  s.addTable([hdr, ...rowsS], { ...tbl, x: 0.6, y: 3.4, w: 12.1, colW: [3.7, 2.1, 2.1, 2.1, 2.1], fontSize: 12, rowH: 0.4 });
  const ho = SW.heldout, fa = SW.fixed_audit_head;
  txt(s, [
    { text: "How it was chosen: ", options: { bold: true } },
    { text: `the rule was picked on seed 0 only; on held-out seeds 1–4 its gold F1 is ${f3(ho["gold|qsb_switch"].proxy_f1)} (QSB-Auto hybrid ${f3(ho["gold|qsb_auto_hy"].proxy_f1)}, AnchorAL oracle ${f3(ho["gold|anchoral_lr_oracle"].proxy_f1)}); 1,000 and 5,000 labels were never used to choose. `, options: {} },
    { text: "With Qwen labels the audit failed: ", options: { bold: true, color: HEX.rust } },
    { text: `on the expert set (~20% positives) Qwen looks precise, so BERT learned its false alarms (F1 ${f3(Q.qsb_switch.proxy_f1)}). Auditing recall and false-alarm rate and rescaling to the table's prevalence fixes it (${f3(fa.llm.proxy_f1)}, best of all; computed offline, after the fact).`, options: {} },
  ], { x: 0.6, y: 5.5, w: 12.1, h: 1.45, fontSize: 12 });
  s.addNotes("The modes are chosen by the user's requirement; inside the F1 mode the data decide: QSB's random rows estimate prevalence (switch), the audit judges the labeler, and the budget decides whether BERT is worth training. The positives and kinds modes reuse the best existing samplers, so their numbers are those of SEALS and QSB-Synth.");
}

// ---------------------------------------------------------------- 10f trade-off
{
  const T = D.tradeoff, TM = T.methods, F = T.fit;
  s = content("Results", "Why no single method tops all three values");
  card(s, 0.6, 1.45, 6.2, 5.5);
  txt(s, "Two results and one fit", { x: 0.85, y: 1.6, w: 5.8, h: 0.4, fontSize: 16, bold: true, color: HEX.teal });
  txt(s, [
    { text: "Positives vs kinds. ", options: { bold: true } },
    { text: "Finding a kind whose rows are positive with probability q_j, while the easiest kind gives q₁, costs ≈ ln(1/δ)/q_j labels, so", options: { breakLine: true } },
    { text: "ppc ≤ q₁ − (ln(1/δ)/B) · Σ_covered (q₁/q_j − 1)", options: { italic: true, color: HEX.teal, breakLine: true } },
    { text: "Rare kinds are expensive; the cost shrinks as the budget B grows.", options: { breakLine: true } },
    { text: " ", options: { breakLine: true } },
    { text: "Positives vs F1. ", options: { bold: true } },
    { text: "Putting a share a of labels where positives are dense skews the sample; the proxy's shift bound grows with", options: { breakLine: true } },
    { text: "d₂ ≥ (1 − ρ)² / (1 − a),   error ∝ √(d₂ / B)", options: { italic: true, color: HEX.teal, breakLine: true } },
    { text: "At ppc = 1 the proxy sees one class: F1 = 2π/(1+π) ≈ 0.01 at 0.5%.", options: { breakLine: true } },
    { text: " ", options: { breakLine: true } },
    { text: "Fitted on 885 gold runs, within each setting: ", options: { bold: true } },
    { text: `F1 ≈ ${f3(F.b_lnpos)}·ln(positives found) + ${f3(F.b_neff)}·spread (R² ${f2(F.r2)}); spread falls ${f2(-T.neff_vs_ppc.slope)} per unit of positives per call.`, options: {} },
  ], { x: 0.85, y: 2.05, w: 5.75, h: 4.8, fontSize: 12.5 });
  const TL = ["seals", "qsb_pool", "qsb_switch", "qsb", "anchoral_lr_oracle", "chung"];
  const NM = { ...SHORT, qsb_pool: "QSB-Pool", qsb_switch: "QSB-Switch", anchoral_lr_oracle: "AnchorAL-O" };
  const hdrT = head(["Gold, 500+2,000", "Positives / call", "Spread (n_eff / B)", "Test share never sampled", "F1"]);
  const rowsT = TL.map(m => [{ text: NM[m] }, { text: f3(TM[m].ppc_true) }, { text: f2(TM[m].n_eff_frac) }, { text: `${Math.round(TM[m].uncovered_test_mass * 100)}%` }, { text: f3(TM[m].proxy_f1) }]);
  s.addTable([hdrT, ...rowsT], { ...tbl, x: 7.05, y: 1.45, w: 5.65, colW: [1.35, 1.05, 1.1, 1.25, 0.9], fontSize: 11.5, rowH: 0.45 });
  card(s, 7.05, 4.85, 5.65, 2.1, "FBE7C6");
  txt(s, [
    { text: "What it means: ", options: { bold: true } },
    { text: `the top positives-per-call method (SEALS) and the top F1 method (QSB-Switch) differ at every budget. SEALS narrows its sample (spread ${f2(TM.seals.n_eff_frac)}, ${Math.round(TM.seals.uncovered_test_mass * 100)}% of the test distribution never seen); random sampling keeps spread but finds few positives. F1 peaks in between, so the default mode optimises F1 and the other two values are separate modes.`, options: {} },
  ], { x: 7.3, y: 4.98, w: 5.2, h: 1.9, fontSize: 12 });
  s.addNotes("The bounds are upper bounds: they show the guarantee weakens, not that F1 must fall; the fit and the per-budget winners are the evidence that the maxima do not coincide in our data. Spread = Kish effective sample size of the labelled rows, importance-weighted to the test distribution over 50 k-means clusters, divided by the budget. Kinds and F1 mostly move together.");
}

// ---------------------------------------------------------------- 10g design-value sweep
{
  const SWP = JSON.parse(fs.readFileSync(path.join(__dirname, "..", "hpc_results", "unz_sweep", "results", "sweep_summary", "sweep_summary.json"), "utf8"));
  const P = SWP.points, CK = SWP.checks;
  s = content("Results", "QSB's design values: the defaults hold; random share trades");
  const pr = c => P[`random|${c}`].slice().sort((a, b) => a.value - b.value);
  const xl = pr("gold").map(p => `${Math.round(p.value * 100)}%`);
  const cm = [["ppc_true", "True positives per call"], ["kinds_coverage", "Kinds covered"], ["proxy_f1", "Gold F1 of the proxy"]];
  cm.forEach(([k, t], i) => {
    s.addChart(pres.charts.LINE, [["gold", "Gold labels"], ["llm", "Qwen labels"]].map(([c, n]) => ({ name: n, labels: xl, values: pr(c).map(p => +p[k].toFixed(3)) })), {
      ...chartBase(), x: 0.5 + i * 4.15, y: 1.4, w: 4.0, h: 3.35, title: t, showValue: false, chartColors: [HEX.teal, HEX.rust],
      lineSize: 2, lineDataSymbol: "circle", lineDataSymbolSize: 6, valAxisLabelFormatCode: "0.00", valAxisMinVal: { ppc_true: 0, kinds_coverage: 0.4, proxy_f1: 0.25 }[k],
      catAxisTitle: "random rows per batch (default 15%)", showCatAxisTitle: true, catAxisTitleFontSize: 10, catAxisTitleColor: HEX.dgrey, catAxisTitleFontFace: "+mn-lt",
    });
  });
  txt(s, [{ text: "■ Gold labels   ", options: { color: HEX.teal, bold: true } }, { text: "■ Qwen labels", options: { color: HEX.rust, bold: true } }], { x: 0.6, y: 4.75, w: 12.1, h: 0.3, fontSize: 12, align: "center" });
  const at = (c, cond, v) => P[`${c}|${cond}`].find(p => Math.abs(p.value - v) < 1e-9);
  card(s, 0.6, 5.15, 6.0, 1.8);
  txt(s, [
    { text: "47 values, 8,460 runs (4.6 CPU-hours). ", options: { bold: true } },
    { text: `Fewer random rows: more positives and kinds, same F1. More: up to 30% helps gold F1 (${f3(at("random", "gold", 0.3).proxy_f1)} vs ${f3(at("random", "gold", 0.15).proxy_f1)}), then everything falls. 5 clusters lose kinds (${f2(at("clusters", "gold", 5).kinds_coverage)} vs ${f2(at("clusters", "gold", 50).kinds_coverage)}); 300 lose positives (${f3(at("clusters", "gold", 300).ppc_true)} vs ${f3(at("clusters", "gold", 50).ppc_true)}). Seeding 2.5–20% of the budget performs alike.`, options: {} },
  ], { x: 0.8, y: 5.25, w: 5.65, h: 1.65, fontSize: 12 });
  card(s, 6.8, 5.15, 5.9, 1.8, "FBE7C6");
  const cl = CK.clusters;
  txt(s, [
    { text: "Held-out check (pick on seed 0, test seeds 1–4): ", options: { bold: true } },
    { text: `no value beats the defaults on F1 (closest: ${cl.best_on_seed0} clusters, ${cl.heldout_wins}–${cl.heldout_losses} runs), so the F1 mode keeps them. Picked for kinds, 5% random adds 0.034 kinds (57–22, p = 1e-4): the kinds mode now uses it. With 0% random QSB gets within 0.002 of SEALS's positives per call, but SEALS still wins 58–30.`, options: {} },
  ], { x: 7.0, y: 5.25, w: 5.55, h: 1.65, fontSize: 12 });
  s.addNotes("QSB-Synth (the F1 mode's sampler) with an LR proxy, one design value changed at a time: clusters 5-300, seed share 0-50% with and without the cap of 3 seed rows per cluster, random share 0-100%, seed cap 1-none; all 9 settings, budgets 500 and 2,000, 5 seeds, both label sources. Every default point reproduced the earlier QSB-Synth runs exactly. The cap of 3 seeds per cluster means the default '10%' is really 7.5% at 2,000 labels; removing it changes nothing measurable. The values were set in the design before any experiment and never tuned.");
}

// ---------------------------------------------------------------- 11 speed
pres.addSection({ title: "Cost" });
s = content("Cost", `Seconds, not minutes: QSB runs ${spdE2E.toFixed(1)}× faster than LTS end to end`);
const SM = ["chung", "anchoral_lr_query", "qsb", "qsb_auto_hy", "qsb_bert", "lts_bert"];
s.addChart(pres.charts.BAR, [
  { name: "End to end (incl. embedding the table)", labels: SM.map(m => SHORT[m]), values: SM.map(m => +G[m].t_total_s.toFixed(1)) },
  { name: "Per new query, embeddings reused", labels: SM.map(m => SHORT[m]), values: SM.map(m => +G[m].t_per_query_reused_emb_s.toFixed(1)) },
], {
  ...chartBase(), x: 0.5, y: 1.45, w: 7.5, h: 5.2, barDir: "bar", barGrouping: "clustered", title: "Compute per query, seconds (A100, mean of 90 runs)",
  chartColors: [HEX.teal, HEX.amber], dataLabelPosition: "outEnd", valAxisHidden: true, valGridLine: { style: "none" }, dataLabelFormatCode: "0.0",
  showLegend: true, legendPos: "b", legendFontSize: 12, legendColor: HEX.dgrey, valAxisMaxVal: Math.ceil(G.lts_bert.t_total_s * 1.2), catAxisOrientation: "maxMin",
});
txt(s, "AnchorAL ran on CPU nodes whose cores were ~3× faster for this work than the A100 nodes' cores that ran QSB's loop, so its bars are not directly comparable.", { x: 0.6, y: 6.7, w: 7.4, h: 0.45, fontSize: 11, color: HEX.dgrey });
const LS = D.gold.lts_stages;
card(s, 8.3, 1.45, 4.4, 5.2);
txt(s, "Where LTS's time goes", { x: 8.55, y: 1.65, w: 3.9, h: 0.4, fontSize: 17, bold: true, color: HEX.teal });
txt(s, [
  { text: `BERT inference over the drawn cluster, every round: ${LS.lts_loop_infer_s.toFixed(0)} s`, options: { bullet: true, breakLine: true } },
  { text: `BERT fine-tuning, every round: ${LS.lts_loop_train_s.toFixed(0)} s`, options: { bullet: true, breakLine: true } },
  { text: `LDA topics: ${LS.t_prep_s.toFixed(0)} s`, options: { bullet: true, breakLine: true } },
  { text: `Final BERT pass over the table: ${LS.t_infer_table_s.toFixed(0)} s`, options: { bullet: true, breakLine: true } },
  { text: `QSB: MiniLM embedding of the table (${G.qsb.t_embed_s.toFixed(0)} s, once per table) + k-means + LR in milliseconds`, options: { bullet: true } },
], { x: 8.55, y: 2.15, w: 3.95, h: 4.3, fontSize: 14, paraSpaceAfter: 8 });
s.addNotes("LLM time is the same for every method because every method buys the same number of labels: about 16 s per run batched on one A100 for Qwen2.5-14B. The A100 narrows the gap we saw on the laptop GPU (8x end to end) because it speeds BERT up far more than the LR methods.");

// ---------------------------------------------------------------- 12 tokens
s = content("Cost", "Same token bill per label, far more positives per token");
const TM = ["chung", "lts_bert", "anchoral_lr_query", "seals", "qsb"];
s.addChart(pres.charts.BAR, [
  { name: "Gold labels", labels: TM.map(m => SHORT[m]), values: TM.map(m => Math.round(G[m].tok_per_true_pos)) },
  { name: "Qwen labels", labels: TM.map(m => SHORT[m]), values: TM.map(m => Math.round(Q[m].tok_per_true_pos)) },
], {
  ...chartBase(), x: 0.5, y: 1.45, w: 7.5, h: 5.2, barDir: "bar", barGrouping: "clustered", title: "LLM tokens per true positive found (all runs pooled)",
  chartColors: [HEX.teal, HEX.amber], dataLabelPosition: "outEnd", valAxisHidden: true, valGridLine: { style: "none" }, dataLabelFormatCode: "#,##0",
  showLegend: true, legendPos: "b", legendFontSize: 12, legendColor: HEX.dgrey, valAxisMaxVal: Math.ceil(G.chung.tok_per_true_pos * 1.2), catAxisOrientation: "maxMin",
});
card(s, 8.3, 1.45, 4.4, 5.2);
txt(s, "Exact Qwen token counts", { x: 8.55, y: 1.65, w: 3.9, h: 0.4, fontSize: 17, bold: true, color: HEX.teal });
txt(s, [
  { text: `~${Math.round(G.qsb.tok_per_call)} tokens per call (prompt + 1–2 answer tokens), within 9% across methods`, options: { bullet: true, breakLine: true } },
  { text: `Per run: ~${Math.round(G.qsb.tok_500 / 1000)}k tokens at 500 labels, ~${Math.round(G.qsb.tok_2000 / 1000)}k at 2,000`, options: { bullet: true, breakLine: true } },
  { text: `QSB needs ${(G.chung.tok_per_true_pos / G.qsb.tok_per_true_pos).toFixed(1)}× fewer tokens per true positive than Chung and ${(G.lts_bert.tok_per_true_pos / G.qsb.tok_per_true_pos).toFixed(1)}× fewer than LTS; SEALS needs ${Math.round((1 - G.seals.tok_per_true_pos / G.qsb.tok_per_true_pos) * 100)}% fewer than QSB`, options: { bullet: true, breakLine: true } },
  { text: "Labelling all 434k rows once cost 123M tokens and 1.3 A100-hours", options: { bullet: true } },
], { x: 8.55, y: 2.15, w: 3.95, h: 4.3, fontSize: 14, paraSpaceAfter: 8 });
s.addNotes("Pooled = total tokens divided by total true positives over all runs; a mean of per-run ratios is dominated by runs that find one or two positives. Token counts come from Qwen's tokenizer for the exact rows each method bought.");

// ---------------------------------------------------------------- 13 QSB-Auto
pres.addSection({ title: "Fix" });
s = content("Fix", "Common positives: QSB-Auto switches mode and recovers the F1");
const common = [["toxic_conv|natural", "Toxic 7.9%"], ["lts_shark|natural", "Shark 5.5%"], ["jigsaw_severe|natural", "Jigsaw severe 1.9%"]];
const am = ["chung", "lts_bert", "anchoral_lr_query", "qsb", "qsb_auto_hy"];
const h13 = head(["Setting", "Labels", ...am.map(m => MNAME[m])]);
const b13 = [];
common.forEach(([k, name]) => [500, 2000].forEach(b => {
  const r = D.gold.per_setting[`${k}|${b}`];
  const best = Math.max(...am.map(m => r[m].proxy_f1));
  b13.push([{ text: name }, { text: b.toLocaleString("en-US") }, ...am.map(m => ({ text: `${f2(r[m].proxy_f1)} / ${f2(r[m].kinds_coverage)}`, options: { bold: r[m].proxy_f1 === best, fill: { color: r[m].proxy_f1 === best ? "FBE7C6" : HEX.white } } }))]);
}));
s.addTable([h13, ...b13], { ...tbl, x: 0.6, y: 1.5, w: 12.1, colW: [2.1, 0.9, 1.75, 1.75, 1.95, 1.75, 1.9], fontSize: 13, rowH: 0.52 });
const sw = D.gold.auto_switched;
const needleSw = Object.entries(sw).filter(([k]) => !/natural/.test(k) || /jigsaw_threat/.test(k)).reduce((a, [, v]) => a + v, 0);
txt(s, `Cells: gold F1 / kinds covered (gold labels, 5 seeds); best F1 per row shaded. With gold labels QSB-Auto switched on every Toxic and Shark natural run and on ${needleSw === 0 ? "no" : needleSw} needle-setting run${needleSw === 1 ? "" : "s"}, so needle queries keep plain QSB. Kinds still trail LTS on Shark at 500 labels.`, { x: 0.6, y: 5.3, w: 12.1, h: 0.8, fontSize: 13, color: HEX.dgrey });
txt(s, [
  { text: "Caveat: ", options: { bold: true, color: HEX.rust } },
  { text: "the switch trusts the labeler. Qwen says yes to 11–21% of Toxic and Jigsaw severe rows, so with Qwen labels QSB-Auto also switched on those needle settings and lost positives there (0.099 → 0.065 per call). A bound corrected for the labeler's false-positive rate would fix it; not yet tested.", options: {} },
], { x: 0.6, y: 6.1, w: 12.1, h: 0.8, fontSize: 13 });
s.addNotes("The hybrid trains BERT only when the prevalence bound says the predicate is not rare, so needle queries keep QSB's seconds-level cost. QSB-Auto was tuned on 20 Newsgroups and designed after the laptop seed-0 results; seeds 1-4 on the A100 are fresh confirmation.");

// ---------------------------------------------------------------- 14 limitations
pres.addSection({ title: "Close" });
s = content("Close", "What this does not show");
const lim = [
  ["Not the best sampler overall", "SEALS, a simpler kNN baseline, finds more positives per call and per token; QSB's edge over it is gold F1, which disappears with Qwen labels"],
  ["LLM labels", "Qwen2.5-14B, not Gemini or GPT-4: it over-calls toxicity (precision 0.16–0.25); a stronger LLM may change the gaps"],
  ["Full systems", "MiniLM instead of Gecko (Chung) or MPNet (AnchorAL); AnchorAL and SEALS run with the LR proxy, not BERT: samplers compared, not classifiers"],
  ["Larger budgets", "At 5,000 labels LTS's F1 comes close to QSB's; the advantage is biggest at the papers' small budgets"],
  ["Switching rules", "Tuned on 20NG / seed 0. The audit judged Qwen on a positive-rich set (fix offline only) and needs ~100 human-labelled rows per query, like LTS's expert set"],
  ["Shark labels", "Only Shark's 499 test ads are expert-labelled: its F1 is against people, but its positives per call and kinds use the labels shipped with LTS"],
];
lim.forEach(([h, d], i) => {
  const x = 0.6 + (i % 3) * 4.1, y = 1.55 + Math.floor(i / 3) * 2.7;
  card(s, x, y, 3.9, 2.5);
  txt(s, h, { x: x + 0.25, y: y + 0.2, w: 3.4, h: 0.5, fontSize: 17, bold: true, color: HEX.teal, fontFace: THEME.headFontFace });
  txt(s, d, { x: x + 0.25, y: y + 0.75, w: 3.4, h: 1.65, fontSize: 14 });
});
s.addNotes("The comparison is of sampling strategies under identical labels, data and proxies. It is generous to LTS (a free, positive-rich expert set, fp16 BERT) and to AnchorAL's oracle start (5 known positives). Timing: the LR-only baselines ran on CPU nodes about 3× faster than the A100 nodes' CPUs, so their loop times are not comparable with QSB's.");

// ---------------------------------------------------------------- 15 conclusion
s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Close" });
s.addText("Yes against both papers, in seconds", { placeholder: "title" });
s.addText([
  { text: `QSB beats Chung and LTS on positives per call, kinds and gold F1 in ${WG.qsb.all3} of 18 settings (gold) and ${WQ.qsb.all3} of 18 (Qwen), ${spdE2E.toFixed(1)}× faster than LTS; the lead holds at 1,000 and 5,000 labels but narrows`, options: { bullet: true, breakLine: true } },
  { text: `QSB-Switch, F1 first and switching on prevalence, labeler quality and budget, has the best gold F1 of all methods at every budget (${f3(G.qsb_switch.proxy_f1)} at 500 + 2,000)`, options: { bullet: true, breakLine: true } },
  { text: "No method tops all three values: SEALS finds the most positives by narrowing its sample, which costs F1; the bounds and the fit show why", options: { bullet: true, breakLine: true } },
  { text: "Qwen's synthetic positives are a cheap seed boost; its keyword rules are not usable", options: { bullet: true, breakLine: true } },
  { text: "Next: a prevalence-corrected labeler audit run for real, a stronger LLM labeler, new datasets", options: { bullet: true } },
], { placeholder: "body", fontSize: 16, paraSpaceAfter: 4 });
s.addNotes("Recommended pipeline: run QSB with the LR proxy by default; let QSB-Auto's prevalence bound decide when a BERT proxy is worth its minutes.");

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
