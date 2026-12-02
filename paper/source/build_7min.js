// 7-minute Project 6 talk (9 timed slides) + backup slides for Q&A. Usage: node build_7min.js <out.pptx>
// Numbers: data_hpc.json (prep_hpc.py) and the design-value sweep summary; the few values computed later
// (F1 mode with LR only, Qwen-label breakdown) are in LATE below with their source.
const pptxgen = require("pptxgenjs");
const fs = require("fs");
const path = require("path");
const { applyTheme } = require(process.env.PPTX_SKILL + "/scripts/apply_theme.js");

const D = JSON.parse(fs.readFileSync(path.join(__dirname, "data_hpc.json"), "utf8"));
const SWP = JSON.parse(fs.readFileSync(path.join(__dirname, "..", "hpc_results", "unz_sweep", "results", "sweep_summary", "sweep_summary.json"), "utf8"));
const OUT = process.argv[2] || "talk.pptx";

const THEME = {
  name: "Needle", headFontFace: "Cambria", bodyFontFace: "Calibri",
  colors: { dk1: "1B2430", lt1: "FFFFFF", dk2: "0F4C5C", lt2: "EEF3F4", accent1: "E09F3E", accent2: "0F4C5C", accent3: "9AA5AE", accent4: "5F6B76", accent5: "C8553D", accent6: "5B8E7D", hlink: "0F4C5C", folHlink: "5F6B76" },
};
const HEX = { ink: "1B2430", teal: "0F4C5C", amber: "E09F3E", grey: "9AA5AE", dgrey: "5F6B76", rust: "C8553D", mist: "EEF3F4", green: "5B8E7D", white: "FFFFFF", line: "D5DCDF", sand: "FBE7C6" };
const MCOL = { chung: HEX.grey, lts_bert: HEX.dgrey, anchoral_lr_oracle: "5C93A1", seals: HEX.rust, qsb: HEX.amber, qsb_switch: HEX.teal };
const SHORT = { chung: "Chung", lts_bert: "LTS", anchoral_lr_oracle: "AnchorAL*", seals: "SEALS", qsb: "QSB", qsb_switch: "Switch (F1 mode)" };

// Computed from results/all_hpc.csv after data_hpc.json was written (see README "F1 mode: with BERT or with LR only").
const LATE = { lr_only_f1_gold: 0.417, lr_only_f1_qwen: 0.396, lr_only_reuse_s: 13.3, bert_wl: "39–16", qwen_bert_wl: "15–38", kinds_reuse_s: 3.4 };

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Finding rare positives fast";
pres.author = "Project 6 team";
const C = pres.SchemeColor;

pres.defineSlideMaster({
  title: "TITLE_DARK", background: { color: HEX.ink },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 1.7, w: 11.7, h: 1.7, fontSize: 44, bold: true, color: C.background1, valign: "bottom", align: "left", fontFace: THEME.headFontFace }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 3.6, w: 11.7, h: 2.8, fontSize: 20, color: "CADCE0", valign: "top" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT", background: { color: HEX.white }, margin: [0.5, 0.6, 0.6, 0.6],
  objects: [{ placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.95, fontSize: 28, bold: true, color: C.text1, valign: "middle", fontFace: THEME.headFontFace }, text: "" } }],
  slideNumber: { x: 12.45, y: 7.0, w: 0.5, h: 0.3, fontSize: 10, color: HEX.dgrey },
});

const content = (sec, title) => { const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: sec }); s.addText(title, { placeholder: "title" }); return s; };
const txt = (s, t, o) => s.addText(t, { isTextBox: true, margin: 0, fontSize: 15, color: HEX.ink, valign: "top", ...o });
const card = (s, x, y, w, h, fill) => s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: fill || HEX.mist }, line: { color: fill || HEX.mist }, rectRadius: 0.08 });
const f2 = v => v.toFixed(2), f3 = v => v.toFixed(3);
const G = D.gold.overall, Q = D.llm.overall, WG = D.gold.wins, WQ = D.llm.wins;
const tbl = { border: { type: "solid", pt: 0.5, color: HEX.line }, valign: "middle", color: HEX.ink, fontFace: "Calibri" };
const hrow = cells => cells.map(t => ({ text: t, options: { bold: true, color: HEX.white, fill: { color: HEX.teal } } }));
const zebra = (rows, boldRows = []) => rows.map((r, i) => r.map(c => ({ text: c, options: { fill: { color: i % 2 ? HEX.mist : HEX.white }, bold: boldRows.includes(i) } })));
const chartBase = () => ({
  catAxisLabelColor: HEX.dgrey, valAxisLabelColor: HEX.dgrey, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", titleFontFace: "+mn-lt",
  catAxisLabelFontSize: 11, valAxisLabelFontSize: 11, dataLabelFontSize: 11, valGridLine: { style: "none" }, catGridLine: { style: "none" }, showLegend: false, showValue: true,
  dataLabelColor: HEX.ink, titleColor: HEX.ink, titleFontSize: 14, showTitle: true, valAxisHidden: true,
});
const sub = (base, s) => [{ text: base }, { text: s, options: { subscript: true } }];
const pt = (c, cond, v) => SWP.points[`${c}|${cond}`].find(p => Math.abs(p.value - v) < 1e-9);
const KM = { gold: pt("random", "gold", 0.05), llm: pt("random", "llm", 0.05) };
const ppcX = G.qsb.ppc_true / G.chung.ppc_true, ppcL = G.qsb.ppc_true / G.lts_bert.ppc_true, spd = G.lts_bert.t_total_s / G.qsb.t_total_s;

// ============================================================ 1 title (0:15)
pres.addSection({ title: "Talk" });
let s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Talk" });
s.addText("Finding rare positives fast", { placeholder: "title" });
s.addText("QSB and QSB-Switch: more needles per LLM call and a better proxy, at query-engine speed\nProject 6, Direction B · NYU Data Engineering · Fall 2026", { placeholder: "body" });
s.addNotes("[0:15] Our project is Direction B: finding rare positives cheaply. In seven minutes: the problem, our method, the results against both papers, why no method wins everything, and our final switching method.");

// ============================================================ 2 problem (0:50)
s = content("Talk", "Cheap proxies fail exactly when positives are rare");
card(s, 0.6, 1.5, 12.1, 1.05, HEX.sand);
txt(s, [{ text: "WHERE AI.IF('the ad sells a real shark product', title)", options: { fontFace: "Consolas", bold: true } }, { text: "  costs one LLM call per row. Shortcut: label a sample, train a cheap proxy, run it on the rest.", options: {} }], { x: 0.85, y: 1.68, w: 11.7, h: 0.75, fontSize: 16, valign: "middle" });
[["Chung et al., SIGMOD 2026", "Random sample → LR proxy, 100× cheaper than the LLM.", `At 0.5% positives, 500 random labels hold only 1–5 positives. Its fallback check still keeps the proxy in ${Math.round((1 - D.gold.chung_fallback_rate) * 100)}% of runs.`],
 ["LTS, SIGMOD 2025", "Cluster bandit + BERT retrained every round; finds rare positives.", `Runs for hours. Its reward (F1 gain on a validation set) rarely fires without positives: ${D.gold.lts_accepted.toFixed(1)} of 10 rounds.`]].forEach(([h, a, b], i) => {
  const x = 0.6 + i * 6.15;
  card(s, x, 2.8, 5.9, 2.75);
  txt(s, h, { x: x + 0.3, y: 2.98, w: 5.3, h: 0.45, fontSize: 19, bold: true, color: HEX.teal, fontFace: THEME.headFontFace });
  txt(s, a, { x: x + 0.3, y: 3.5, w: 5.3, h: 0.7, fontSize: 15 });
  txt(s, b, { x: x + 0.3, y: 4.25, w: 5.3, h: 1.2, fontSize: 15, color: HEX.rust });
});
txt(s, [{ text: "Our question: ", options: { bold: true, color: HEX.teal } }, { text: "with a fixed budget of LLM labels, can a sampler find more, and more varied, positives per call than both papers, train a better proxy, and still run at query speed?" }], { x: 0.6, y: 5.8, w: 12.1, h: 0.9, fontSize: 17 });
s.addNotes("[0:50] A semantic filter calls an LLM on every row, which is too expensive at scale. Chung et al. label a random sample and train a small proxy. That works when positives are common, but at half a percent, five hundred random labels hold one to five positives, and their safety check still keeps the bad proxy. LTS goes looking for rare positives, but it retrains BERT every round, runs for hours, and its reward rarely fires without positives. Our question: with a fixed label budget, can we find more and more varied positives than both papers, train a better proxy, and still be fast?");

// ============================================================ 3 setup (0:40)
s = content("Talk", "Same data, labels, budget and hardware for every method");
s.addTable([hrow(["Dataset", "Role", "Positive rates run"]), ...zebra([
  ["Toxic Conversations", "Chung's benchmark", "7.9%, 1%, 0.5%"],
  ["Jigsaw threat", "naturally rare", "0.30%"],
  ["Jigsaw severe", "naturally rare", "1.9%, 0.5%"],
  ["LTS Shark (eBay ads)", "nuanced predicate", "5.5%, 1%, 0.5%"],
])], { ...tbl, x: 0.6, y: 1.55, w: 6.6, colW: [2.5, 2.0, 2.1], fontSize: 15, rowH: 0.62 });
txt(s, [
  { text: "Baselines re-implemented: Chung, LTS, AnchorAL, SEALS, plus Qwen-written keywords and examples", options: { bullet: true, breakLine: true } },
  { text: "Budgets 500 and 2,000 labels (plus 1,000 and 5,000), 5 seeds: 90 paired runs per method", options: { bullet: true, breakLine: true } },
  { text: "Two labelers: gold labels, and Qwen2.5-14B labelling every row", options: { bullet: true, breakLine: true } },
  { text: "F1 always measured on human labels", options: { bullet: true, breakLine: true } },
  { text: "All on NYU Burst A100s: about 60 GPU-hours", options: { bullet: true } },
], { x: 7.6, y: 1.55, w: 5.1, h: 3.6, fontSize: 15, paraSpaceAfter: 8 });
card(s, 0.6, 5.0, 12.1, 1.3);
txt(s, [
  { text: "Three values, as the handout asks\n", options: { bold: true, color: HEX.teal } },
  { text: "Positives per call", options: { bold: true } }, { text: " = true positives found / LLM calls.   " },
  { text: "Kinds", options: { bold: true } }, { text: " = share of 20 clusters of the positives that the sample hits.   " },
  { text: "F1", options: { bold: true } }, { text: " = the final proxy's F1 on a held-out test set." },
], { x: 0.85, y: 5.12, w: 11.6, h: 1.1, fontSize: 16 });
s.addNotes("[0:40] We used four datasets with human labels: Toxic Conversations to reproduce Chung, two naturally rare Jigsaw labels, and LTS's shark ads, at nine positive rates. Every method gets the same budget and labels. We ran everything twice: with gold labels, and with Qwen 2.5 14B labelling every row on NYU's A100s. We measure true positives per LLM call, kinds of positives covered, and the proxy's F1 on human labels.");

// ============================================================ 4 QSB (0:55)
s = content("Talk", "QSB: an LTS-style bandit that finds needles in milliseconds");
[["Seed from the query", "The first 10% of labels (50 of 500) go to the rows most similar to the query, at most 3 per cluster."],
 ["50 k-means clusters", "Rows are grouped into 50 clusters. Clusters more similar to the query start with a higher chance of being picked."],
 ["Reward = positive", "Each positive found in a cluster raises its score, so the bandit returns to clusters that give positives. LTS rewards only an F1 gain, which rarely happens early."],
 ["LR in the loop", "After every 25 labels a logistic regression is retrained in milliseconds. In the chosen cluster it labels the rows most likely to be positive."],
 ["15% random rows", "4 of every 25 rows are picked at random from the whole table. They show the model ordinary rows and estimate how common positives are."]].forEach(([h, d], i) => {
  const x = 0.6 + i * 2.48;
  card(s, x, 1.45, 2.28, 2.8);
  s.addShape(pres.shapes.OVAL, { x: x + 0.2, y: 1.58, w: 0.45, h: 0.45, fill: { color: HEX.amber }, line: { color: HEX.amber } });
  txt(s, String(i + 1), { x: x + 0.2, y: 1.58, w: 0.45, h: 0.45, fontSize: 16, bold: true, align: "center", valign: "middle" });
  txt(s, h, { x: x + 0.2, y: 2.1, w: 1.95, h: 0.4, fontSize: 15, bold: true, color: HEX.teal });
  txt(s, d, { x: x + 0.2, y: 2.52, w: 1.95, h: 1.68, fontSize: 12.5 });
});
card(s, 0.6, 4.42, 12.1, 2.38, HEX.sand);
txt(s, "Where do the first labels go? Example: the shark task", { x: 0.85, y: 4.48, w: 11.6, h: 0.4, fontSize: 16, bold: true, color: HEX.teal });
card(s, 0.85, 4.9, 5.75, 1.25, HEX.white);
txt(s, [
  { text: "QSB: the query (the filter's condition)", options: { bold: true, breakLine: true } },
    { text: "\"The ad sells a product made from a real shark, ray or chimaera … Exclude fossils, single teeth, replicas.\"", options: { italic: true } },
], { x: 1.0, y: 4.95, w: 5.5, h: 1.15, fontSize: 14 });
card(s, 6.75, 4.9, 5.7, 1.25, HEX.white);
txt(s, [
  { text: "QSB-Synth: 20 examples written by the LLM", options: { bold: true, breakLine: true } },
  { text: "\"Ray Skin Wallets - Durable and Stylish\"", options: { italic: true, breakLine: true } },
  { text: "\"Shark Jaw Decor for Your Living Room\"", options: { italic: true, breakLine: true } },
  { text: "\"Genuine Shark Teeth Set, Perfect for Collectors\" …", options: { italic: true } },
], { x: 6.9, y: 4.95, w: 5.45, h: 1.15, fontSize: 14 });
txt(s, "The first labels go to the rows closest to the query (QSB) or to the examples (QSB-Synth, used by our final method). The examples look like real ads, so they find positives sooner.", { x: 0.85, y: 6.2, w: 11.6, h: 0.55, fontSize: 13 });
s.addNotes("[0:55] Our method, QSB, keeps LTS's cluster bandit and fixes what breaks on needles. One: the first ten percent of labels go to rows closest to the query, the filter's condition. Two: fifty clusters, ranked by similarity to the query. Three: the reward is simply a positive. Four: a logistic regression in the loop, retrained in milliseconds. Five: fifteen percent random rows. For the shark task, the query is one sentence. QSB-Synth instead asks the LLM to write twenty example ads, like ray skin wallets, and starts from rows closest to those. They look like real ads, so it finds positives sooner; our final method uses it.");

// ============================================================ 5 results (1:00)
s = content("Talk", "QSB-Switch tops each value with the mode built for it");
{
  // Each chart: the baselines, QSB, and the one QSB-Switch mode chosen for that value
  // (positives mode = SEALS unchanged; kinds mode = QSB-Synth with 5% random rows, from the sweep; F1 mode = default).
  const BASE = ["chung", "lts_bert", "anchoral_lr_oracle", "qsb"];
  const LB = { chung: "Chung", lts_bert: "LTS", anchoral_lr_oracle: "AnchorAL*", qsb: "QSB" };
  const CB = { chung: HEX.grey, lts_bert: HEX.dgrey, anchoral_lr_oracle: "5C93A1", qsb: HEX.amber };
  [["ppc_true", "True positives per LLM call", "0.000", "QSB-Switch \npositives mode", G.seals],
   ["kinds_coverage", "Kinds covered", "0.00", "QSB-Switch \nkinds mode", KM.gold],
   ["proxy_f1", "Gold F1 of the proxy", "0.000", "QSB-Switch \nF1 mode", G.qsb_switch]].forEach(([k, t, fmt, ml, mv], i) => {
    const vals = [...BASE.map(m => G[m][k]), mv[k]];
    s.addChart(pres.charts.BAR, [{ name: t, labels: [...BASE.map(m => LB[m]), ml], values: vals.map(v => +v.toFixed(3)) }], {
      ...chartBase(), x: 0.5 + i * 4.15, y: 1.4, w: 4.0, h: 4.1, barDir: "col", title: t, chartColors: [...BASE.map(m => CB[m]), HEX.teal], barGapWidthPct: 55,
      dataLabelPosition: "outEnd", dataLabelFormatCode: fmt, dataLabelFontSize: 11, catAxisLabelFontSize: 10,
      valAxisMaxVal: Math.max(...vals) * 1.18, valAxisMinVal: 0,
    });
  });
}
txt(s, [
  { text: `Each mode is best on its own value: positives mode ${f3(G.seals.ppc_true)} positives per call, kinds mode ${f2(KM.gold.kinds_coverage)} kinds, F1 mode ${f3(G.qsb_switch.proxy_f1)} F1. `, options: { bold: true } },
  { text: `QSB alone: ${ppcX.toFixed(1)}× more true positives per call than Chung and ${ppcL.toFixed(1)}× more than LTS, ${spd.toFixed(1)}× faster than LTS, above both papers on all three values whenever positives are rare (1.9% or less); it loses only where positives are common (Shark 5.5%, Toxic 7.9%). Gold labels, 90 runs each. The positives mode runs SEALS unchanged. *AnchorAL is handed 5 known positives.` },
], { x: 0.6, y: 5.65, w: 12.1, h: 1.1, fontSize: 13 });
s.addNotes(`[1:00] Here are the three values with gold labels, ninety paired runs each. Our base sampler QSB, in amber, finds about nine times more true positives per call than Chung and almost four times more than LTS, covers more kinds, trains a better proxy, and runs three times faster than LTS. With gold labels it beats both papers on all three values whenever positives are rare, and loses only where they are common. The last bar in each chart is QSB-Switch in the mode built for that value: the positives mode, which runs SEALS, finds the most positives; the kinds mode covers the most kinds; the F1 mode has the best F1. These are three different modes, and the next slide shows why one mode cannot win all three.`);

// ============================================================ 6 trade-off (1:00)
s = content("Talk", "No method tops all three values: the trade-off is built in");
card(s, 0.6, 1.5, 6.6, 5.2);
txt(s, "Why the three values pull apart", { x: 0.85, y: 1.65, w: 6.1, h: 0.4, fontSize: 18, bold: true, color: HEX.teal });
txt(s, [
  { text: "More positives vs more kinds. ", options: { bold: true, color: HEX.teal } },
  { text: "The most positives per call come from staying where positives are easiest to find. Every rare kind you cover costs labels spent where positives are scarce. Larger budgets make this cost smaller.", options: { breakLine: true } },
  { text: " ", options: { breakLine: true, fontSize: 8 } },
  { text: "More positives vs better F1. ", options: { bold: true, color: HEX.teal } },
  { text: "Chasing positives packs the sample into a small corner of the table. A model trained on that corner has not seen the rest: SEALS finds the most positives, but 23% of the test data looks like nothing it labelled.", options: { breakLine: true } },
  { text: " ", options: { breakLine: true, fontSize: 8 } },
  { text: "What F1 needs. ", options: { bold: true, color: HEX.teal } },
  { text: "Both enough positives and a sample that looks like the whole table. Random sampling has the second, SEALS the first; the best F1 sits in between." },
], { x: 0.85, y: 2.2, w: 6.1, h: 4.4, fontSize: 16 });
txt(s, [{ text: "We changed only how many rows in each batch are picked at random. ", options: { bold: true, color: HEX.teal } }, { text: "Each value is best at a different share:" }], { x: 7.5, y: 1.5, w: 5.2, h: 0.8, fontSize: 15 });
[["ppc_true", "Positives per call peak at", 0, f3], ["kinds_coverage", "Kinds peak at", 0.05, f2], ["proxy_f1", "F1 peaks at", 0.3, f3]].forEach(([k, lab, v, fm], i) => {
  const y = 2.45 + i * 1.42;
  card(s, 7.5, y, 5.2, 1.25, i === 2 ? HEX.sand : HEX.mist);
  txt(s, `${Math.round(v * 100)}%`, { x: 7.7, y: y + 0.15, w: 1.6, h: 1.0, fontSize: 40, bold: true, color: HEX.teal, fontFace: THEME.headFontFace, valign: "middle" });
  txt(s, [{ text: `${lab} ${Math.round(v * 100)}% random`, options: { bold: true, breakLine: true } }, { text: `${fm(pt("random", "gold", v)[k])} (default 15%: ${fm(pt("random", "gold", 0.15)[k])})` }], { x: 9.4, y: y + 0.2, w: 3.2, h: 0.95, fontSize: 14, valign: "middle" });
});
s.addNotes("[1:00] This is not an accident of our methods. First, you find the most positives by staying where they are easiest to find, so every rare kind you cover costs some positives per call. Second, chasing positives packs the sample into a small corner of the table, and a model trained there has not seen the rest: SEALS leaves almost a quarter of the test data unlike anything it labelled. F1 needs both enough positives and a representative sample. Inside one method, changing only the share of random rows, positives per call peak at zero percent, kinds at five, and F1 at thirty percent random rows. The paper gives formal bounds.");

// ============================================================ 7 QSB-Switch (1:00)
s = content("Talk", "QSB-Switch: the requirement picks the mode; F1 comes first");
const R7 = [
  ["F1 (default)", "QSB-Synth; BERT at the end if the LLM passes a check and (positives common or budget ≥ 2,000)", f3(G.qsb_switch.ppc_true), f2(G.qsb_switch.kinds_coverage), f3(G.qsb_switch.proxy_f1), f3(Q.qsb_switch.proxy_f1), G.qsb_switch.t_per_query_reused_emb_s.toFixed(1)],
  ["F1, LR only", "same, never BERT", f3(G.qsb_switch.ppc_true), f2(G.qsb_switch.kinds_coverage), f3(LATE.lr_only_f1_gold), f3(LATE.lr_only_f1_qwen), LATE.lr_only_reuse_s.toFixed(1)],
  ["Positives", "SEALS: neighbours of labelled rows, most likely positives first", f3(G.seals.ppc_true), f2(G.seals.kinds_coverage), f3(G.seals.proxy_f1), f3(Q.seals.proxy_f1), G.seals.t_per_query_reused_emb_s.toFixed(1)],
  ["Kinds", "QSB-Synth with 5% random rows (from the sweep)", f3(KM.gold.ppc_true), f2(KM.gold.kinds_coverage), f3(KM.gold.proxy_f1), f3(KM.llm.proxy_f1), LATE.kinds_reuse_s.toFixed(1)],
  ["LTS (reference)", "bandit + BERT every round", f3(G.lts_bert.ppc_true), f2(G.lts_bert.kinds_coverage), f3(G.lts_bert.proxy_f1), f3(Q.lts_bert.proxy_f1), G.lts_bert.t_per_query_reused_emb_s.toFixed(0)],
];
const best = [[2, 2], [3, 3], [4, 0], [5, 3]]; // [column, row] of the best value: positives (SEALS), kinds (kinds mode), F1 gold (F1 mode), F1 Qwen (kinds mode)
const body7 = zebra(R7).map((r, ri) => r.map((c, ci) => ({ ...c, options: { ...c.options, bold: ci === 0 || best.some(([bc, br]) => bc === ci && br === ri), color: ri === 4 ? HEX.dgrey : HEX.ink } })));
s.addTable([hrow(["Mode", "Engine", "Positives / call", "Kinds", "F1, gold labels", "F1, Qwen labels", "s / query*"]), ...body7], { ...tbl, x: 0.6, y: 1.5, w: 12.1, colW: [1.55, 4.65, 1.25, 0.9, 1.25, 1.25, 1.25], fontSize: 13, rowH: 0.6 });
txt(s, [
  { text: `Gold F1 ${f3(G.qsb_switch.proxy_f1)}: best of all 13 methods at every budget (0.528 at 5,000 labels). `, options: { bold: true } },
  { text: "Rule chosen on seed 0 only; on held-out seeds 1–4 it scores 0.462 against 0.449 for the next best. BERT buys +0.047 gold F1 for about 4× the time per query. *Per query once the table's embeddings exist." },
], { x: 0.6, y: 5.3, w: 12.1, h: 1.3, fontSize: 14 });
s.addNotes("[1:00] So our final method, QSB-Switch, has three modes, and the user's requirement picks one. The default is F1: QSB seeded by the LLM's example positives, and one BERT fine-tune at the end, but only if the LLM passes a check and the data have enough positives or a large budget. It has the best gold F1 of all thirteen methods at every budget, and the rule was chosen on one seed and tested on the other four. If speed matters most, the same mode with LR only takes about thirteen seconds per query. The positives mode is SEALS, unchanged, because nothing we built beat it on that value. The kinds mode uses five percent random rows, which the sweep found.");

// ============================================================ 8 real LLM (0:40)
s = content("Talk", "With a real LLM labeler (Qwen2.5-14B)");
card(s, 0.6, 1.55, 12.1, 3.9);
txt(s, [
  { text: "Qwen is not always right. ", options: { bold: true, color: HEX.teal } },
  { text: "On shark ads it is almost always right, but on toxic comments most of its \"yes\" answers are wrong.", options: { breakLine: true } },
  { text: " ", options: { breakLine: true, fontSize: 10 } },
  { text: "QSB still wins. ", options: { bold: true, color: HEX.teal } },
  { text: "When positives are rare, QSB still beats both papers on all three values in almost every case.", options: { breakLine: true } },
  { text: " ", options: { breakLine: true, fontSize: 10 } },
  { text: "Our F1 mode trusted Qwen too much. ", options: { bold: true, color: HEX.rust } },
  { text: `Its BERT model learned Qwen's mistakes, so its F1 (${f3(Q.qsb_switch.proxy_f1)}) fell below the same mode using LR alone (${f3(LATE.lr_only_f1_qwen)}).`, options: { breakLine: true } },
  { text: " ", options: { breakLine: true, fontSize: 10 } },
  { text: "With an accurate labeler, ", options: { bold: true, color: HEX.teal } },
  { text: `the F1 mode is the best of all methods (F1 ${f3(G.qsb_switch.proxy_f1)}).` },
], { x: 1.0, y: 1.9, w: 11.3, h: 3.4, fontSize: 21 });
s.addNotes("[0:40] Now with a real LLM as the labeler. Qwen is not always right: on shark ads it is almost always right, but on toxic comments most of its yes answers are wrong. Even so, when positives are rare, QSB still beats both papers in almost every case. Our F1 mode trusted Qwen too much, so its BERT model learned Qwen's mistakes, and its F1 fell below the same mode with LR alone. With an accurate labeler, the F1 mode is the best of all methods.");

// ============================================================ 9 conclusion (0:20)
s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Talk" });
s.addText("Yes, for needles, at query speed", { placeholder: "title" });
s.addText([
  { text: `QSB beats Chung and LTS on all three values whenever positives are rare, ${spd.toFixed(1)}× faster than LTS`, options: { bullet: true, breakLine: true } },
  { text: "No method tops all three: we bound the trade-off and measure it", options: { bullet: true, breakLine: true } },
  { text: `QSB-Switch: best gold F1 of 13 methods (${f3(G.qsb_switch.proxy_f1)}); next, a prevalence-corrected labeler check`, options: { bullet: true, breakLine: true } },
  { text: "Code, results and paper: github.com/shuhancai183/Data-Engineering-Final-Project", options: { bullet: true } },
], { placeholder: "body" });
s.addNotes("[0:20] To conclude: for needle queries, QSB beats both papers on all three values at query speed. No method can top all three, and we bound and measure why. QSB-Switch lets the requirement choose, with the best F1 of thirteen methods. Everything is on GitHub. Thank you.");

// ============================================================ backup
pres.addSection({ title: "Backup" });
s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Backup" });
s.addText("Backup slides", { placeholder: "title" });
s.addText("For questions: trade-off formulas · speed and tokens · BERT vs LR · why the F1 mode loses with Qwen · design-value sweep · where QSB wins · positive rates vs the handout", { placeholder: "body" });

// B0 trade-off formulas
s = content("Backup", "The trade-off in formulas (proof sketches in the paper)");
card(s, 0.6, 1.5, 12.1, 5.2);
txt(s, [
  { text: "Positives per call vs kinds. ", options: { bold: true, color: HEX.teal } },
  { text: "Kind j yields a positive with probability q", options: {} }, ...sub("", "j"), { text: " per label spent where it lives (q" }, ...sub("", "1"),
  { text: " the easiest). Finding it with probability 1 − δ costs about ln(1/δ)/q" }, ...sub("", "j"), { text: " labels, each yielding q" }, ...sub("", "j"), { text: " instead of q" }, ...sub("", "1"), { text: ":", options: { breakLine: true } },
  ...sub("        ppc ≤ q", "1"), { text: " − ln(1/δ)/B · Σ" }, ...sub("", "covered j ≠ 1"), { text: " (q" }, ...sub("", "1"), { text: "/q" }, ...sub("", "j"), { text: " − 1)", options: { breakLine: true } },
  { text: "Example: q", options: {} }, ...sub("", "1"), { text: " = 0.5, q" }, ...sub("", "j"), { text: " = 0.05, δ = 0.1: covering that kind costs up to 0.041 positives per call at B = 500, and 0.004 at B = 5,000.", options: { breakLine: true } },
  { text: " ", options: { breakLine: true, fontSize: 8 } },
  { text: "Positives per call vs F1. ", options: { bold: true, color: HEX.teal } },
  { text: "Positives sit in a region holding a share ρ of the table; reaching ppc puts a share a of the labels there. The divergence that governs learning under distribution shift (Cortes, Mansour and Mohri, 2010):", options: { breakLine: true } },
  ...sub("        d", "2"), { text: "(table ‖ sample) ≥ (1 − ρ)²/(1 − a) + ρ²/a,     error bound ∝ √(d" }, ...sub("", "2"), { text: "/B)", options: { breakLine: true } },
  { text: "Random sampling (a = ρ) gives 1. With ρ = 0.05: a = 0.9 gives d" }, ...sub("", "2"), { text: " ≥ 9 (bound about 3× random's); a = 0.99 gives about 90 (about 9.5×).", options: { breakLine: true } },
  { text: " ", options: { breakLine: true, fontSize: 8 } },
  { text: "Measured on 885 gold-label runs. ", options: { bold: true, color: HEX.teal } },
  { text: "F1 ≈ 0.081 · ln(positives found) + 0.111 · n" }, ...sub("", "eff"), { text: "/B   (R² = 0.45), where n" }, ...sub("", "eff"),
  { text: "/B is how representative the sample is (1 = like a random sample). The fit predicts QSB's F1 lead over SEALS at +0.030; observed +0.036.", options: { breakLine: true } },
  { text: " ", options: { breakLine: true, fontSize: 8 } },
  { text: "These bound what can be guaranteed; they do not prove that every algorithm must lose F1.", options: { italic: true, color: HEX.dgrey } },
], { x: 0.9, y: 1.7, w: 11.5, h: 4.9, fontSize: 15 });

// B1 speed and tokens
s = content("Backup", "Speed and LLM tokens (gold labels, 90 runs each)");
const TK = { chung: [13367, 13367], lts_bert: [4959, 5157], anchoral_lr_oracle: [2641, 6273], qsb: [1525, 1869], qsb_switch: [1420, 1681], seals: [1255, 1447] };
const RB1 = [["Chung (random + LR)", "chung"], ["LTS (bandit + BERT)", "lts_bert"], ["AnchorAL, oracle start", "anchoral_lr_oracle"], ["QSB (LR)", "qsb"], ["QSB-Switch, F1 mode", "qsb_switch"], ["Positives mode (SEALS)", "seals"]]
  .map(([n, m]) => [n, G[m].t_total_s.toFixed(0), G[m].t_per_query_reused_emb_s.toFixed(1), TK[m][0].toLocaleString("en-US"), TK[m][1].toLocaleString("en-US")]);
RB1.push(["Kinds mode", "50", LATE.kinds_reuse_s.toFixed(1), "1,314", "1,544"]);
s.addTable([hrow(["Method", "Total s (incl. embedding)", "s / query, embeddings reused", "Tokens / true positive, gold", "Tokens / true positive, Qwen"]), ...zebra(RB1)], { ...tbl, x: 0.6, y: 1.5, w: 12.1, colW: [3.3, 2.2, 2.2, 2.2, 2.2], fontSize: 14, rowH: 0.5 });
txt(s, [
  { text: "Every method buys the same number of labels: 266–289 Qwen tokens per call, ~133k tokens per run at 500 labels, 532k at 2,000. ", options: {} },
  { text: "Labelling every row instead: 0.0127 s per row on an A100, about 34 minutes for Jigsaw (159,571 rows). The F1 mode adds 100 calls once per query for its labeler check.", options: {} },
], { x: 0.6, y: 5.75, w: 12.1, h: 1.0, fontSize: 14, color: HEX.dgrey });

// B2 BERT vs LR only
s = content("Backup", "F1 mode: BERT buys F1 with good labels, costs time always");
s.addTable([hrow(["Budget", "Gold: with BERT / LR only (W–L)", "Qwen: with BERT / LR only (W–L)", "Extra s per query for BERT"]), ...zebra([
  ["500", "0.419 / 0.380 (10–1)", "0.361 / 0.369 (5–13)", "11"],
  ["1,000", "0.466 / 0.428 (10–0)", "0.397 / 0.408 (4–14)", "10"],
  ["2,000", "0.509 / 0.453 (29–15)", "0.388 / 0.422 (10–25)", "68"],
  ["5,000", "0.528 / 0.466 (37–8)", "0.413 / 0.418 (19–23)", "110"],
])], { ...tbl, x: 0.6, y: 1.5, w: 12.1, colW: [1.6, 3.8, 3.8, 2.9], fontSize: 15, rowH: 0.6 });
txt(s, [
  { text: "Same sampler, so positives per call, kinds and tokens are unchanged. ", options: { bold: true } },
  { text: `Gold labels: BERT wins ${LATE.bert_wl} paired runs (p = 0.003), most where positives are common (Toxic 7.9%: 0.246 vs 0.140). Qwen labels: it loses ${LATE.qwen_bert_wl} (p = 0.002), because it learns Qwen's false alarms. Per query: 52.5 s with BERT vs 13.3 s LR only, both well under LTS's 196 s. The LR-only version keeps BERT out of the whole query.` },
], { x: 0.6, y: 4.75, w: 12.1, h: 1.8, fontSize: 15 });

// B3 Qwen breakdown
s = content("Backup", "Why the F1 mode loses to the kinds mode with Qwen labels");
s.addTable([hrow(["Qwen labels, 90 runs", "F1", "Change"]), ...zebra([
  ["F1 mode: 15% random rows, BERT or LR by the rule", "0.374", ""],
  ["Same sampler and seeds, always LR", "0.396", "+0.022: choosing BERT hurt"],
  ["5% random rows, LR (the kinds mode)", "0.409", "+0.013: fewer random rows helped"],
])], { ...tbl, x: 0.6, y: 1.5, w: 12.1, colW: [6.1, 1.4, 4.6], fontSize: 15, rowH: 0.6 });
txt(s, [
  { text: "BERT copied false alarms: ", options: { bold: true } }, { text: "chosen in 51 of 90 runs; Shark (Qwen precise) 0.753 vs 0.734 with LR, Jigsaw severe 0.210 vs 0.294. Both checks were fooled: the labeler check used a ~20%-positive set, and the prevalence test counts Qwen's answers (it says yes to 11–21% of toxicity rows).", options: { breakLine: true } },
  { text: "Random rows import false positives: ", options: { bold: true } }, { text: "in a needle table Qwen says yes to many random rows. Alone not significant on held-out seeds (41–28, p = 0.15); with gold labels no effect." },
], { x: 0.6, y: 4.2, w: 12.1, h: 2.5, fontSize: 15, paraSpaceAfter: 8 });

// B4 sweep curves
s = content("Backup", "QSB's design values: the defaults hold; random share trades");
{
  const pr = c => SWP.points[`random|${c}`].slice().sort((a, b) => a.value - b.value);
  const xl = pr("gold").map(p => `${Math.round(p.value * 100)}%`);
  [["ppc_true", "True positives per call"], ["kinds_coverage", "Kinds covered"], ["proxy_f1", "Gold F1 of the proxy"]].forEach(([k, t], i) => {
    s.addChart(pres.charts.LINE, [["gold", "Gold labels"], ["llm", "Qwen labels"]].map(([c, n]) => ({ name: n, labels: xl, values: pr(c).map(p => +p[k].toFixed(3)) })), {
      ...chartBase(), valAxisHidden: false, x: 0.5 + i * 4.15, y: 1.4, w: 4.0, h: 3.6, title: t, showValue: false, chartColors: [HEX.teal, HEX.rust], valGridLine: { color: "E3E8EA", size: 0.5 },
      lineSize: 2, lineDataSymbol: "circle", lineDataSymbolSize: 6, valAxisLabelFormatCode: "0.00", valAxisMinVal: { ppc_true: 0, kinds_coverage: 0.4, proxy_f1: 0.25 }[k],
      catAxisTitle: "random rows per batch (default 15%)", showCatAxisTitle: true, catAxisTitleFontSize: 10, catAxisTitleColor: HEX.dgrey, catAxisTitleFontFace: "+mn-lt",
    });
  });
  txt(s, [{ text: "■ Gold labels   ", options: { color: HEX.teal, bold: true } }, { text: "■ Qwen labels", options: { color: HEX.rust, bold: true } }], { x: 0.6, y: 5.05, w: 12.1, h: 0.3, fontSize: 12, align: "center" });
  txt(s, "47 values, 8,460 runs, 4.6 CPU-hours; one value changed at a time (clusters 5–300, seed share 0–50%, random share 0–100%, seed cap). Held out (pick on seed 0, test seeds 1–4): no value beats the defaults on F1; 5% random adds 0.034 kinds (57–22, p = 1e-4), now the kinds mode. 5 clusters lose kinds; 300 lose positives per call.", { x: 0.6, y: 5.45, w: 12.1, h: 1.2, fontSize: 14, color: HEX.dgrey });
}

// B4b where QSB wins and loses
s = content("Backup", "Where QSB beats both papers on all three values");
{
  const ord = [["jigsaw_threat|natural", "Jigsaw threat", "0.30%"], ["toxic_conv|0.005", "Toxic Conversations", "0.5%"], ["jigsaw_severe|0.005", "Jigsaw severe", "0.5%"],
    ["lts_shark|0.005", "Shark", "0.5%"], ["toxic_conv|0.01", "Toxic Conversations", "1%"], ["lts_shark|0.01", "Shark", "1%"],
    ["jigsaw_severe|natural", "Jigsaw severe", "1.9%"], ["lts_shark|natural", "Shark", "5.5%"], ["toxic_conv|natural", "Toxic Conversations", "7.9%"]];
  const res = (W, key) => [500, 2000].map(b => W.qsb.lost.includes(`${key}|${b}`) ? `loses at ${b.toLocaleString("en-US")}` : null).filter(Boolean);
  const cell = (W, key) => { const l = res(W, key); return l.length === 0 ? "wins at 500 and 2,000" : l.length === 2 ? "loses at both" : `wins at ${l[0].includes("2,000") ? "500" : "2,000"}, ${l[0]}`; };
  const rows = ord.map(([key, n, r]) => [n, r, cell(WG, key), cell(WQ, key)]);
  const body = zebra(rows).map(r => r.map((c, ci) => ({ ...c, options: { ...c.options, color: ci >= 2 && c.text.includes("lose") ? HEX.rust : HEX.ink, bold: ci >= 2 && c.text.includes("lose") } })));
  s.addTable([hrow(["Dataset", "Positive rate", "Gold labels", "Qwen labels"]), ...body], { ...tbl, x: 0.6, y: 1.45, w: 12.1, colW: [3.4, 1.8, 3.45, 3.45], fontSize: 14, rowH: 0.44 });
}
txt(s, [
  { text: "A setting = one dataset at one positive rate and one label budget, averaged over 5 seeds: 9 × 2 = 18. ", options: { bold: true } },
  { text: `Gold labels: QSB wins ${WG.qsb.all3} of ${WG.qsb.n}, every one at 1.9% or below. Qwen labels: ${WQ.qsb.all3} of ${WQ.qsb.n}; Qwen's false alarms cost two more at 2,000 labels.` },
], { x: 0.6, y: 6.0, w: 12.1, h: 0.8, fontSize: 14 });

// B5 positive rates vs handout
s = content("Backup", "Datasets and positive rates against the handout");
s.addTable([hrow(["Dataset", "Rows", "Settings (pool positives)", "In the handout's 0.1–5%?"]), ...zebra([
  ["Toxic Conversations (MTEB)", "99,583", "7.9% (5,433) · 1% (548) · 0.5% (243)", "1%, 0.5% yes; 7.9% is the Chung control"],
  ["Jigsaw threat", "159,571", "0.30% (252)", "yes"],
  ["Jigsaw severe", "159,571", "1.9% (1,991) · 0.5% (451)", "yes"],
  ["LTS Shark (eBay)", "14,990", "5.5% (700) · 1% (104) · 0.5% (52)", "1%, 0.5% yes; 5.5% natural (\"about 5%\")"],
])], { ...tbl, x: 0.6, y: 1.5, w: 12.1, colW: [3.0, 1.3, 4.0, 3.8], fontSize: 14, rowH: 0.62 });
txt(s, [
  { text: "Handout: at least three datasets (Chung reproduction, naturally rare, nuanced predicate), all with human gold labels: met. ", options: { bold: true, breakLine: true } },
  { text: "Rates were lowered by removing positives, as the handout suggests. Gaps: nothing below 0.3%; Shark's test set is the 499 expert ads (102 positive, ~20%), so its F1 is not measured at the needle rate; Shark's pool labels are LTS's shipped labels." },
], { x: 0.6, y: 4.85, w: 12.1, h: 1.8, fontSize: 15 });

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
