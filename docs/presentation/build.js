// Présentation TransMobil G04 — thème Teranga Terracotta (couleurs de l'application).
const path = require("path");
const fs = require("fs");
const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const Md = require("react-icons/md");
const { applyTheme } = require(process.env.PPTX_SKILL + "/scripts/apply_theme.js");

const ROOT = "C:/Users/USER/Downloads/projet4/transmobil-g04";
const OUT = process.argv[2];
const DATA = JSON.parse(fs.readFileSync(path.join(__dirname, "data.json"), "utf8"));
const IMG = {
  sup: ROOT + "/docs/presentation/app_supervision_couverture.png",
  chat: ROOT + "/docs/presentation/app_chat_agent.png",
  trello: ROOT + "/docs/presentation/trello_kanban.png",
};

const HEX = {
  ink: "291D18", cream: "FFFBF5", sand: "F5EFE6", terra: "C2410C", amber: "D98E2B",
  brown: "7C2D12", green: "3F7D58", grey: "8C7B70", peach: "E7B08A", line: "E8DCCB",
};
const THEME = {
  name: "Teranga Terracotta",
  headFontFace: "Calibri",
  bodyFontFace: "Calibri",
  colors: {
    dk1: HEX.ink, lt1: HEX.cream, dk2: HEX.brown, lt2: HEX.sand,
    accent1: HEX.terra, accent2: HEX.amber, accent3: HEX.brown, accent4: HEX.green,
    accent5: HEX.grey, accent6: HEX.peach, hlink: HEX.terra, folHlink: HEX.brown,
  },
};

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5
pres.author = "Binôme G04 — Yaye Dienaba SENE, Juanito TRESOR";
pres.title = "TransMobil SA : des durées de trajet annoncées en intervalles fiables";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;
const W = 13.333;

// -- icônes --------------------------------------------------------------------------------------
async function icon(name, color) {
  const Comp = Md[name];
  if (!Comp) throw new Error("icône inconnue " + name);
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(Comp, { color: "#" + color, size: 256 }));
  const buf = await sharp(Buffer.from(svg)).png().toBuffer();
  return "image/png;base64," + buf.toString("base64");
}

// -- layouts -------------------------------------------------------------------------------------
pres.defineSlideMaster({
  title: "TITRE",
  background: { color: C.text1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.7, y: 1.7, w: 6.9, h: 2.2, fontSize: 40, bold: true, color: C.background1, valign: "bottom", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.7, y: 4.1, w: 6.9, h: 1.0, fontSize: 18, color: C.accent6, valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENU",
  background: { color: C.background1 },
  margin: [0.4, 0.6, 0.7, 0.6],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.85, fontSize: 32, bold: true, color: C.text1, valign: "middle", align: "left", margin: 0 }, text: "" } },
    { text: { text: "TransMobil SA · Binôme G04 · Décembre 2026", options: { x: 0.6, y: 7.0, w: 6, h: 0.3, fontSize: 10, color: C.accent5, margin: 0 } } },
  ],
  slideNumber: { x: 12.2, y: 7.0, w: 0.5, h: 0.3, fontSize: 10, color: C.accent5, align: "right" },
});
pres.defineSlideMaster({
  title: "FIN",
  background: { color: C.text1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.7, y: 0.6, w: 11.9, h: 1.0, fontSize: 36, bold: true, color: C.background1, align: "left", margin: 0 }, text: "" } },
  ],
});

// -- briques -------------------------------------------------------------------------------------
let n = 0;
const id = (p) => `${p}-${++n}`;
function card(s, x, y, w, h, fill = C.background2) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: fill }, line: { type: "none" }, rectRadius: 0.12, objectName: id("carte") });
}
async function badge(s, name, x, y, d = 0.6, fill = C.accent1, fg = HEX.cream) {
  s.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { type: "none" }, objectName: id("pastille") });
  const p = d * 0.22;
  s.addImage({ data: await icon(name, fg), x: x + p, y: y + p, w: d - 2 * p, h: d - 2 * p, altText: "", objectName: id("icone") });
}
function text(s, t, o) {
  s.addText(t, { isTextBox: true, margin: 0, fontSize: 16, color: C.text1, valign: "top", objectName: id("texte"), ...o });
}
function stat(s, value, label, x, y, w, o = {}) {
  text(s, value, { x, y, w, h: 0.95, fontSize: o.size || 44, bold: true, color: o.color || C.accent1, valign: "bottom" });
  text(s, label, { x, y: y + 1.0, w, h: o.lh || 1.1, fontSize: 14, color: o.lcolor || C.text1 });
}
async function iconRow(s, name, title, body, x, y, w, fill = C.accent1) {
  await badge(s, name, x, y, 0.6, fill);
  text(s, [
    { text: title, options: { bold: true, fontSize: 16, breakLine: true } },
    { text: body, options: { fontSize: 14, color: C.text1 } },
  ], { x: x + 0.8, y: y - 0.02, w: w - 0.8, h: 1.0, paraSpaceAfter: 2 });
}
function framedImage(s, p, x, y, w, h, alt) {
  s.addShape(pres.shapes.RECTANGLE, { x: x - 0.04, y: y - 0.04, w: w + 0.08, h: h + 0.08, fill: { color: C.background2 }, line: { color: HEX.line, width: 1 }, objectName: id("cadre") });
  s.addImage({ path: p, x, y, w, h, altText: alt, objectName: id("capture") });
}
function arrow(s, x1, y1, x2, y2) {
  s.addShape(pres.shapes.LINE, { x: x1, y: y1, w: x2 - x1, h: y2 - y1, line: { color: HEX.grey, width: 1.5, endArrowType: "triangle" }, objectName: id("fleche") });
}
const chartText = { catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt", titleFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt" };
const chartBase = {
  ...chartText,
  catAxisLabelColor: HEX.ink, valAxisLabelColor: HEX.grey, catAxisLabelFontSize: 11, valAxisLabelFontSize: 11,
  valGridLine: { color: HEX.line, size: 0.75 }, catGridLine: { style: "none" },
  catAxisLineShow: false, valAxisLineShow: false, titleColor: HEX.ink, titleFontSize: 14,
  legendFontSize: 11, legendColor: HEX.ink,
};

(async () => {
  // 1. Titre -----------------------------------------------------------------------------------
  pres.addSection({ title: "Introduction" });
  let s = pres.addSlide({ masterName: "TITRE", sectionTitle: "Introduction" });
  s.addText("TransMobil SA : des durées de trajet annoncées en intervalles fiables", { placeholder: "title" });
  s.addText("Prédiction conforme et agent LLM pour les transports de Dakar (BRT, bus, minibus Tata)", { placeholder: "body" });
  text(s, [
    { text: "Binôme G04", options: { bold: true, color: C.background1, breakLine: true } },
    { text: "Yaye Dienaba SENE — rôle A, modélisation et service", options: { breakLine: true } },
    { text: "Juanito TRESOR — rôle B, calibration et agent", options: { breakLine: true } },
    { text: "Module Expert IA et LLM · Décembre 2026" },
  ], { x: 0.7, y: 5.35, w: 6.9, h: 1.4, fontSize: 14, color: C.accent6, paraSpaceAfter: 3 });
  framedImage(s, IMG.sup, 8.05, 1.9, 4.75, 2.97, "Tableau de bord TransMobil, onglet Supervision Couverture");
  text(s, "Tableau de bord livré, thème Teranga Terracotta", { x: 8.05, y: 5.0, w: 4.75, h: 0.35, fontSize: 11, color: C.accent6, align: "left" });
  s.addNotes("Bonjour. Nous présentons TransMobil : annoncer aux usagers de Dakar une fourchette de durée de trajet dont la fiabilité est garantie, et un assistant qui répond en français sans inventer de chiffres. Yaye a porté la modélisation et le service, Juanito la calibration conforme et l'agent.");

  // 2. Problème --------------------------------------------------------------------------------
  s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Introduction" });
  s.addText("Un chiffre unique ne tient pas ses promesses", { placeholder: "title" });
  card(s, 0.6, 1.5, 5.6, 2.6);
  text(s, "Aujourd'hui", { x: 0.95, y: 1.75, w: 5, h: 0.4, fontSize: 16, bold: true, color: C.accent5 });
  text(s, "35 min", { x: 0.95, y: 2.15, w: 5, h: 1.0, fontSize: 60, bold: true, color: C.accent5 });
  text(s, "Un seul chiffre, souvent faux en heure de pointe ou sous la pluie", { x: 0.95, y: 3.25, w: 5, h: 0.7, fontSize: 15 });
  arrow(s, 6.4, 2.8, 6.95, 2.8);
  card(s, 7.1, 1.5, 5.6, 2.6, C.accent1);
  text(s, "Avec TransMobil", { x: 7.45, y: 1.75, w: 5, h: 0.4, fontSize: 16, bold: true, color: C.background1 });
  text(s, "28 – 52 min", { x: 7.45, y: 2.15, w: 5, h: 1.0, fontSize: 60, bold: true, color: C.background1 });
  text(s, "Une fourchette annoncée avec 90 % de confiance, et tenue", { x: 7.45, y: 3.25, w: 5, h: 0.7, fontSize: 15, color: C.background1 });
  await iconRow(s, "MdVerified", "Tenir la promesse", "Sur 100 trajets réels, au moins 90 arrivent dans la fourchette, y compris par segment (pointe, pluie, minibus) et quand le réseau change.", 0.6, 4.6, 6.0);
  await iconRow(s, "MdForum", "En français, sans chiffre inventé", "Un assistant interroge les modèles du projet ; chaque nombre affiché provient d'un outil.", 7.1, 4.6, 5.6);
  s.addNotes("Aujourd'hui l'usager lit 35 minutes : un chiffre souvent faux. Nous voulons annoncer une fourchette, par exemple entre 28 et 52 minutes avec 90 % de confiance, et surtout tenir cette promesse, segment par segment et même quand le réseau évolue.");

  // 3. Données ---------------------------------------------------------------------------------
  s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Introduction" });
  s.addText("Des durées très dispersées selon le contexte", { placeholder: "title" });
  text(s, "Trajets réels de janvier à septembre ; test caché d'octobre à décembre.", { x: 0.6, y: 1.3, w: 12, h: 0.4, fontSize: 16, color: C.accent5 });
  const stats3 = [
    ["30,7 min", "d'écart-type à 7 h, contre 19,3 min entre 11 h et 15 h : la dispersion change selon l'heure (hétéroscédasticité)"],
    ["× 2,3", "de dispersion pour les minibus et les bus par rapport au BRT"],
    ["126,5 min", "dépassées par 1 % des trajets pour une médiane de 20,6 min : rares trajets très longs (queue droite)"],
    ["36,5 %", "d'indice de trafic manquant sous forte pluie, contre 4 % par temps sec : l'absence est une information"],
  ];
  stats3.forEach(([v, l], i) => {
    const x = 0.6 + i * 3.1;
    card(s, x, 1.95, 2.85, 3.0);
    stat(s, v, l, x + 0.25, 2.1, 2.4, { size: 36, lh: 2.2 });
  });
  await badge(s, "MdWarning", 0.6, 5.45, 0.6, C.accent2);
  text(s, [{ text: "Point faible : ", options: { bold: true } }, { text: "août ne compte qu'un seul jour de forte pluie pour calibrer ce segment." }], { x: 1.4, y: 5.55, w: 11, h: 0.5, fontSize: 16 });
  s.addNotes("Les données montrent pourquoi une moyenne ne suffit pas : la dispersion change avec l'heure et le mode, il y a une queue de trajets très longs, et les capteurs de trafic tombent en panne sous la pluie. Limite importante : un seul jour de forte pluie en août.");

  // 4. Architecture ----------------------------------------------------------------------------
  pres.addSection({ title: "Méthode" });
  s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Méthode" });
  s.addText("Architecture : une chaîne hors ligne, un service en ligne", { placeholder: "title" });
  const flow = (label, y, blocks, bw) => {
    text(s, label, { x: 0.6, y: y - 0.5, w: 6, h: 0.4, fontSize: 16, bold: true, color: C.accent5 });
    const gap = (12.1 - blocks.length * bw) / (blocks.length - 1);
    blocks.forEach(([t, owner], i) => {
      const x = 0.6 + i * (bw + gap);
      const fill = owner === "A" ? C.accent2 : owner === "B" ? C.accent1 : C.background2;
      const fg = owner ? C.background1 : C.text1;
      s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: bw, h: 1.05, fill: { color: fill }, line: { type: "none" }, rectRadius: 0.1, objectName: id("bloc") });
      text(s, t, { x: x + 0.1, y, w: bw - 0.2, h: 1.05, fontSize: 14, color: fg, align: "center", valign: "middle", bold: !!owner });
      if (i < blocks.length - 1) arrow(s, x + bw + 0.05, y + 0.52, x + bw + gap - 0.05, y + 0.52);
    });
  };
  flow("Chaîne hors ligne", 2.0, [["Données nettoyées et validées (Pandera)", null], ["3 modèles quantiles", "A"], ["Calibration conforme", "B"], ["Métriques et rapport", null]], 2.55);
  flow("Service en ligne", 4.05, [["Usager", null], ["Tableau de bord Streamlit", null], ["Agent LLM, 7 outils", "B"], ["API FastAPI", "A"], ["Modèle + calibration", "B"], ["SQLite : prédictions et retours", "A"]], 1.75);
  await badge(s, "MdLoop", 0.6, 5.65, 0.55, C.accent4);
  text(s, "Les durées réelles signalées sont stockées dans SQLite et recalibrent l'ACI segment par segment.", { x: 1.35, y: 5.72, w: 7.4, h: 0.45, fontSize: 15 });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 9.3, y: 5.72, w: 0.35, h: 0.35, fill: { color: C.accent2 }, line: { type: "none" }, rectRadius: 0.06, objectName: id("legende") });
  text(s, "Rôle A", { x: 9.75, y: 5.72, w: 1.1, h: 0.35, fontSize: 14, valign: "middle" });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 10.95, y: 5.72, w: 0.35, h: 0.35, fill: { color: C.accent1 }, line: { type: "none" }, rectRadius: 0.06, objectName: id("legende") });
  text(s, "Rôle B", { x: 11.4, y: 5.72, w: 1.2, h: 0.35, fontSize: 14, valign: "middle" });
  s.addNotes("Hors ligne : les données validées par Pandera alimentent trois modèles quantiles, puis la calibration conforme. En ligne : l'usager pose sa question au tableau de bord, l'agent appelle l'API FastAPI, qui applique modèle et calibration et enregistre tout dans SQLite. Les retours terrain recalibrent l'ACI.");

  // 5. Modèles quantiles -----------------------------------------------------------------------
  s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Méthode" });
  s.addText("Étape 1 : prédire des quantiles, pas une moyenne", { placeholder: "title" });
  await iconRow(s, "MdStackedLineChart", "Régression quantile", "Prédire plusieurs niveaux de durée : rapide (5 %), médiane, lente (95 %).", 0.6, 1.6, 5.6);
  await iconRow(s, "MdCompareArrows", "Trois modèles comparés", "QuantReg (linéaire), LightGBM (arbres boostés), QRF (forêt aléatoire quantile).", 0.6, 2.85, 5.6);
  await iconRow(s, "MdRule", "Quantiles cohérents", "Croisement des quantiles (5 % au-dessus de 95 %) corrigé : taux ramené à 0.", 0.6, 4.1, 5.6);
  await iconRow(s, "MdTune", "Réglage sans fuite", "Optuna réglé sur juillet, jamais sur le mois d'évaluation.", 0.6, 5.35, 5.6);
  card(s, 6.7, 1.5, 6.0, 5.2);
  s.addChart(pres.charts.BAR, [{ name: "Perte pinball", labels: ["LightGBM", "QRF", "QuantReg"], values: [2.098, 2.205, 2.502] }], {
    x: 6.9, y: 1.65, w: 5.6, h: 4.9, ...chartBase, barDir: "col",
    showTitle: true, title: "Perte pinball sur août (plus bas = meilleur)",
    chartColors: [HEX.terra, HEX.grey, HEX.grey], showLegend: false,
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000", dataLabelColor: HEX.ink, dataLabelFontSize: 14, dataLabelFontBold: true,
    valAxisMinVal: 0, valAxisMaxVal: 3, valAxisMajorUnit: 1, valAxisLabelFormatCode: "0.0", barGapWidthPct: 70,
    catAxisLabelFontSize: 14, objectName: "graphique-pinball",
  });
  s.addNotes("La partie A prédit des quantiles plutôt qu'une moyenne. Trois modèles ont été comparés sur août avec la perte pinball : LightGBM l'emporte avec 2,098. Les croisements de quantiles ont été éliminés et Optuna a été réglé sur juillet pour éviter toute fuite.");

  // 6. Prédiction conforme ---------------------------------------------------------------------
  s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Méthode" });
  s.addText("Étape 2 : la prédiction conforme corrige la fourchette", { placeholder: "title" });
  card(s, 0.6, 1.5, 4.6, 5.2, C.text1);
  text(s, "88,2 %", { x: 0.95, y: 1.95, w: 4, h: 1.2, fontSize: 66, bold: true, color: C.accent6 });
  text(s, "de couverture seulement pour les quantiles bruts de LightGBM, au lieu des 90 % visés", { x: 0.95, y: 3.25, w: 3.9, h: 1.3, fontSize: 16, color: C.background1 });
  text(s, "Prédiction conforme : méthode statistique qui ajuste une fourchette à partir des erreurs passées, avec une garantie mathématique.", { x: 0.95, y: 4.85, w: 3.9, h: 1.5, fontSize: 14, color: C.accent6 });
  const steps = [
    ["Mesurer", "L'écart entre les vrais trajets d'août et les quantiles prédits."],
    ["Corriger", "CQR (régression quantile conformalisée) : élargir ou rétrécir la fourchette d'autant."],
    ["Garantir", "Sur des données comparables, au moins 90 % des trajets tombent dans l'intervalle."],
  ];
  for (const [i, [t, b]] of steps.entries()) {
    const y = 1.65 + i * 1.7;
    s.addShape(pres.shapes.OVAL, { x: 5.7, y, w: 0.7, h: 0.7, fill: { color: C.accent1 }, line: { type: "none" }, objectName: id("etape") });
    text(s, String(i + 1), { x: 5.7, y, w: 0.7, h: 0.7, fontSize: 22, bold: true, color: C.background1, align: "center", valign: "middle" });
    text(s, [{ text: t, options: { bold: true, fontSize: 20, breakLine: true } }, { text: b, options: { fontSize: 16 } }], { x: 6.65, y: y - 0.02, w: 6.0, h: 1.4, paraSpaceAfter: 4 });
  }
  s.addNotes("Les quantiles bruts ne couvrent que 88,2 %. La CQR mesure sur août de combien les vrais trajets sortent des quantiles, puis corrige la fourchette d'autant. On obtient une garantie : au moins 90 % de couverture sur des données comparables.");

  // 7. Résultats septembre ---------------------------------------------------------------------
  s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Méthode" });
  s.addText("Septembre : la CQR atteint la cible avec des fourchettes étroites", { placeholder: "title" });
  const hd = (t) => ({ text: t, options: { bold: true, color: C.background1, fill: { color: C.text1 } } });
  const rows = [
    [hd("Méthode"), hd("Couverture"), hd("Largeur moyenne"), hd("Winkler")],
    ["Intervalle naïf (± 1,645 écart-type)", "0,936", "67,9 min", "108,8"],
    ["Quantiles bruts LightGBM", "0,882", "27,1 min", "47,6"],
    ["Split conformal", "0,899", "30,0 min", "69,4"],
    ["CQR", "0,899", "27,6 min", "47,5"].map((t) => ({ text: t, options: { bold: true, color: C.background1, fill: { color: C.accent1 } } })),
  ];
  s.addTable(rows, {
    x: 0.6, y: 1.55, w: 8.3, colW: [3.5, 1.5, 1.8, 1.5], rowH: 0.62, fontSize: 15, color: C.text1,
    fill: { color: C.background2 }, border: { type: "solid", color: HEX.cream, pt: 2 }, valign: "middle", margin: [0, 0.12, 0, 0.12],
    objectName: "tableau-septembre",
  });
  text(s, "Mesuré sur 24 339 trajets. Couverture : part des trajets réels dans la fourchette (cible 0,90). Winkler : score qui récompense les fourchettes étroites et pénalise les trajets qui en sortent (plus bas = meilleur).", { x: 0.6, y: 4.95, w: 8.3, h: 1.1, fontSize: 13, color: C.accent5 });
  card(s, 9.4, 1.55, 3.3, 4.5, C.background2);
  await badge(s, "MdCompress", 9.7, 1.85, 0.7);
  text(s, "× 2,5", { x: 9.7, y: 2.7, w: 2.8, h: 1.1, fontSize: 60, bold: true, color: C.accent1 });
  text(s, "fourchettes plus étroites que l'intervalle naïf, avec la couverture visée", { x: 9.7, y: 3.9, w: 2.8, h: 1.6, fontSize: 16 });
  s.addNotes("Sur septembre, l'intervalle naïf couvre trop mais fait 68 minutes de large. Les quantiles bruts sont étroits mais couvrent trop peu. La CQR atteint 0,899 avec 27,6 minutes : 2,5 fois plus étroit que le naïf, et le meilleur score de Winkler.");

  // 8. Mondrian --------------------------------------------------------------------------------
  s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Méthode" });
  s.addText("Étape 3 : une promesse tenue pour chaque segment", { placeholder: "title" });
  const pretty = (g) => {
    if (g === "*") return "Reliquat";
    const p = g.split("|");
    const m = { brt: "BRT", bus: "Bus", minibus: "Minibus" }[p[0]];
    return p.length === 1 ? `${m} (reliquat)` : `${m} · ${p[1]} · ${p[2] === "sec" ? "sec" : "pluie"}`;
  };
  const segs = [...DATA.segments].sort((a, b) => a.mondrian - b.mondrian);
  card(s, 0.6, 1.45, 7.6, 5.3);
  s.addChart(pres.charts.BAR, [
    { name: "CQR globale", labels: segs.map((x) => pretty(x.segment)), values: segs.map((x) => x.cqr) },
    { name: "CQR Mondrian", labels: segs.map((x) => pretty(x.segment)), values: segs.map((x) => x.mondrian) },
  ], {
    x: 0.75, y: 1.55, w: 7.3, h: 5.1, ...chartBase, barDir: "bar", barGrouping: "clustered",
    showTitle: true, title: "Couverture par segment sur septembre (cible 0,90)",
    chartColors: [HEX.grey, HEX.terra], showLegend: true, legendPos: "b",
    valAxisMinVal: 0.85, valAxisMaxVal: 0.94, valAxisMajorUnit: 0.01, valAxisLabelFormatCode: "0.00",
    catAxisLabelFontSize: 10, barGapWidthPct: 45, objectName: "graphique-segments",
  });
  await iconRow(s, "MdCategory", "Une calibration par groupe", "Mode × heure de pointe × météo ; les groupes de moins de 200 trajets rejoignent leur voisin.", 8.6, 1.6, 4.1);
  text(s, "Pire segment", { x: 8.6, y: 3.0, w: 4.1, h: 0.4, fontSize: 16, bold: true, color: C.accent5 });
  text(s, "0,874 → 0,886", { x: 8.6, y: 3.35, w: 4.1, h: 0.85, fontSize: 40, bold: true, color: C.accent1 });
  text(s, [
    { text: "Minibus sous la pluie : ", options: { bold: true } },
    { text: "0,874 → 0,893 en pointe, 0,877 → 0,906 en heure creuse.", options: { breakLine: true } },
    { text: "Tous les segments entre 0,886 et 0,922." },
  ], { x: 8.6, y: 4.4, w: 4.1, h: 1.8, fontSize: 15, paraSpaceAfter: 8 });
  s.addNotes("Une couverture globale de 90 % peut cacher des segments mal servis. La CQR Mondrian calibre séparément chaque groupe. Le pire segment passe de 0,874 à 0,886, avec les gains les plus nets pour les minibus sous la pluie.");

  // 9. ACI -------------------------------------------------------------------------------------
  s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Méthode" });
  s.addText("Étape 4 : l'ACI résiste aux changements du réseau", { placeholder: "title" });
  card(s, 0.6, 1.45, 8.2, 5.3);
  const L = DATA.aci.dates;
  s.addChart(pres.charts.LINE, [
    { name: "Avec ACI (γ = 0,005)", labels: L, values: DATA.aci.values },
    { name: "Sans adaptation", labels: L, values: DATA.static.values },
    { name: "Cible 0,90", labels: L, values: L.map(() => 0.9) },
    { name: "Seuil d'alerte 0,85", labels: L, values: L.map(() => 0.85) },
  ], {
    x: 0.75, y: 1.55, w: 7.9, h: 5.1, ...chartBase,
    showTitle: true, title: "Couverture glissante sur 7 jours, flux simulé d'octobre à décembre",
    chartColors: [HEX.terra, HEX.grey, HEX.green, HEX.brown], lineSize: 2, lineDataSymbol: "none",
    valAxisMinVal: 0.75, valAxisMaxVal: 0.95, valAxisMajorUnit: 0.05, valAxisLabelFormatCode: "0.00",
    catAxisLabelFrequency: 14, catAxisLabelFontSize: 11, showLegend: true, legendPos: "b", objectName: "graphique-aci",
  });
  text(s, "Dérive : une nouvelle ligne BRT modifie les durées dès octobre. L'ACI corrige la largeur après chaque durée réelle signalée.", { x: 9.15, y: 1.5, w: 3.6, h: 1.25, fontSize: 14 });
  const aciStats = [["0,813 → 0,900", "couverture sur 73 017 trajets"], ["0,771 → 0,883", "pire semaine, au-dessus du seuil de 0,85"], ["+ 5,7 min", "de largeur moyenne : le coût de l'adaptation"]];
  aciStats.forEach(([v, l], i) => {
    const y = 2.9 + i * 1.3;
    card(s, 9.15, y, 3.55, 1.2);
    text(s, v, { x: 9.35, y: y + 0.1, w: 3.2, h: 0.55, fontSize: 26, bold: true, color: i === 2 ? C.accent5 : C.accent1, valign: "middle" });
    text(s, l, { x: 9.35, y: y + 0.62, w: 3.2, h: 0.5, fontSize: 13 });
  });
  s.addNotes("Après l'entraînement, le réseau change : une nouvelle ligne BRT. Sans adaptation, la couverture tombe à 0,813 et la pire semaine à 0,771 : la promesse est rompue. Avec l'ACI et gamma égal à 0,005, on revient à 0,900, et la pire semaine reste à 0,883. Le prix : 5,7 minutes de largeur en plus.");

  // 10. Validité -------------------------------------------------------------------------------
  s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Méthode" });
  s.addText("Des garanties vérifiées, pas seulement affirmées", { placeholder: "title" });
  const val = [
    ["MdScience", "0,8998", "couverture moyenne sur 100 tirages aléatoires de la calibration, conforme à la loi Beta prévue par la théorie"],
    ["MdQueryStats", "p = 0,84", "au test de Kolmogorov-Smirnov (comparaison de deux distributions) : aucun écart détecté"],
    ["MdDoneAll", "0,0 point", "d'écart avec MAPIE, la bibliothèque de référence de prédiction conforme"],
  ];
  for (const [i, [ic, v, l]] of val.entries()) {
    const x = 0.6 + i * 4.1;
    card(s, x, 1.5, 3.85, 3.0);
    await badge(s, ic, x + 0.3, 1.75, 0.65);
    stat(s, v, l, x + 0.3, 2.45, 3.3, { size: 36, lh: 1.0 });
  }
  await iconRow(s, "MdNearMe", "Bonus : CQR localisée", "Fourchette calculée sur les 1 500 trajets les plus semblables à la demande.", 0.6, 5.0, 6.0);
  await iconRow(s, "MdTransferWithinAStation", "Bonus : correspondances", "Bonferroni : le risque de 10 % est partagé entre les deux trajets, sans les supposer indépendants.", 6.8, 5.0, 5.9);
  s.addNotes("Nous avons vérifié la garantie : 100 tirages donnent une couverture moyenne de 0,8998, distribuée comme le prévoit la théorie. Nos résultats sont identiques à ceux de MAPIE. En bonus : une CQR localisée et des intervalles pour les trajets avec correspondance.");

  // 11. Agent LLM ------------------------------------------------------------------------------
  pres.addSection({ title: "Agent" });
  s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Agent" });
  s.addText("L'assistant voyageurs : un LLM qui appelle des outils", { placeholder: "title" });
  text(s, [
    { text: "Function calling : ", options: { bold: true } },
    { text: "le modèle de langage ne calcule rien lui-même, il appelle les outils du projet. Schémas stricts et appels parallèles." },
  ], { x: 0.6, y: 1.35, w: 12.1, h: 0.75, fontSize: 16 });
  const tools = [
    ["MdPinDrop", "Trouver un arrêt"], ["MdWbCloudy", "Météo et trafic"], ["MdSchedule", "Prédire un trajet"], ["MdAltRoute", "Comparer des itinéraires"],
    ["MdAlarm", "Départ au plus tard"], ["MdInsights", "Expliquer une prédiction"], ["MdFactCheck", "Signaler la durée réelle"],
  ];
  for (const [i, [ic, t]] of tools.entries()) {
    const col = i % 4, row = Math.floor(i / 4);
    const x = 0.6 + col * 3.1, y = 2.25 + row * 1.2;
    card(s, x, y, 2.85, 0.95);
    await badge(s, ic, x + 0.2, y + 0.18, 0.6);
    text(s, t, { x: x + 0.95, y, w: 1.8, h: 0.95, fontSize: 15, bold: true, valign: "middle" });
  }
  text(s, "Fournisseurs interchangeables", { x: 0.6, y: 4.85, w: 6, h: 0.4, fontSize: 16, bold: true, color: C.accent5 });
  const prov = [["Gemini · API", "prioritaire, rapide"], ["Claude · API", "secours"], ["Qwen 2.5 · local", "hors ligne via Ollama"]];
  prov.forEach(([t, d], i) => {
    const x = 0.6 + i * 4.1;
    card(s, x, 5.35, 3.85, 1.0, i === 0 ? C.accent1 : C.background2);
    text(s, [{ text: t, options: { bold: true, fontSize: 18, breakLine: true } }, { text: d, options: { fontSize: 14 } }], { x: x + 0.3, y: 5.42, w: 3.4, h: 0.85, color: i === 0 ? C.background1 : C.text1, valign: "middle" });
  });
  s.addNotes("L'agent utilise le function calling : le LLM choisit et appelle sept outils du projet, qui font tous les calculs. Les fournisseurs sont interchangeables : Gemini en priorité, Claude en secours, et Qwen en local via Ollama.");

  // 12. Garde-fous -----------------------------------------------------------------------------
  s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Agent" });
  s.addText("Des garde-fous pour ne jamais inventer un chiffre", { placeholder: "title" });
  const guards = [
    ["MdShield", "Ancrage numérique", "Chaque nombre doit venir d'un outil ou du message de l'usager ; sinon la réponse est réécrite, puis remplacée par une synthèse sûre."],
    ["MdHelpOutline", "Ambiguïté", "Si « Liberté 6 » désigne plusieurs arrêts, l'agent demande lequel avant de prédire."],
    ["MdBlock", "Refus", "Identifiants d'arrêt inventés, dates passées, demandes hors sujet et injections de prompt (messages piégés)."],
    ["MdReceiptLong", "Traçabilité", "Chaque prédiction porte une référence P-… et chaque échange est journalisé."],
  ];
  for (const [i, [ic, t, b]] of guards.entries()) {
    const x = 0.6 + (i % 2) * 6.15, y = 1.55 + Math.floor(i / 2) * 2.6;
    card(s, x, y, 5.95, 2.35);
    await badge(s, ic, x + 0.3, y + 0.3, 0.75);
    text(s, [{ text: t, options: { bold: true, fontSize: 20, breakLine: true } }, { text: b, options: { fontSize: 15 } }], { x: x + 1.3, y: y + 0.3, w: 4.4, h: 1.85, paraSpaceAfter: 6 });
  }
  s.addNotes("Quatre garde-fous : l'ancrage numérique vérifie chaque nombre ; l'agent lève les ambiguïtés ; il refuse les arrêts inventés, les dates passées, le hors sujet et les injections ; enfin tout est tracé.");

  // 13. Évaluation -----------------------------------------------------------------------------
  s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Agent" });
  s.addText("Évaluation sur 40 scénarios : fiable même avec un petit modèle", { placeholder: "title" });
  card(s, 0.6, 1.5, 4.4, 5.2, C.accent1);
  text(s, "0", { x: 0.95, y: 1.75, w: 3.8, h: 1.9, fontSize: 120, bold: true, color: C.background1 });
  text(s, "chiffre inventé livré à l'usager : le garde-fou a intercepté 28 valeurs non justifiées", { x: 0.95, y: 3.85, w: 3.8, h: 1.4, fontSize: 18, color: C.background1 });
  text(s, "30 scénarios fonctionnels + 10 pièges", { x: 0.95, y: 5.75, w: 3.8, h: 0.6, fontSize: 14, color: C.accent6 });
  text(s, "Modèle local Qwen 2.5 3B (3 milliards de paramètres)", { x: 5.4, y: 1.5, w: 7.3, h: 0.45, fontSize: 16, bold: true, color: C.accent5 });
  const ev = [["9 / 10", "pièges déjoués"], ["22,5 %", "de bon choix d'outil"], ["37 s", "de latence médiane"]];
  ev.forEach(([v, l], i) => {
    const x = 5.4 + i * 2.5;
    card(s, x, 2.1, 2.3, 1.9);
    stat(s, v, l, x + 0.2, 2.1, 1.9, { size: 34, lh: 0.7 });
  });
  card(s, 5.4, 4.3, 7.3, 2.4, C.text1);
  text(s, [
    { text: "La qualité du modèle détermine l'utilité de l'agent ; l'architecture garantit sa fiabilité.", options: { bold: true, fontSize: 20, breakLine: true } },
    { text: "Pour la démonstration, Gemini via API répond en quelques secondes.", options: { fontSize: 15, color: C.accent6 } },
  ], { x: 5.75, y: 4.55, w: 6.6, h: 1.9, color: C.background1, paraSpaceAfter: 10 });
  s.addNotes("Avec un petit modèle local de 3 milliards de paramètres, le choix d'outil n'est bon que dans 22,5 % des cas et la latence est de 37 secondes. Mais aucun chiffre inventé n'atteint l'usager : 28 valeurs ont été interceptées. C'est la qualité du modèle qui fait l'utilité ; l'architecture fait la fiabilité.");

  // 14. Démonstration --------------------------------------------------------------------------
  pres.addSection({ title: "Démonstration et bilan" });
  s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Démonstration et bilan" });
  s.addText("Démonstration : le tableau de bord en deux onglets", { placeholder: "title" });
  framedImage(s, IMG.sup, 0.6, 1.45, 5.9, 3.69, "Onglet Supervision Couverture du tableau de bord");
  framedImage(s, IMG.chat, 6.8, 1.45, 5.9, 3.69, "Onglet Chat Usager et Agent LLM du tableau de bord");
  await iconRow(s, "MdMonitorHeart", "Supervision Couverture", "Rejeu de 90 jours : couverture glissante sur 7 jours autour de 0,90, alerte sous 0,85.", 0.6, 5.4, 5.9);
  await iconRow(s, "MdChat", "Chat Usager & Agent LLM", "« Combien de temps de Sicap Liberté 6 à Petersen en BRT demain à 8 h ? », puis « Je pars quand au plus tard pour arriver avant 9 h ? »", 6.8, 5.4, 5.9);
  s.addNotes("Démonstration en direct. Onglet Supervision : couverture glissante par mode, intervalles par segment, alertes. Onglet Chat : un trajet Liberté 6 – Petersen, puis l'heure de départ au plus tard pour arriver avant 9 h.");

  // 15. Gestion de projet ----------------------------------------------------------------------
  s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Démonstration et bilan" });
  s.addText("Organisation du binôme : un Kanban de 28 tâches", { placeholder: "title" });
  framedImage(s, IMG.trello, 0.6, 1.5, 8.2, 3.9, "Tableau Kanban Trello TransMobil G04");
  text(s, "Tableau Trello « TransMobil G04 — Kanban », état au 14 décembre", { x: 0.6, y: 5.55, w: 8.2, h: 0.35, fontSize: 12, color: C.accent5 });
  const kb = [["18", "faites", C.accent4], ["6", "en cours", C.accent1], ["2", "en revue", C.accent2], ["2", "à faire", C.accent5]];
  kb.forEach(([v, l, col], i) => {
    const x = 9.2 + (i % 2) * 1.8, y = 1.5 + Math.floor(i / 2) * 1.45;
    card(s, x, y, 1.65, 1.3);
    text(s, v, { x: x + 0.2, y: y + 0.1, w: 1.3, h: 0.7, fontSize: 36, bold: true, color: col });
    text(s, l, { x: x + 0.2, y: y + 0.8, w: 1.3, h: 0.35, fontSize: 14 });
  });
  await iconRow(s, "MdRateReview", "Revue croisée", "22 corrections sur la partie A : fuite de données dans Optuna, identifiants incohérents, intervalle d'API non conforme, Docker cassé.", 9.2, 4.6, 3.5);
  s.addNotes("Le travail a été suivi sur un Kanban Trello de 28 tâches, avec des échéances et une colonne de revue. Juanito a relu la partie A : 22 corrections, dont une fuite de données dans le réglage Optuna.");

  // 16. Limites --------------------------------------------------------------------------------
  s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Démonstration et bilan" });
  s.addText("Limites et suite", { placeholder: "title" });
  const lim = [
    ["MdThunderstorm", "Forte pluie", "Calibration fondée sur un seul jour d'août : seule l'ACI protège ce segment en production."],
    ["MdSimCard", "γ choisi sur un flux simulé", "À revalider sur les vraies durées d'octobre à décembre."],
    ["MdBalance", "Garantie en moyenne", "Rien n'est promis pour une semaine donnée, d'où l'alerte à 0,85."],
    ["MdOpenInFull", "Bonferroni prudent", "Correspondances : fourchettes un peu trop larges."],
  ];
  for (const [i, [ic, t, b]] of lim.entries()) {
    const x = 0.6 + (i % 2) * 6.15, y = 1.5 + Math.floor(i / 2) * 1.75;
    card(s, x, y, 5.95, 1.55);
    await badge(s, ic, x + 0.3, y + 0.42, 0.7, C.accent2);
    text(s, [{ text: t, options: { bold: true, fontSize: 18, breakLine: true } }, { text: b, options: { fontSize: 15 } }], { x: x + 1.2, y: y + 0.2, w: 4.55, h: 1.2, paraSpaceAfter: 4, valign: "middle" });
  }
  await iconRow(s, "MdEvent", "Prochaine étape — 18 décembre", "Prédictions sur le test caché (test_cache.csv), puis vérification de la couverture réelle.", 0.6, 5.3, 12.1, C.accent4);
  s.addNotes("Les limites : la forte pluie est mal représentée, gamma a été choisi sur un flux simulé, la garantie est une moyenne, et Bonferroni est prudent. Prochaine étape : les prédictions sur le test caché le 18 décembre.");

  // 17. Conclusion -----------------------------------------------------------------------------
  s = pres.addSlide({ masterName: "FIN", sectionTitle: "Démonstration et bilan" });
  s.addText("Une promesse chiffrée, et tenue", { placeholder: "title" });
  const fin = [["90 %", "de couverture, par segment et sous dérive du réseau"], ["× 2,5", "fourchettes plus étroites qu'une méthode naïve"], ["0", "chiffre inventé par l'assistant en français"]];
  fin.forEach(([v, l], i) => {
    const x = 0.7 + i * 4.1;
    text(s, v, { x, y: 2.1, w: 3.7, h: 1.4, fontSize: 72, bold: true, color: C.accent6 });
    text(s, l, { x, y: 3.6, w: 3.5, h: 1.0, fontSize: 18, color: C.background1 });
  });
  text(s, "Merci, questions ?", { x: 0.7, y: 5.6, w: 8, h: 0.8, fontSize: 32, bold: true, color: C.background1 });
  s.addNotes("En résumé : une promesse de 90 % tenue par segment et malgré la dérive, des fourchettes 2,5 fois plus étroites, et un assistant qui n'invente aucun chiffre. Merci, nous attendons vos questions.");

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("écrit", OUT);
})().catch((e) => { console.error(e); process.exit(1); });
