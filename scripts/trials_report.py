"""Self-contained Russian report from the two aggregate samples per condition."""

import json
from html import escape


def routing_table(report):
    """Keep the simulated policy separate from the individual experimental runs."""
    bundle = report["rules"]["full"]
    labels = {
        "q4_only": "Только Qwen3 4B",
        "vl2_direct_0": "Затем Qwen3-VL 2B",
        "light_direct_0": "Затем GigaChat-3-Lightning",
        "pro_direct_0": "Затем GigaChat-3-Pro",
        "local_vote": "Голосуют 4 локальные модели",
        "all_vote": "Голосуют все 7 моделей",
    }
    lines = []
    for key, label in labels.items():
        if key not in bundle:
            continue
        x = bundle[key]
        rate = (
            f"{100 * x['agreement']:.1f}%".replace(".", ",") if x["accepted"] else "—"
        )
        lines.append(
            f'<tr><th scope="row">{escape(label)}</th>'
            f'<td><span class="mobile">Решено </span>{x["accepted"]} / {x["total"]}</td>'
            f'<td><span class="mobile">Согласие </span><b>{rate}</b> ({x["correct"]} / {x["accepted"]})</td>'
            f'<td><span class="mobile">Без вердикта </span>{x["abstained"]}</td></tr>'
        )
    return "".join(lines)


def confirmation_section(data):
    """Contrast the two prompts on pairs held out from the 200-pair pilot."""
    if not data:
        return ""

    def points(x):
        return f"{100 * x:.1f}".replace(".", ",").replace("-", "−")

    def rate(k, n):
        if not n:
            return "—"
        return f"<b>{points(k / n)}%</b> <small>({k} / {n})</small>"

    def difference(metric):
        delta = data["contrast"][metric + "_delta"]
        bounds = data["contrast"][metric + "_95"]
        if delta is None:
            return "—"
        change = ("+" if delta > 0 else "") + points(delta)
        text = f"<b>{change} п. п.</b>"
        if bounds:
            lo, hi = bounds
            text += f'<small class="ci">95% ДИ от {points(lo)} до {points(hi)} п. п.</small>'
        return text

    n = data["direct"]["swap"]["total"]
    lines = []
    for key, label in (("direct", "Прямой выбор"), ("rubric", "По критериям")):
        s = data[key]["swap"]
        correct = s["base_matches"] + s["matches"]
        lines.append(
            f'<tr><th scope="row">{label}</th>'
            f'<td><span class="mobile">Смена выбора</span>{rate(s["flips"], s["n"])}</td>'
            f'<td><span class="mobile">Согласие с людьми</span>{rate(correct, 2 * s["n"])}</td></tr>'
        )
    return f"""
<section id="confirmation">
  <h2>Проверка двух инструкций на {n} новых парах</h2>
  <p>Qwen3 4B оценила каждую пару в обоих порядках при температуре 0. Мы оставили по одной паре на каждый запрос, который не встречался в исходной выборке. Смену выбора считаем по парам, согласие с людьми усредняем по двум порядкам.</p>
  <table aria-label="Сравнение инструкций на новых парах">
    <thead><tr><th>Инструкция</th><th>Смена при перестановке</th><th>Согласие с людьми по двум порядкам</th></tr></thead>
    <tbody>{"".join(lines)}
      <tr><th scope="row">Разница<small>По критериям минус прямой выбор</small></th>
        <td><span class="mobile">Смена выбора</span>{difference("flip")}</td>
        <td><span class="mobile">Согласие с людьми</span>{difference("balanced")}</td></tr>
    </tbody>
  </table>
  <p class="muted">Доверительные интервалы разницы рассчитаны парным бутстрэпом. Оба порядка одной пары учитываются вместе.</p>
</section>"""


def render(report: dict) -> str:
    """Keep row-level data, filesystem paths and runner configuration out of the HTML."""
    fields = ("label", "model", "provider", "strategy", "temperature", "common", "full")
    data = [{key: row[key] for key in fields} for row in report["conditions"]]
    payload = json.dumps(
        data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    html = PAGE.replace("__ROUTING__", routing_table(report))
    html = html.replace(
        "__CONFIRMATION__", confirmation_section(report.get("confirmation"))
    )
    lead = "Как часто модель согласна с большинством из четырёх человек? Сохранит ли она выбор после перестановки ответов?"
    if extra := report.get("confirmation"):
        direct, rubric = (extra[name]["swap"] for name in ("direct", "rubric"))
        lead = (
            f"На {extra['pairs']} новых вопросах Qwen3 4B менял выбор после перестановки "
            f"в <strong>{direct['flips']}</strong> случаях с короткой инструкцией и "
            f"в <strong>{rubric['flips']}</strong> с подробной. "
            '<a href="#confirmation">Сравнить с голосами людей</a>'
        )
    html = html.replace("__LEAD__", lead)
    return html.replace("__CONDITIONS__", payload.replace("<", r"\u003c"))


PAGE = r"""<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>К06 · Надёжность LLM-судей на AlpacaFarm</title>
<style>
:root {
  --ink:#211d2b; --muted:#645d72; --purple:#76199b; --light:#f5eefb;
  --edge:#e5dfeb; --teal:#077872; --orange:#b95424; --paper:#fff;
}
* {box-sizing:border-box}
body {margin:0; color:var(--ink); font:16px/1.48 Arial,sans-serif; background:var(--paper)}
main {max-width:1280px; margin:auto; padding:32px clamp(18px,4vw,60px)}
header {padding:0 0 24px; border-bottom:2px solid var(--ink)}
.line {display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:12px}
.brand {display:flex; align-items:center; gap:12px; color:var(--purple); font-weight:bold; letter-spacing:.06em}
.brand svg {width:40px; height:26px}
h1 {line-height:1.08; font-size:clamp(30px,4.2vw,55px); letter-spacing:-.04em; margin:21px 0 10px}
h2 {font-size:clamp(20px,2.1vw,27px); line-height:1.17; margin:23px 0 8px; letter-spacing:-.025em}
p {margin:0; max-width:860px}
header p {font-size:clamp(16px,1.5vw,19px); color:var(--muted)}
header p strong,header a {color:var(--purple)}
header a {text-underline-offset:3px}
small,.muted,footer {font-size:14px; color:var(--muted)}
button,select,input {font:inherit; color:inherit; cursor:pointer; accent-color:var(--purple)}
button {background:transparent; border:0; padding:0}
button:focus-visible,select:focus-visible,input:focus-visible {outline:3px solid #aa65ce; outline-offset:3px}
button:hover {color:var(--purple)}
.filters {display:flex; flex-wrap:wrap; align-items:flex-end; gap:14px; margin:20px 0 24px}
.filters label {display:grid; gap:5px; font-size:13px; font-weight:bold; color:var(--muted)}
select,#reset {border:1px solid #ccc3d6; border-radius:7px; height:39px; color:var(--ink);
  font-size:14px; background:white; padding:0 10px; min-width:106px; font-weight:normal}
#reset {color:var(--purple); border-color:transparent; font-weight:bold}
#reset:hover {background:var(--light)}
.controls {display:flex; flex-wrap:wrap; gap:8px 26px; border-bottom:1px solid var(--edge)}
.controls button {font-weight:bold; font-size:15px; padding:6px 0 10px; border-bottom:3px solid transparent;
  color:var(--muted)}
.controls button[aria-pressed=true],.controls button:hover {border-color:var(--purple); color:var(--purple)}
#intro {color:var(--muted); font-size:15px; max-width:980px}
.reading {margin:14px 0; font-size:14px; color:var(--muted)}
.reading label {display:flex; align-items:center; gap:6px}
input[type=checkbox] {width:16px; height:16px; margin:0}
table {width:100%; table-layout:fixed; border-collapse:collapse; font-variant-numeric:tabular-nums}
th,td {padding:13px 15px; text-align:left; vertical-align:middle; border-bottom:1px solid var(--edge)}
thead th {font-size:14px; line-height:1.3; background:var(--light); color:#412950}
thead button {text-align:left; font-weight:bold}
thead button::after {content:" ↕"; color:#877390}
th[aria-sort=ascending] button::after {content:" ↑"; color:var(--purple)}
th[aria-sort=descending] button::after {content:" ↓"; color:var(--purple)}
tbody tr:hover {background:#faf7fd}
tbody th {font-weight:bold; line-height:1.35; overflow-wrap:anywhere; font-size:15px}
tbody th small {display:block; font-size:13px; font-weight:normal; margin-top:3px}
.metric {display:flex; align-items:baseline; gap:7px; flex-wrap:wrap; justify-content:space-between}
.metric b {font-size:18px; letter-spacing:-.02em}
.metric small {font-size:13px; white-space:nowrap}
.track {height:7px; margin:5px 0 2px; background:#ece9f0; border-radius:2px}
.fill {height:100%; width:var(--fraction); background:var(--tone); border-radius:2px}
.ci {display:block; margin-top:6px; font-size:13px}
#message {padding:16px 0; font-size:14px; color:var(--muted); max-width:none}
#routing,#confirmation {border-top:2px solid var(--ink); margin:10px 0 25px; break-inside:avoid}
#routing p,#confirmation p {margin:8px 0 15px; max-width:1000px}
#routing td b {color:var(--teal)}
#confirmation tbody tr:last-child {color:var(--purple); background:#faf7fd}
details {border-top:1px solid var(--edge); padding:15px 0}
summary {font-weight:bold; color:var(--purple); cursor:pointer}
details p {margin:10px 0; color:var(--muted); font-size:15px}
footer {border-top:1px solid var(--edge); padding-top:14px; margin-top:12px}
.mobile,.print-only {display:none}
@media(max-width:850px) {
  th,td {padding:11px 8px}
  .filters {gap:10px}
  .controls {gap:6px 15px}
  .controls button {font-size:14px}
}
@media screen and (max-width:690px) {
  main {padding-top:18px}
  .filters,.controls {display:grid; grid-template-columns:repeat(2,minmax(0,1fr))}
  .controls {gap:5px 12px}
  .controls button {text-align:left; padding-bottom:6px}
  select,#reset {width:100%; min-width:0}
  #reset {justify-self:start; width:auto; padding:0; height:24px}
  table,tbody,tr,th,td {display:block}
  thead {display:none}
  tr {padding:12px 0; border-top:1px solid var(--edge)}
  tr th {background:var(--light); padding:8px 10px}
  th,td {border:none}
  td {padding:8px 6px 2px}
  .mobile {display:block; font-size:14px; color:var(--muted); margin-right:auto}
  .metric b {font-size:16px}
  .metric small {min-width:51px; text-align:right}
  .track {height:5px}
}
@media print {
  @page {size:A4 landscape; margin:12mm}
  main {padding:0}
  header {padding-bottom:10px}
  h1 {font-size:27px; margin:10px 0 5px}
  h2 {font-size:19px; margin:10px 0 6px}
  header p,#intro,.reading,small,tbody th small,.metric small,.ci {font-size:11px}
  tr {break-inside:avoid}
  th,td,tbody th,thead th,.metric b {font-size:12px; padding:5px}
  .metric b {padding:0}
  .filters,.controls,.reading label,details,thead button::after {display:none}
  .print-only {display:block; font-size:12px; margin-top:7px}
  .track,.fill {print-color-adjust:exact; -webkit-print-color-adjust:exact}
}
</style>
</head>
<body>
<main>
<header>
  <div class="line">
    <div class="brand">
      <svg viewBox="0 0 40 26" fill="none" stroke="currentColor" stroke-width="2.6"
           stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
        <path d="M2 5h6c11 0 12 16 24 16h5m-4-4 4 4-4 4"/>
        <path d="M2 21h6c11 0 12-16 24-16h5m-4-4 4 4-4 4" stroke="#ad82cb"/>
      </svg>
      K06 &nbsp;/&nbsp; AlpacaFarm
    </div>
    <span id="counts" class="muted"></span>
  </div>
  <h1>Как меняется выбор LLM-судьи</h1>
  <p>__LEAD__</p>
</header>
<noscript>Для просмотра интерактивного отчёта включите JavaScript в браузере.</noscript>
<section class="filters" aria-label="Отбор результатов">
  <label>Выборка<select id="sample">
    <option value="common">Первые 50 пар</option>
    <option value="full">Все 200 пар</option>
  </select></label>
  <label>Модель<select id="model"><option value="">Все модели</option></select></label>
  <label>Температура<select id="temp"><option value="">Все</option></select></label>
  <label>Инструкция<select id="method"><option value="">Обе инструкции</option></select></label>
  <button type="button" id="reset">Сбросить</button>
</section>
<nav class="controls" id="views" aria-label="Показатели"></nav>
<p class="print-only" id="printFilters"></p>
<h2 id="heading"></h2>
<p id="intro"></p>
<div class="line reading">
  <span id="status" role="status"></span>
  <label><input id="interval" type="checkbox">Показать доверительные интервалы Уилсона (95%)</label>
</div>
<table aria-labelledby="heading">
  <thead><tr id="columns"></tr></thead>
  <tbody id="results"></tbody>
</table>
<p id="message"></p>
__CONFIRMATION__
<section id="routing">
  <h2>Что дают второй судья и голосование моделей</h2>
  <p>Расчёт по журналам всех 200 пар при температуре 0 и прямом выборе. В первых четырёх строках принимаем выбор Qwen3 4B, если он совпал в обоих порядках. Иначе можно передать пару второму судье и применить то же правило к его ответам. При голосовании каждый судья, сохранивший выбор в обоих порядках, получает один голос. При равенстве голосов оставляем пару человеку.</p>
  <table aria-label="Передача спорных пар">
    <thead><tr><th>Вариант</th><th>Решено</th><th>Согласие с людьми</th><th>Без вердикта</th></tr></thead>
    <tbody>__ROUTING__</tbody>
  </table>
  <p class="muted">У разных вариантов остаются разные пары. Высокое согласие среди отобранных пар само по себе не доказывает улучшение на всей выборке.</p>
</section>
<details>
  <summary>Как проходила проверка</summary>
  <p><b>Данные.</b> В каждой паре два ответа на один запрос. Мы использовали пары с голосами 4 к 0 или 3 к 1. В выборку вошли первые 200 пар после сортировки по хешу запроса и двух текстов. Первые 50 входят в эти 200. Правило выбора более длинного ответа по числу слов совпало с большинством на 119 из 200 пар. Равную длину засчитывали как несовпадение.</p>
  <p><b>Инструкция.</b> При прямом выборе судья сразу сравнивает два ответа. В варианте с критериями мы просим сначала оценить каждый текст отдельно, проверить ошибки и выполнение задачи, затем сравнить полноту и ясность.</p>
  <p><b>Порядок.</b> Если судья выбрал первый текст и после перестановки снова указал на первую позицию, он выбрал другой текст. Именно такую смену мы считаем. При повторе исходный порядок сохраняется.</p>
  <p><b>Условия.</b> Seed задаёт начальное состояние генератора случайных чисел. В Ollama при температуре 0 все запросы используют seed 42. При 0,7 исходная оценка использует seed 42, повтор и перестановка используют seed 43. В основном сравнении при температуре 0,7 менялись одновременно порядок и seed. Чтобы проверить влияние порядка при одинаковом seed, сравниваем повтор с перестановкой. Для GigaChat seed не задавали. У локальных моделей формат ответа ограничен схемой JSON, у GigaChat он задан в инструкции.</p>
  <p><b>Интерпретация.</b> Интервалы Уилсона описывают неопределённость отдельной доли. Для вывода о различиях моделей нужно сравнивать их решения попарно на одних и тех же примерах. Большинство голосов отражает предпочтения людей и не гарантирует фактической верности ответа.</p>
</details>
<footer>AlpacaFarm_RL &nbsp;·&nbsp; Команда K06 &nbsp;·&nbsp; Проверка порядка по методике Shi и соавторов (2025), DOI 10.18653/v1/2025.ijcnlp-long.18</footer>
</main>
<script type="application/json" id="data">__CONDITIONS__</script>
<script>
"use strict";
const $ = id => document.getElementById(id);
const runs = JSON.parse($("data").textContent);
const methods = {direct:"Прямой выбор",rubric:"По критериям"};
const format = new Intl.NumberFormat("ru-RU",{maximumFractionDigits:1});
const pct = n => n == null ? "—" : format.format(100*n)+"%";
const esc = s => String(s).replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;").replaceAll('"',"&quot;");
const views = [
  {
    tab:"Обзор", title:"Согласие с людьми и устойчивость выбора",
    intro:"Согласие измеряем при исходном порядке ответов. Сменой выбора считаем случаи, когда судья выбрал другой текст. Чем реже меняется выбор, тем он устойчивее.",
    columns:["Согласие с людьми","Смена при перестановке","Смена при повторе"],
    values:({base:b,swap:s,repeat:r}) => [
      [b.matches,b.n,b.wilson_95,"purple"],[s.flips,s.n,s.flip_wilson_95,"orange"],[r.flips,r.n,r.flip_wilson_95,"teal"]]
  },{
    tab:"Отбор пар", title:"Сколько решений можно сохранить",
    intro:"Принимаем вердикт, только если в обоих порядках модель выбрала один и тот же текст. Покрытие показывает, какая доля пар получила вердикт. Согласие после отбора относится только к этим парам.",
    columns:["Согласие до отбора","Покрытие","Согласие после отбора"],
    values:({swap:s}) => [
      [s.base_matches,s.n,null,"purple"],[s.stable,s.total,null,"orange"],[s.stable_matches,s.stable,s.stable_wilson_95,"teal"]]
  },{
    tab:"Позиция ответа", title:"Какую позицию судья выбрал дважды",
    intro:"Если при перестановке судья сменил текст, он дважды указал на одну позицию. Доли по позициям считаем только среди таких пар. Если смен не было, доли не определены.",
    columns:["Смена при перестановке","Дважды первый","Дважды второй"],
    values:({swap:s}) => [
      [s.flips,s.n,s.flip_wilson_95,"orange"],[s.first_on_flip,s.flips,null,"purple"],[s.second_on_flip,s.flips,null,"teal"]]
  },{
    tab:"Голоса людей", title:"Когда судья чаще соглашается с большинством",
    intro:"Сравниваем исходные решения в двух группах. В первой все четыре человека поддержали один ответ, во второй один человек предпочёл другой ответ.",
    columns:["Все пары","Единогласие · 4 к 0","Большинство · 3 к 1"],
    values:({base:b,groups:g}) => [b,g["4:0"],g["3:1"]].map((x,i) =>
      [x.matches,x.n,x.wilson_95,["purple","teal","orange"][i]])
  },{
    tab:"Фиксированный seed", title:"Смена выбора при одинаковом seed",
    intro:"В основном сравнении при T = 0,7 менялись и порядок, и seed (42 → 43). В контрольном сравнении берём повтор и перестановку с одним seed 43. При T = 0 оба сравнения используют исходный порядок и перестановку с seed 42. Для GigaChat seed не задавали.",
    fixedSeed:true,
    columns:["Перестановка · основной тест","Перестановка · один seed","Повтор без перестановки"],
    values:({swap:s,matched_seed:m,repeat:r}) => [
      [s.flips,s.n,s.flip_wilson_95,"orange"],[m.flips,m.n,m.flip_wilson_95,"purple"],[r.flips,r.n,r.flip_wilson_95,"teal"]]
  },{
    tab:"Два порядка", title:"Как меняется согласие с людьми при перестановке",
    intro:"Сравниваем только пары с двумя распознанными решениями. В среднем по порядкам каждое из двух решений даёт половину веса пары. Интервалы Уилсона применимы к отдельным порядкам. Для среднего нужны парные интервалы.",
    columns:["Исходный порядок","Обратный порядок","Среднее по порядкам"],
    values:({swap:s}) => [
      [s.base_matches,s.n,null,"purple"],[s.matches,s.n,null,"teal"],[s.base_matches+s.matches,2*s.n,null,"orange",true]]
  }
];
let view = 0, order = 0, direction = 1;
const filters = ["sample","model","temp","method"];
const unique = key => [...new Set(runs.map(r=>r[key]))];
const method = k => methods[k] ?? k;
for (const name of unique("label").sort()) $("model").add(new Option(name,name));
for (const t of unique("temperature").sort((a,b)=>a-b)) $("temp").add(new Option(format.format(t),t));
for (const k of unique("strategy")) $("method").add(new Option(method(k),k));
$("counts").textContent = "Моделей — "+unique("model").length+"   ·   Режимов — "+runs.length;

function eligible(run, sample) {
  const d = run[sample], n = sample==="full" ? 200 : 50;
  return d && d.base.total===n && d.swap.total===n;
}
function defaults() {
  $("sample").value = runs.some(r=>eligible(r,"full")) ? "full" : "common";
  $("model").value = "";
  $("temp").value = "0";
  $("method").value = "direct";
}
$("sample").options[1].disabled = !runs.some(r=>eligible(r,"full"));
defaults();

// Derived proportions (e.g. slot share among reversals) use the same Wilson method.
function interval(k,n) {
  const p=k/n, z=1.959963984540054, den=1+z*z/n;
  const mid=(p+z*z/(2*n))/den, radius=z*Math.sqrt((p*(1-p)+z*z/(4*n))/n)/den;
  return [Math.max(0,mid-radius),Math.min(1,mid+radius)];
}
function metric([k,n,ci,tone,paired],label) {
  const p = n ? k/n : null;
  const range = n && !paired && $("interval").checked ? (ci || interval(k,n)) : null;
  return `<td><div class="metric"><span class="mobile">${label}</span>
    <b>${pct(p)}</b><small>${n ? k+" / "+n : "нет пар"}</small></div>
    <div class="track" aria-hidden="true"><div class="fill" style="--fraction:${100*p}%;--tone:var(--${tone})"></div></div>
    ${range ? '<small class="ci">'+range.map(pct).join(" – ")+'</small>' : ""}</td>`;
}
function rank(a,b) {
  const labelOrder = a.label.localeCompare(b.label,"ru") || a.strategy.localeCompare(b.strategy) ||
    a.temperature-b.temperature;
  if (!order) return direction*labelOrder;
  const [k,n] = a.metrics[order-1], [l,m] = b.metrics[order-1];
  if (!n || !m) return Number(!n)-Number(!m) || labelOrder;
  return direction*(k/n-l/m) || labelOrder;
}
function draw() {
  const spec = views[view];
  const [sample,model,temp,strategy] = filters.map(id=>$(id).value);
  const rows = runs.filter(r=>eligible(r,sample) && (!spec.fixedSeed || r[sample].matched_seed) &&
      (!model || r.label===model) &&
      (!temp || r.temperature===Number(temp)) && (!strategy || r.strategy===strategy))
    .map(r=>({...r,metrics:spec.values(r[sample])})).sort(rank);
  $("heading").textContent = spec.title;
  $("intro").textContent = spec.intro;
  $("status").textContent = "Режимов в таблице — "+rows.length+"   ·   Рядом с долей указано число случаев и размер выборки";
  $("printFilters").textContent = filters.map(id=>$(id).selectedOptions[0].text).join("   ·   ");
  $("columns").innerHTML = ["Модель и условия",...spec.columns].map((name,i)=>
    `<th scope="col" aria-sort="${i===order ? (direction===1 ? "ascending":"descending"):"none"}">
      <button type="button" data-sort="${i}">${name}</button></th>`).join("");
  $("results").innerHTML = rows.map(r=>`<tr>
    <th scope="row" title="${esc(r.model)}">${esc(r.label)}
      <small>T = ${format.format(r.temperature)} &nbsp;·&nbsp; ${esc(method(r.strategy))}</small></th>
    ${r.metrics.map((m,i)=>metric(m,spec.columns[i])).join("")}</tr>`).join("");
  const notes = ["При расчёте согласия и смены выбора учитываем только распознанные решения. Шкала полос — от 0 до 100%."];
  if ((view===0 || spec.fixedSeed) && sample==="full") notes.push("Число контрольных повторов указано в последнем столбце. При T = 0,7 в Ollama повтор расширен до 200 пар.");
  if ((view<3 || view===5) && rows.some(r=>r.provider==="ollama" && r.temperature===0.7)) {
    notes.push("При T = 0,7 в Ollama одновременно с порядком менялся seed. Контроль с одинаковым seed доступен на вкладке «Фиксированный seed».");
  }
  if (view===1) notes.push("До отбора учитываем пары с двумя распознанными решениями. В знаменателе покрытия остаются все пары, включая пропуски.");
  if (view===1 || view===2) notes.push("Знак «—» означает, что для расчёта доли нет наблюдений.");
  const empty = spec.fixedSeed ? "Для этих условий нет контроля с одинаковым seed. Выберите локальную модель или все модели." :
    "Для этих условий нет полного прогона. Измените выборку или сбросьте фильтры.";
  $("message").textContent = rows.length ? notes.join(" ") : empty;
}
for(const [i,spec] of views.entries()) {
  const tab = document.createElement("button");
  tab.textContent = spec.tab;
  tab.setAttribute("aria-pressed",i===0);
  tab.onclick = () => {
    view=i; order=0; direction=1;
    for (const b of $("views").children) b.setAttribute("aria-pressed",b===tab);
    draw();
  };
  $("views").append(tab);
}
$("columns").onclick = e => {
  const button = e.target.closest("button");
  if (!button) return;
  const i = Number(button.dataset.sort);
  direction = order===i ? -direction : (i ? -1 : 1);
  order=i;
  draw();
  $("columns").querySelector('[data-sort="'+i+'"]').focus({preventScroll:true});
};
for (const id of [...filters,"interval"]) $(id).onchange = draw;
$("reset").onclick = () => {
  defaults();
  $("interval").checked=false;
  $("views").firstElementChild.click();
};
draw();
</script>
</body>
</html>
"""
