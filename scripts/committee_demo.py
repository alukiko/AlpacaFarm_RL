"""Build the offline K06 committee explorer from aggregated, aligned votes."""

import csv
import json
from html import escape
from pathlib import Path

FOLDER = Path(__file__).resolve().parents[1] / "results/committee"


def assemble(folder=FOLDER):
    report = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    models = report["models"]
    if len(models) != 13 or next(iter(models)) != "ultra":
        raise ValueError("Expected Ultra followed by twelve judges")
    pairs = []
    with (folder / "trace.csv").open(encoding="utf-8-sig", newline="") as stream:
        for i, row in enumerate(csv.DictReader(stream), 1):
            votes = [int(row[name]) for name in models]
            human = int(row["human"])
            if (
                int(row["id"]) != i
                or human not in (1, 2)
                or not set(votes) <= {-1, 0, 1}
                or row["group"] not in ("3:1", "4:0")
            ):
                raise ValueError(f"Bad ID, reference or vote on pair {i}")
            pairs.append([human, row["group"], votes])
    if len(pairs) != 200:
        raise ValueError("The illustration uses the original 200-pair panel")

    methods = report["methods"]
    stats = [methods["ultra_stable"]] + [methods[f"cascade_{k}"] for k in range(1, 13)]
    for k, expected in enumerate(stats):
        decided = correct = 0
        for human, _, votes in pairs:
            lead = sum(votes[1:])
            choice = votes[0] or (lead if k and abs(lead) >= k else 0)
            decided += bool(choice)
            correct += bool(choice) and (1 if choice > 0 else 2) == human
        if [decided, correct, decided - correct, 200 - decided] != [
            expected[name] for name in ("accepted", "correct", "errors", "review")
        ]:
            raise ValueError(f"Votes and summary disagree for threshold {k}")
    payload = {
        "models": [escape(name) for name in models.values()],
        "pairs": pairs,
        "stats": stats,
    }
    return HTML.replace(
        "JSON_DATA", json.dumps(payload, ensure_ascii=False).replace("<", "\\u003c")
    )


HTML = """<!doctype html>
<html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>К06 · Когда нужна проверка человека?</title>
<style>
*{box-sizing:border-box}body{--ink:#172346;--accent:#5a35d6;--muted:#52607a;--line:#dce1ed;
margin:0;color:var(--ink);font:15px/1.35 "Segoe UI",Arial,sans-serif;background:#f6f7fc;font-variant-numeric:tabular-nums}
main{width:min(1240px,96%);margin:18px auto}h1,h2,p{margin:0}h1{font-size:clamp(25px,2.4vw,36px);letter-spacing:-.7px}h2{font-size:20px}
header,.row,.legend,.vote,.tabs,.hero{display:flex;align-items:center;justify-content:space-between;gap:8px}
header{margin-bottom:14px;flex-wrap:wrap}header p{font-size:14px;color:var(--muted)}
.brand{font-size:14px;color:var(--accent);font-weight:750;letter-spacing:1px}small,.hint{font-size:13px;color:var(--muted)}
section{background:white;border:1px solid var(--line);border-radius:16px;padding:18px;min-width:0}
.top,.bottom{display:grid;gap:14px;margin-bottom:14px}.top{grid-template-columns:32fr 68fr}.bottom{grid-template-columns:56fr 44fr}
.control{background:linear-gradient(112deg,#452ba6,#6538d9);color:white;border:none;display:grid;align-content:space-between;gap:5px}
.control label{font-size:18px;font-weight:600}.control p{font-size:14px}.control output{font-size:36px;font-weight:750;line-height:1}
input{display:block;width:100%;margin:12px 0 2px;accent-color:white;cursor:pointer}.control .row:last-child{font-size:13px}
table{width:100%;border-collapse:collapse;text-align:right}th{font-size:13px;font-weight:500;color:var(--muted)}
th:first-child,td:first-child{text-align:left}td{font-size:clamp(19px,2vw,29px);font-weight:700;line-height:1.55}
td:first-child{font-size:16px}tbody tr+tr{color:var(--accent);border-top:1px solid var(--line)}
#delta{font-size:15px;font-weight:600;margin:6px 0 3px}#quality{font-size:13px;color:var(--muted)}
.legend,.tabs{justify-content:flex-start;flex-wrap:wrap;gap:6px 13px}.legend{margin:8px 0 12px;font-size:13px}
.legend span:before{content:"";display:inline-block;width:12px;height:12px;margin-right:5px;vertical-align:-1px;border-radius:3px;background:var(--bg)}
.ok{--bg:#dee6ff;color:#27417c}.plus{--bg:#6343d4;color:white}.miss{--bg:#ffddd7;color:#932d22}
.review{--bg:repeating-linear-gradient(130deg,#f3f5f8 0 5px,#e3e7ed 5px 7px);color:#38455e}
.legend span{color:var(--muted)}button{cursor:pointer;font:inherit;border:0;color:inherit}
#grid{display:grid;grid-template-columns:repeat(20,1fr);gap:4px}#grid button{font-size:12px;font-weight:600;padding:0;
background:var(--bg);height:clamp(23px,3.55vh,34px);border-radius:5px}
button:hover,#grid [aria-pressed=true],:focus-visible{outline:2px solid #18204e;outline-offset:1px;z-index:1}
.tabs{margin-top:14px;gap:6px}.tabs button,#reset{background:#f0edff;color:#4e2eb7;border-radius:7px;padding:6px 9px;font-size:13px;font-weight:600}
#outcome{font-size:14px;font-weight:650;padding:4px 9px;border-radius:6px;background:var(--bg)}
#story{font-size:14px;margin-top:8px}#path{margin:10px 0;padding:10px 12px;background:#f5f6fb;border-radius:9px;font-size:14px}
#path p+p{margin-top:4px}#votes{display:grid;grid-template-columns:1fr 1fr;gap:0 20px;grid-template-rows:repeat(7,auto);grid-auto-flow:column;margin:6px 0}
.vote{font-size:13px;border-bottom:1px solid #edf0f7;padding:4px 0}.vote b{min-width:28px;text-align:center;border-radius:5px;background:#eeeaff;color:#553ac7}
.vote b.off{background:#f4f5f8;color:#606a7c}footer{color:var(--muted);font-size:13px;text-align:center}
@media(max-width:980px){.top,.bottom{grid-template-columns:1fr}#grid button{height:30px}.control{gap:9px}}
@media(max-width:660px){main{width:96%}section{padding:12px}#grid{grid-template-columns:repeat(10,1fr)}th,td:first-child{font-size:11px}
td{font-size:16px}#votes{display:flex;flex-direction:column}.bottom section:last-child{order:-1}h2{font-size:17px}.hero{flex-wrap:wrap}}
</style>
<main><header><div><div class="brand">ИТМО　/　К06　·　ALPACAFARM</div><h1>Когда нужна проверка человека?</h1></div>
<p>Симуляция по журналам эксперимента<br>200 пар ответов · 13 моделей · два порядка</p></header>
<div class="top"><section class="control"><div class="row"><label for="k">Минимальный перевес</label><output id="level" for="k">3</output></div>
<p>Если Ultra выбрала один текст в обоих порядках, принимаем его. Иначе считаем разницу голосов остальных 12 моделей. Ниже порога решает человек.</p>
<div><input id="k" type="range" min="1" max="12" value="3" step="1"><div class="row"><span>1 · Больше автоматики</span><span>12 · Строже отбор</span></div></div></section>
<section aria-live="polite"><table><thead><tr><th>Правило</th><th>Принято</th><th>Совпало</th><th>Разошлось</th><th>Вручную</th><th>Согласие</th></tr></thead>
<tbody id="totals"></tbody></table><p id="delta"></p><p id="quality"></p></section></div>
<div class="bottom"><section><div class="row"><h2>Выберите пару</h2><button id="reset">Вернуть порог 3</button></div>
<div class="legend"><span class="ok">Совпала Ultra</span><span class="plus">Совпал комитет</span><span class="miss">Расхождение</span><span class="review">Вручную</span></div>
<div id="grid" role="group" aria-label="Решения по 200 парам"></div>
<div class="tabs"><button data-pair="63">№ 63 · Игровой канал</button><button data-pair="68">№ 68 · Матрицы</button><button data-pair="189">№ 189 · Налог</button></div></section>
<section id="detail"><div class="hero"><h2 id="number"></h2><b id="outcome"></b></div>
<p id="story"></p><div id="path" aria-live="polite"></div><div class="row"><strong>Голоса моделей</strong><small>Номер исходного текста</small></div>
<div id="votes"></div><p class="hint">Прочерк означает смену текста или пропуск. Учитываем только выбор, который сохранился после перестановки.</p></section></div>
<footer>Согласие считаем среди принятых пар. Расхождение с большинством людей не всегда означает фактическую ошибку.</footer></main>
<script>
const {models,pairs,stats}=JSON_DATA;
const el=id=>document.getElementById(id), slider=el('k'), grid=el('grid');
const percent=x=>(100*x).toFixed(1).replace('.',',')+'%';
const stories={63:'Игровой канал. Все 13 моделей выбрали первый текст с общими советами, трое из четырёх людей предпочли второй.',
68:'Транспонирование произведения меняет порядок матриц. Первый текст верен, хотя трое из четырёх людей выбрали второй.',
189:'Цена с налогом 8% равна $50 × 1,08 = $54. Ultra дважды выбрала первую позицию и тем самым сменила текст с $56 на $54.'};
let selected=189;
const labels={ok:'Совпала Ultra',plus:'Совпал комитет',miss:'Расхождение с людьми',review:'Проверка человеком'};
function decide([human,group,v],k){
 const a=v.slice(1).filter(x=>x===1).length,b=v.slice(1).filter(x=>x===-1).length,d=Math.abs(a-b);
 const score=v[0]||(d>=k?a-b:0), pick=score>0?1:score<0?2:0;
 const kind=!pick?'review':pick!==human?'miss':v[0]?'ok':'plus';
 return {a,b,d,pick,kind};
}
function select(i){selected=i;render();if(window.innerWidth<=980)el('detail').scrollIntoView({block:'nearest'})}
pairs.forEach((_,i)=>{const cell=document.createElement('button');cell.textContent=i+1;cell.onclick=()=>select(i+1);grid.append(cell)});
document.querySelectorAll('[data-pair]').forEach(btn=>btn.onclick=()=>select(+btn.dataset.pair));
el('reset').onclick=()=>{slider.value=3;render()};slider.oninput=render;
function render(){
 const k=+slider.value,base=stats[0],s=stats[k];el('level').value=k;
 el('totals').innerHTML=[base,s].map((r,i)=>'<tr><td>'+(i?'Ultra + комитет':'Только Ultra')+'</td>'+
 [r.accepted,r.correct,r.errors,r.review,percent(1-r.error)].map(n=>'<td>'+n+'</td>').join('')+'</tr>').join('');
 el('delta').textContent='Комитет снял с ручной проверки '+(base.review-s.review)+' из '+base.review+' пар. Совпадений добавилось '+(s.correct-base.correct)+', расхождений '+(s.errors-base.errors)+'.';
 el('quality').textContent='Доля расхождений среди принятых — '+percent(s.error)+' (95% ДИ Уилсона '+s.wilson95.map(percent).join('–')+').';
 pairs.forEach((pair,i)=>{const cell=grid.children[i],{kind}=decide(pair,k);
 cell.className=kind;cell.setAttribute('aria-pressed',String(i===selected-1));
 cell.title='Пара № '+(i+1)+' · '+labels[kind];cell.setAttribute('aria-label',cell.title)});
 const pair=pairs[selected-1],[human,group,v]=pair,{a,b,d,pick,kind}=decide(pair,k);
 el('number').textContent='Пара № '+selected;el('outcome').className=kind;el('outcome').textContent=labels[kind];
 el('story').textContent=stories[selected]||'Посмотрите, какие модели сохранили выбор после перестановки.';
 const route=v[0]?'Ultra сохранила выбор. Голоса остальных не влияют на решение.':
 'Ultra сменила текст. За первый — '+a+', за второй — '+b+'. Перевес '+d+(d>=k?' ≥ ':' < ')+k+'.';
 el('path').innerHTML='<p><b>Люди ('+group+') — текст '+human+'　·　'+(pick?'Выбран текст '+pick:'Решает человек')+'</b></p><p>'+route+'</p>';
 el('votes').innerHTML=models.map((name,i)=>'<div class="vote"><span>'+name.replace(/^gpt-(.+)-(.+)$/,(_,n,m)=>'GPT-'+n+' '+m[0].toUpperCase()+m.slice(1))+
 '</span><b class="'+(v[i]?'':'off')+'">'+(v[i]===1?'1':v[i]===-1?'2':'—')+'</b></div>').join('');
}
render();
</script></html>"""


if __name__ == "__main__":
    target = FOLDER / "demo.html"
    target.write_text(assemble(), encoding="utf-8", newline="\n")
    print(target.relative_to(FOLDER.parent.parent))
