// Cricket Brain - front end. Plain ES modules, no build step.
import { lineChart, divergingColor } from "/static/charts.js";

const view = document.getElementById("view");
const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();

// ---------------------------------------------------------------- helpers
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmt = (v, d = 0) => (v === null || v === undefined ? "–" : Number(v).toFixed(d));
const signed = (v, d = 1) => (v > 0 ? "+" : v < 0 ? "−" : "±") + Math.abs(v).toFixed(d);
const pct = (v) => `${Math.round(v)}%`;

async function api(path) {
  const r = await fetch("/api" + path);
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.detail || `Request failed (${r.status})`);
  return j;
}

const SHORT = {
  "Chennai Super Kings": "CSK", "Mumbai Indians": "MI", "Royal Challengers Bengaluru": "RCB", "Kolkata Knight Riders": "KKR",
  "Sunrisers Hyderabad": "SRH", "Rajasthan Royals": "RR", "Delhi Capitals": "DC", "Punjab Kings": "PBKS",
  "Gujarat Titans": "GT", "Lucknow Super Giants": "LSG", "Deccan Chargers": "DCH", "Gujarat Lions": "GL",
  "Rising Pune Supergiant": "RPS", "Pune Warriors": "PWI", "Kochi Tuskers Kerala": "KTK",
};
const short = (t) => SHORT[t] || t;

function evidenceMarks(level) {
  const n = { strong: 3, fair: 2, thin: 1 }[level] || 1;
  const label = { strong: "plenty of balls", fair: "a fair sample", thin: "few balls - treat with care" }[level];
  return `<span class="evidence" title="${esc(label)}">${"●".repeat(n)}${"○".repeat(3 - n)}<span>${esc(level)}</span></span>`;
}

let META = null;
async function meta() { return META || (META = await api("/meta")); }

function setTab(name) {
  document.querySelectorAll(".tabs a").forEach((a) => a.classList.toggle("active", a.dataset.tab === name));
}

function debounce(fn, ms = 250) { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; }

// ---------------------------------------------------------------- LIVE
const live = { innings: 2, runs: 120, wickets: 4, overs: "14.0", target: 190, venue: "Wankhede Stadium", plan: 3, side: "bat" };

async function renderLive() {
  setTab("live");
  const m = await meta();
  const venues = m.venues.map((v) => `<option ${v === live.venue ? "selected" : ""}>${esc(v)}</option>`).join("");
  view.innerHTML = `
    <h1>Where do we stand?</h1>
    <p class="lede">Put in the scoreboard. You'll get the chance of winning, what the next ball is worth,
       and what the next few overs need to look like.</p>

    <form class="scoreboard" id="sb" autocomplete="off" onsubmit="return false">
      <div class="field"><label>Innings</label>
        <div class="seg" role="group">
          <button type="button" data-inn="1" aria-pressed="${live.innings === 1}">Setting a total</button>
          <button type="button" data-inn="2" aria-pressed="${live.innings === 2}">Chasing</button>
        </div></div>
      <div class="field"><label>Score</label>
        <div class="inline"><input name="runs" inputmode="numeric" value="${live.runs}" aria-label="Runs">
        <span class="slash">/</span><input name="wickets" inputmode="numeric" value="${live.wickets}" aria-label="Wickets" style="width:44px"></div></div>
      <div class="field"><label>Overs</label><input name="overs" inputmode="decimal" value="${live.overs}"></div>
      <div class="field" id="tgt" ${live.innings === 1 ? "hidden" : ""}><label>Target</label><input name="target" inputmode="numeric" value="${live.target}"></div>
      <div class="field"><label>Ground</label><select name="venue"><option value="">Any ground (league par)</option>${venues}</select></div>
      <div class="field"><label>Reading as</label>
        <div class="seg" role="group">
          <button type="button" data-side="bat" aria-pressed="${live.side === "bat"}">Batting side</button>
          <button type="button" data-side="bowl" aria-pressed="${live.side === "bowl"}">Bowling side</button>
        </div></div>
      <p class="error" id="err"></p>
    </form>
    <div id="out"><p class="loading">Working it out…</p></div>`;

  const form = document.getElementById("sb");
  const update = debounce(loadLive, 250);
  form.addEventListener("input", (e) => {
    const t = e.target;
    if (t.name) live[t.name] = t.name === "venue" || t.name === "overs" ? t.value : Number(t.value);
    update();
  });
  form.querySelectorAll("[data-inn]").forEach((b) => b.addEventListener("click", () => {
    live.innings = Number(b.dataset.inn);
    form.querySelectorAll("[data-inn]").forEach((x) => x.setAttribute("aria-pressed", x === b));
    document.getElementById("tgt").hidden = live.innings === 1;
    loadLive();
  }));
  form.querySelectorAll("[data-side]").forEach((b) => b.addEventListener("click", () => {
    live.side = b.dataset.side;
    form.querySelectorAll("[data-side]").forEach((x) => x.setAttribute("aria-pressed", x === b));
    loadLive();
  }));
  loadLive();
}

async function loadLive() {
  const err = document.getElementById("err"), out = document.getElementById("out");
  if (!out) return;
  const q = new URLSearchParams({ innings: live.innings, runs: live.runs, wickets: live.wickets, overs: live.overs, plan_overs: live.plan });
  if (live.innings === 2) q.set("target", live.target);
  if (live.venue) q.set("venue", live.venue);
  let d;
  try { d = await api("/live?" + q); err.textContent = ""; }
  catch (e) { err.textContent = e.message; return; }

  const bowl = live.side === "bowl";
  const us = (p) => (bowl ? 100 - p : p);                 // the percentage from OUR dugout
  const ourName = bowl ? "bowling side" : (live.innings === 2 ? "chasing side" : "batting side");
  const p = us(d.win_pct);
  const mood = p >= 75 ? "Firmly in control." : p >= 58 ? "Ahead, but it can turn." : p > 42 ? "Anyone's game." :
               p > 25 ? "Behind - one good over changes it." : "Up against it.";

  const facts = live.innings === 2
    ? `<div><b>${d.runs_needed} off ${d.balls_left}</b>runs needed</div>
       <div><b>${fmt(d.rrr, 2)}</b>required rate</div><div><b>${fmt(d.crr, 2)}</b>current rate</div>
       <div><b>${fmt(d.venue_par)}</b>par first-innings score here</div>`
    : `<div><b>${fmt(d.projected)}</b>likely total vs this attack</div><div><b>${fmt(d.crr, 2)}</b>current rate</div>
       <div><b>${fmt(d.venue_par)}</b>par score here</div><div><b>${d.balls_left}</b>balls left</div>`;

  const names = { dot: "•", single: "1", four: "4", six: "6", wicket: "W" };
  const words = { dot: "dot ball", single: "single", four: "four", six: "six", wicket: "wicket" };
  const balls = d.next_ball.map((b) => {
    const ch = bowl ? -b.change : b.change;
    return `<div class="ball"><div class="o ${b.outcome === "wicket" ? "w" : ""}">${names[b.outcome]}</div>
      <div class="d ${ch > 0.05 ? "up" : ch < -0.05 ? "down" : ""}">${signed(ch)}</div>
      <div class="a">${words[b.outcome]} → ${pct(us(b.win_pct_after))}</div></div>`;
  }).join("");

  // Planner grid, coloured from the batting side's point of view (blue = batting side ahead)
  const levelCell = (row) => row.findIndex((v) => (bowl ? v < 50 : v >= 50));
  const rows = d.plan.grid.map((row, i) => {
    const lv = bowl ? row.length - 1 - [...row].reverse().findIndex((v) => v < 50) : levelCell(row);
    return `<tr><th class="row">${d.plan.wickets[i]} wkt${d.plan.wickets[i] === 1 ? "" : "s"}</th>` + row.map((v, j) => {
      const c = divergingColor(v);
      return `<td class="${j === lv ? "level" : ""}" style="background:${c.bg};color:${c.fg}">${Math.round(us(v))}</td>`;
    }).join("") + "</tr>";
  }).join("");
  const head = `<tr><th></th>${d.plan.runs.map((r) => `<th>${r}</th>`).join("")}</tr>`;

  const needs = d.plan_lines.map((l) => {
    if (l.runs === null) return `<li><span>If ${l.wickets} wicket${l.wickets === 1 ? "" : "s"} fall</span><b>out of reach</b></li>`;
    return bowl
      ? `<li><span>If we take ${l.wickets} wicket${l.wickets === 1 ? "" : "s"}, keep them under</span><b>${l.runs}</b></li>`
      : `<li><span>Lose ${l.wickets} wicket${l.wickets === 1 ? "" : "s"}, and we need</span><b>${l.runs}+</b></li>`;
  }).join("");

  document.getElementById("out").innerHTML = `
    <div class="grid cols-3-2">
      <section class="sheet">
        <header><h2>Right now</h2><p class="muted small">${esc(d.venue)}</p></header>
        <div class="verdict"><div class="big num">${Math.round(p)}<small>%</small></div>
          <p>chance for the ${ourName}. ${mood}</p></div>
        <div class="tug" aria-hidden="true"><span style="width:${d.win_pct}%"></span></div>
        <div class="tug-labels"><span>Batting side ${pct(d.win_pct)}</span><span>Bowling side ${pct(100 - d.win_pct)}</span></div>
        <div class="facts">${facts}</div>
      </section>
      <section class="sheet">
        <header><h2>The next ball</h2><p class="muted small">change in our chance</p></header>
        <div class="balls">${balls}</div>
        <p class="muted small" style="margin:14px 0 0">A wicket here is worth about
          ${Math.abs(d.next_ball.find((b) => b.outcome === "wicket").change / Math.max(0.1, Math.abs(d.next_ball.find((b) => b.outcome === "dot").change))).toFixed(0)} dot balls.</p>
      </section>
    </div>

    <section class="sheet section">
      <header><h2>The next ${d.plan.overs} over${d.plan.overs === 1 ? "" : "s"}</h2>
        <p class="small"><label class="muted">Plan for
          <select id="po">${[1, 2, 3, 4, 5, 6].map((n) => `<option ${n === live.plan ? "selected" : ""}>${n}</option>`).join("")}</select> overs</label></p></header>
      <div class="grid cols-2-3">
        <div><h3>${bowl ? "To stay ahead" : "To stay level or better"}</h3><ul class="needs">${needs}</ul></div>
        <div style="overflow-x:auto">
          <table class="plan-table" aria-label="Win chance by runs and wickets">
            <caption class="muted small" style="caption-side:bottom;text-align:left;padding-top:8px">
              Runs scored across the top, wickets lost down the side. Each square is our chance at the end of the period.
              Outlined square: the least ${bowl ? "we can allow" : "we can get away with"}.</caption>
            ${head}${rows}</table>
        </div>
      </div>
    </section>`;
  document.getElementById("po").addEventListener("change", (e) => { live.plan = Number(e.target.value); loadLive(); });
}

// ---------------------------------------------------------------- OPPOSITION
let BATTERS = null;
let since = 2024;

async function renderOpposition(name) {
  setTab("opposition");
  BATTERS = BATTERS || (await api("/batters"));
  const list = BATTERS.map((b) => `<option value="${esc(b.name)}">${esc(short(b.team))}</option>`).join("");
  const chips = BATTERS.slice(0, 14).map((b) => `<button data-n="${esc(b.name)}">${esc(b.name)}</button>`).join("");
  view.innerHTML = `
    <h1>${name ? esc(name) : "Opposition batters"}</h1>
    <p class="lede" id="lede">${name ? "" : "Pick a batter to see how he scores, how he gets out, and how to bowl to him."}</p>
    <div class="picker">
      <input id="who" list="bl" placeholder="Type a batter's name" value="${esc(name || "")}">
      <datalist id="bl">${list}</datalist>
      <select id="since" aria-label="Seasons">
        <option value="2024" ${since === 2024 ? "selected" : ""}>Last 3 seasons</option>
        <option value="2022" ${since === 2022 ? "selected" : ""}>Last 5 seasons</option>
        <option value="2008" ${since === 2008 ? "selected" : ""}>Whole career</option>
      </select>
    </div>
    ${name ? "" : `<div class="chips">${chips}</div>`}
    <div id="rep">${name ? '<p class="loading">Going through the scorebooks…</p>' : ""}</div>`;

  const go = (n) => { if (n) location.hash = "#/opposition/" + encodeURIComponent(n); };
  document.getElementById("who").addEventListener("change", (e) => go(e.target.value.trim()));
  document.getElementById("since").addEventListener("change", (e) => { since = Number(e.target.value); renderOpposition(name); });
  view.querySelectorAll(".chips button").forEach((b) => b.addEventListener("click", () => go(b.dataset.n)));
  if (!name) return;

  let r;
  try { r = await api(`/batter/${encodeURIComponent(name)}?since=${since}`); }
  catch (e) { document.getElementById("rep").innerHTML = `<p class="empty">${esc(e.message)}</p>`; return; }
  const t = r.total;
  document.getElementById("lede").innerHTML =
    `<span class="kicker">${esc(r.team)}${r.bat_hand ? " · " + esc(r.bat_hand) : ""} · ${esc(r.seasons)}</span><br>
     ${t.runs.toLocaleString()} runs off ${t.balls.toLocaleString()} balls in ${t.innings} innings.
     Strike rate <b>${fmt(t.sr)}</b> against a league ${fmt(t.league_sr)}${t.average ? `, average ${fmt(t.average, 1)}` : ""}.
     ${fmt(t.dot_pct)}% dot balls, ${fmt(t.boundary_pct)}% boundaries.`;

  const notes = r.plan.map((p) => `<li><p><span class="tag ${p.kind}">${p.kind === "attack" ? "Do" : p.kind === "avoid" ? "Don't" : "Note"}</span>${esc(p.text)}</p>${evidenceMarks(p.evidence)}</li>`).join("");

  // pace/spin x phase matrix (shaded by the bowler's edge: red = he struggles, blue = he dominates)
  const phases = ["Powerplay", "Middle", "Death"];
  const cell = (grp, ph) => r.grid.find((g) => g.bowl_group === grp && g.phase === ph);
  const mrow = (grp) => `<tr><th class="row">${grp === "pace" ? "Pace" : "Spin"}</th>` + phases.map((ph) => {
    const c = cell(grp, ph);
    if (!c || c.balls < 6) return `<td class="muted">–</td>`;
    const tone = divergingColor(50 - Math.max(-6, Math.min(6, c.bowler_edge)) * 7 * (c.balls < 30 ? 0.4 : 1));
    return `<td style="background:${tone.bg};color:${tone.fg}"><b>${fmt(c.sr)}</b>
      <span>${c.balls} balls · ${c.outs ? `out every ${fmt(c.balls_per_out)}` : "not out"}</span></td>`;
  }).join("") + "</tr>";

  const maxSr = Math.max(250, ...r.by_type.map((x) => x.sr || 0));
  const types = r.by_type.filter((x) => x.balls >= 10 && !x.bowl_type.includes("unknown")).sort((a, b) => b.balls - a.balls).map((x) => `
    <div class="bar-row"><div class="lbl">${esc(x.bowl_type)}<div class="muted small">${x.balls} balls · ${x.outs} out</div></div>
      <div class="track"><div class="fill" style="width:${(x.sr / maxSr) * 100}%"></div><div class="tick" style="left:${(x.lg_sr / maxSr) * 100}%" title="league ${fmt(x.lg_sr)}"></div></div>
      <div class="val">${fmt(x.sr)}</div></div>`).join("");

  const modes = r.dismissal_modes.map((x) => `
    <div class="bar-row"><div class="lbl">${esc(x.mode)}<div class="muted small">${x.n} time${x.n === 1 ? "" : "s"}</div></div>
      <div class="track"><div class="fill" style="width:${x.pct}%"></div><div class="tick" style="left:${x.league_pct}%"></div></div>
      <div class="val">${fmt(x.pct)}%</div></div>`).join("");

  const s = r.start;
  const bowlers = r.bowlers.map((b) => `<tr><td>${esc(b.bowler)}<div class="muted small">${esc(b.bowl_type || "")}</div></td>
    <td class="r">${b.balls}</td><td class="r">${b.runs}</td><td class="r">${fmt(b.sr)}</td><td class="r">${b.outs}</td></tr>`).join("");

  document.getElementById("rep").innerHTML = `
    <section class="sheet"><header><h2>How to bowl to him</h2><p class="muted small">●●● strong evidence · ○ means fewer balls behind it</p></header>
      <ol class="notes">${notes}</ol></section>

    <div class="grid cols-2 section">
      <section class="sheet"><header><h2>Pace and spin, phase by phase</h2></header>
        <table class="matrix"><tr><th></th>${phases.map((p) => `<th>${p}</th>`).join("")}</tr>${mrow("pace")}${mrow("spin")}</table>
        <p class="muted small" style="margin:12px 0 0">Big number = his strike rate. Red: he does worse than an average batter would. Blue: he does better.</p>
      </section>
      <section class="sheet"><header><h2>Start of the innings</h2></header>
        <div class="facts" style="border:0;margin:0;padding:0">
          <div><b>${fmt(s.sr_first10)}</b>strike rate, first 10 balls<br><span class="small">league ${fmt(s.league_sr_first10)}</span></div>
          <div><b>${fmt(s.sr_after10)}</b>strike rate once set</div>
          <div><b>${fmt(s.out_within_10_pct)}%</b>of his dismissals inside 10 balls<br><span class="small">league ${fmt(s.league_out_within_10_pct)}%</span></div>
        </div>
      </section>
    </div>

    <div class="grid cols-2 section">
      <section class="sheet"><header><h2>Against each type of bowler</h2><p class="muted small"><span style="color:var(--bowl)">|</span> league strike rate</p></header>${types}</section>
      <section class="sheet"><header><h2>How he gets out</h2><p class="muted small"><span style="color:var(--bowl)">|</span> league share</p></header>${modes}</section>
    </div>

    <section class="sheet section"><header><h2>Bowlers he has faced most often</h2><p class="muted small">12+ balls, most dismissals first</p></header>
      ${r.bowlers.length ? `<table class="ledger"><tr><th>Bowler</th><th class="r">Balls</th><th class="r">Runs</th><th class="r">SR</th><th class="r">Out</th></tr>${bowlers}</table>` : '<p class="empty">Not enough balls against any one bowler.</p>'}
    </section>`;
}

// ---------------------------------------------------------------- GROUNDS
let ground = "M Chinnaswamy Stadium";
async function renderGrounds(v) {
  setTab("grounds");
  if (v) ground = v;
  const m = await meta();
  view.innerHTML = `
    <h1>What total is enough here?</h1>
    <p class="lede" id="gl">…</p>
    <div class="picker"><select id="gv">${m.venues.map((x) => `<option ${x === ground ? "selected" : ""}>${esc(x)}</option>`).join("")}</select></div>
    <section class="sheet"><header><h2>Chance of defending each total</h2><p class="muted small">finishing six wickets down</p></header>
      <div id="gc"></div></section>`;
  document.getElementById("gv").addEventListener("change", (e) => { location.hash = "#/grounds/" + encodeURIComponent(e.target.value); });
  const d = await api("/venue?venue=" + encodeURIComponent(ground));
  document.getElementById("gl").innerHTML =
    `Par at <b>${esc(d.venue)}</b> is about <b>${fmt(d.venue_par)}</b> right now (league ${fmt(d.league_par)}).
     Set <b>${d.par50 ?? "–"}</b> and you win about half the time; <b>${d.safe70 ?? "–"}</b> makes it seven in ten;
     <b>${d.safe85 ?? "–"}</b> is close to safe.`;
  const pts = d.table.map((r) => ({ x: r.total, y: r.defend_win_pct }));
  lineChart(document.getElementById("gc"), {
    width: 1000, height: 360, x: [130, 270], y: [0, 100], label: "Chance of defending by total",
    xTicks: [140, 160, 180, 200, 220, 240, 260].map((v) => ({ v, label: v })),
    yTicks: [0, 25, 50, 75, 100].map((v) => ({ v, label: v + "%" })),
    refs: [{ y: 50, label: "evens" }, { y: 70, label: "7 in 10" }],
    lines: [{ points: pts, color: css("--bat"), width: 2.4 }],
    tooltip: (q) => `Set <b>${q.x}</b>: win ${pct(q.y)}`,
  });
}

// ---------------------------------------------------------------- MATCHES
let season = null;
async function renderMatches() {
  setTab("matches");
  const m = await meta();
  season = season || m.seasons[0];
  view.innerHTML = `<h1>Match reviews</h1>
    <p class="lede">Every match, ball by ball: how the chance of winning moved, and which moments decided it.</p>
    <div class="picker"><select id="ss">${m.seasons.map((s) => `<option ${s === season ? "selected" : ""}>${s}</option>`).join("")}</select></div>
    <section class="sheet" id="ml"><p class="loading">Fetching the season…</p></section>`;
  document.getElementById("ss").addEventListener("change", (e) => { season = Number(e.target.value); renderMatches(); });
  const d = await api("/matches?season=" + season);
  const rows = d.matches.map((x) => `<tr class="click" data-id="${esc(x.id)}">
    <td class="muted">${esc(x.date)}</td>
    <td><span class="${x.winner === x.team1 ? "win" : ""}">${esc(short(x.team1))}</span> v <span class="${x.winner === x.team2 ? "win" : ""}">${esc(short(x.team2))}</span>
      ${x.stage ? `<span class="muted small"> · ${esc(x.stage)}</span>` : ""}</td>
    <td class="muted">${esc(x.venue)}</td>
    <td>${x.winner ? `${esc(short(x.winner))} won ${esc(x.margin)}` : esc(x.result)}</td></tr>`).join("");
  document.getElementById("ml").innerHTML = `<table class="ledger"><tr><th>Date</th><th>Match</th><th>Ground</th><th>Result</th></tr>${rows}</table>`;
  view.querySelectorAll("tr[data-id]").forEach((tr) => tr.addEventListener("click", () => { location.hash = "#/match/" + tr.dataset.id; }));
}

function lowPoint(wl) {
  if (!wl) return "";
  const where = `${wl.inn === 1 ? "first" : "second"} innings, over ${esc(wl.over)}`;
  if (wl.pct >= 45) return "They were never really behind.";
  if (wl.pct < 25) return `A comeback: they were down to <b>${pct(wl.pct)}</b> (${where}).`;
  return `Their lowest point was <b>${pct(wl.pct)}</b> (${where}).`;
}

async function renderMatch(id) {
  setTab("matches");
  view.innerHTML = `<p class="loading">Replaying the match…</p>`;
  const d = await api("/match/" + encodeURIComponent(id));
  const t1 = short(d.team1), t2 = short(d.team2);
  const wl = d.winner_low;
  view.innerHTML = `
    <p class="kicker" style="margin-top:28px"><a href="#/matches">← All matches</a> · ${esc(d.venue)} · ${esc(d.date)}</p>
    <h1>${esc(t1)} ${esc(d.totals[1] || "")} &nbsp;·&nbsp; ${esc(t2)} ${esc(d.totals[2] || "")}</h1>
    <p class="lede">${d.winner ? `${esc(d.winner)} won.` : "No result."} ${lowPoint(wl)}</p>
    <section class="sheet"><header><h2>${esc(t1)}'s chance of winning, ball by ball</h2><p class="muted small">hover for the score at any ball</p></header>
      <div id="wc"></div>
      <div class="legend"><span><i style="background:var(--bat)"></i>${esc(t1)} chance</span><span><i class="dot" style="background:var(--wicket)"></i>wicket</span>
        <span class="muted">above the line: ${esc(t1)} ahead · below: ${esc(t2)} ahead</span></div>
    </section>
    <section class="sheet section"><header><h2>Where it turned</h2><p class="muted small">biggest single-ball swings</p></header>
      <ul class="turns">${d.turning.map((t) => `<li><span class="at">${t.inn === 1 ? "1st" : "2nd"} ${esc(t.at)}</span>
        <span>${esc(t.what)}</span><span class="sw" style="color:${t.for === d.team1 ? "var(--bat)" : "var(--bowl)"}">${signed(Math.abs(t.swing), 0)}% ${esc(short(t.for))}</span></li>`).join("")}</ul>
    </section>`;
  const pts = d.points.map((p) => ({ ...p, y: p.p }));
  lineChart(document.getElementById("wc"), {
    width: 1100, height: 400, x: [0, 40], y: [0, 100], splitAt: 50, label: "Win probability",
    xTicks: [0, 5, 10, 15, 20, 25, 30, 35, 40].map((v) => ({ v, label: v <= 20 ? v : v - 20 })),
    yTicks: [0, 25, 50, 75, 100].map((v) => ({ v, label: v + "%" })),
    refs: [{ y: 50 }, { x: 20, label: `${t2} batting` }, { x: 0.01, label: `${t1} batting` }],
    lines: [{ points: pts, color: css("--bat"), width: 2.2 }],
    dots: pts.filter((p) => p.wicket).map((p) => ({ x: p.x, y: p.y })),
    tooltip: (q) => `${q.inn === 1 ? t1 : t2} ${esc(q.score)} · over ${q.over < 0 ? 0 : q.over}.${q.ball}<br>${esc(q.label)}<br><b>${t1} ${pct(q.y)}</b> · ${t2} ${pct(100 - q.y)}`,
  });
}

// ---------------------------------------------------------------- HOW SURE ARE WE?
async function renderNumbers() {
  setTab("numbers");
  const d = await api("/model");
  const o = d.overall.final_model, b = d.overall.baseline_logreg;
  const phase = d.innings[2].test_final_by_phase;
  view.innerHTML = `
    <h1>How sure are we?</h1>
    <p class="lede">The numbers were learnt from IPL seasons up to ${esc(d.split.train.replace("<= ", ""))}, fine-tuned on ${d.split.val},
      and then tested once on the ${d.split.test} season, which they had never seen. These are the results of that test.</p>
    <div class="grid cols-2">
      <section class="sheet"><header><h2>When we say 70%, does it happen 70% of the time?</h2></header>
        <div id="cal"></div>
        <div class="legend"><span><i style="background:var(--bat)"></i>our calls</span><span><i style="background:var(--rule-strong)"></i>perfect</span></div>
      </section>
      <section class="sheet"><header><h2>Test season scorecard</h2></header>
        <table class="ledger">
          <tr><th></th><th class="r">Simple rule</th><th class="r">Cricket Brain</th></tr>
          <tr><td>Picks the eventual winner (every ball)</td><td class="r">${pct(b.accuracy * 100)}</td><td class="r"><b>${pct(o.accuracy * 100)}</b></td></tr>
          <tr><td>Brier score <span class="muted small">(lower is better)</span></td><td class="r">${fmt(b.brier, 3)}</td><td class="r"><b>${fmt(o.brier, 3)}</b></td></tr>
          <tr><td>Log-loss <span class="muted small">(lower is better)</span></td><td class="r">${fmt(b.log_loss, 3)}</td><td class="r"><b>${fmt(o.log_loss, 3)}</b></td></tr>
        </table>
        <h3 style="margin-top:22px">In a chase</h3>
        <table class="ledger">${Object.entries(phase).map(([k, v]) => `<tr><td>${esc(k)}</td><td class="r">${pct(v.accuracy * 100)} right</td></tr>`).join("")}</table>
        <p class="muted small" style="margin-top:14px">"Simple rule" uses only runs, wickets and balls left. Before a ball is bowled we can't call
          a match any better than a coin toss - we say so rather than pretend.</p>
      </section>
    </div>`;
  const cal = d.calibration.predicted.map((p, i) => ({ x: p * 100, y: d.calibration.actual[i] * 100, n: d.calibration.n[i] }));
  lineChart(document.getElementById("cal"), {
    width: 560, height: 420, x: [0, 100], y: [0, 100], label: "Calibration",
    xTicks: [0, 25, 50, 75, 100].map((v) => ({ v, label: v + "%" })), yTicks: [0, 25, 50, 75, 100].map((v) => ({ v, label: v + "%" })),
    lines: [{ points: [{ x: 0, y: 0 }, { x: 100, y: 100 }], color: css("--rule-strong"), width: 1.5, dash: "5 5" },
            { points: cal, color: css("--bat"), width: 2.4 }],
    dots: cal.map((c) => ({ x: c.x, y: c.y, color: css("--bat"), r: 5 })),
    hoverLine: 1, tooltip: (q) => `We said <b>${pct(q.x)}</b> · it happened <b>${pct(q.y)}</b><br>${(q.n || 0).toLocaleString()} balls`,
  });
}

// ---------------------------------------------------------------- router
async function route() {
  const [, page, arg] = (location.hash || "#/live").split("/");
  const a = arg ? decodeURIComponent(arg) : undefined;
  try {
    if (page === "opposition") await renderOpposition(a);
    else if (page === "grounds") await renderGrounds(a);
    else if (page === "matches") await renderMatches();
    else if (page === "match") await renderMatch(a);
    else if (page === "numbers") await renderNumbers();
    else await renderLive();
  } catch (e) {
    view.innerHTML = `<h1>Something went wrong</h1><p class="lede">${esc(e.message)}</p>`;
  }
  view.focus({ preventScroll: true });
}
window.addEventListener("hashchange", route);
route();
