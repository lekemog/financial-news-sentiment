const $ = (id) => document.getElementById(id);
const C = { ink: "#15171C", soft: "#5B616B", bull: "#2459A6", bear: "#C23B22", flat: "#8B929C", rule: "#DADDE3" };
const PAGE = 25;
const state = { data: null, filter: "all", day: null, shown: PAGE };
let tape;

Chart.defaults.font.family = "Public Sans, system-ui, sans-serif";
Chart.defaults.color = C.soft;

const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const sign = (x, d = 2) => (x > 0 ? "+" : "") + x.toFixed(d);
const pctFmt = (x, d = 1) => (x > 0 ? "+" : "") + (x * 100).toFixed(d) + "%";
const colorFor = (s) => (s >= 0.05 ? C.bull : s <= -0.05 ? C.bear : C.flat);
const dayLabel = (iso) => new Date(iso + "T12:00:00").toLocaleDateString("en-IE", { day: "numeric", month: "short" });

async function getJSON(url, opts) {
  const r = await fetch(url, opts);
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(typeof body.detail === "string" ? body.detail : "The request failed. Check the ticker and try again.");
  return body;
}

async function run() {
  const t = $("ticker").value.trim().toUpperCase();
  if (!t) { $("ticker").focus(); return; }
  history.replaceState(null, "", `?t=${encodeURIComponent(t)}`);
  document.querySelector(".page").classList.add("loading");
  $("company").textContent = t;
  $("verdict").textContent = "Reading the latest headlines…";
  try {
    const d = await getJSON(`/api/analyse?ticker=${encodeURIComponent(t)}&days=${$("days").value}&model=${$("model").value}`);
    state.data = d; state.day = null; state.shown = PAGE;
    render();
  } catch (e) {
    $("verdict").textContent = e.message;
    $("counts").innerHTML = "";
  } finally {
    document.querySelector(".page").classList.remove("loading");
  }
}

function render() {
  const d = state.data, s = d.summary;
  $("company").textContent = d.company === d.ticker ? d.ticker : `${d.company} (${d.ticker})`;
  if (!s.count) {
    $("verdict").textContent = `No headlines mentioning ${d.ticker} in the last ${d.days} days. Try a longer look-back or check the ticker.`;
  } else {
    const lean = s.mean >= 0.05 ? "leans positive" : s.mean <= -0.05 ? "leans negative" : "is broadly neutral";
    let trend = "";
    if (s.trend != null && Math.abs(s.trend) >= 0.05) trend = ` The past week is ${s.trend > 0 ? "more upbeat" : "gloomier"} than the weeks before (${sign(s.trend)}).`;
    $("verdict").innerHTML = `Coverage over the last ${d.days} days <strong>${lean}</strong>, averaging ${sign(s.mean)} on a −1 to +1 scale.${trend}`;
  }
  $("counts").innerHTML = s.count ? `<li><b>${s.count}</b> headlines</li><li class="pos"><b>${s.positive}</b> positive</li><li class="neg"><b>${s.negative}</b> negative</li><li><b>${s.neutral}</b> neutral</li><li>Model: <b>${d.model === "finbert" ? "FinBERT" : "Finance lexicon"}</b></li>` : "";
  $("warnings").hidden = !d.warnings.length;
  $("warnings").textContent = d.warnings.length ? `Some sources didn't respond: ${d.warnings.join("; ")}.` : "";
  drawTape(d);
  renderList();
  renderStats(d);
}

function drawTape(d) {
  const dates = [...new Set([...d.prices.map((p) => p.date), ...d.daily.map((x) => x.date)])].sort();
  const sent = Object.fromEntries(d.daily.map((x) => [x.date, x]));
  const px = Object.fromEntries(d.prices.map((p) => [p.date, p.close]));
  const data = {
    labels: dates.map(dayLabel),
    datasets: [
      { type: "line", label: "Close", data: dates.map((x) => px[x] ?? null), yAxisID: "price", borderColor: C.ink, borderWidth: 2, pointRadius: 0, spanGaps: true, tension: 0.2, order: 0 },
      { type: "bar", label: "Sentiment", data: dates.map((x) => sent[x]?.sentiment ?? null), yAxisID: "sent",
        backgroundColor: dates.map((x) => (sent[x] ? colorFor(sent[x].sentiment) + (state.day && state.day !== x ? "55" : "") : "transparent")),
        borderRadius: 2, barPercentage: 0.75, order: 1 },
    ],
  };
  const options = {
    responsive: true, maintainAspectRatio: false,
    animation: matchMedia("(prefers-reduced-motion: reduce)").matches ? false : { duration: 250 },
    interaction: { mode: "index", intersect: false },
    plugins: {
      legend: { display: false },
      tooltip: { callbacks: {
        label: (c) => c.dataset.label === "Close" ? (c.parsed.y == null ? null : `Close: ${c.parsed.y.toFixed(2)} ${d.currency || ""}`)
          : (c.parsed.y == null ? null : `Sentiment ${sign(c.parsed.y)} from ${sent[dates[c.dataIndex]].count} headlines`),
      } },
    },
    scales: {
      x: { grid: { display: false }, ticks: { maxRotation: 0, autoSkipPadding: 16 } },
      price: { position: "right", grid: { color: "#EEF0F3" }, title: { display: true, text: `Price${d.currency ? " (" + d.currency + ")" : ""}` } },
      sent: { position: "left", min: -1, max: 1, grid: { display: false }, title: { display: true, text: "Sentiment" }, ticks: { stepSize: 0.5 } },
    },
    onClick: (_, els) => {
      const el = els.find((e) => e.datasetIndex === 1) || els[0];
      if (!el) return;
      const day = dates[el.index];
      if (!sent[day]) return;
      state.day = state.day === day ? null : day; state.shown = PAGE;
      drawTape(d); renderList();
      $("list-title").scrollIntoView({ behavior: "smooth", block: "start" });
    },
    onHover: (e, els) => { e.native.target.style.cursor = els.length ? "pointer" : "default"; },
  };
  if (tape) { tape.data = data; tape.options = options; tape.update(); } else tape = new Chart($("tape"), { data, options });
}

function sessionOf(h) {
  // Mirrors the server's mapping closely enough for filtering: New York date, after 16:00 rolls forward.
  const ny = new Date(new Date(h.published).toLocaleString("en-US", { timeZone: "America/New_York" }));
  if (ny.getHours() >= 16) ny.setDate(ny.getDate() + 1);
  const sessions = state.data.daily.map((x) => x.date);
  const iso = `${ny.getFullYear()}-${String(ny.getMonth() + 1).padStart(2, "0")}-${String(ny.getDate()).padStart(2, "0")}`;
  return sessions.find((s) => s >= iso) || iso;
}

function renderList() {
  const all = state.data.headlines;
  let items = all.filter((h) => state.filter === "all" || h.label === state.filter);
  if (state.day) items = items.filter((h) => sessionOf(h) === state.day);
  $("list-title").textContent = state.day ? `Headlines for ${dayLabel(state.day)}` : "Headlines";
  $("clear-day").hidden = !state.day;
  if (!items.length) {
    $("list").innerHTML = `<li class="empty">No ${state.filter === "all" ? "" : state.filter + " "}headlines${state.day ? " on this day" : ""}. Choose another filter.</li>`;
    $("more").hidden = true;
    return;
  }
  $("list").innerHTML = items.slice(0, state.shown).map((h) => {
    const w = Math.min(50, Math.abs(h.score) * 50);
    const bar = `<span style="${h.score >= 0 ? "left:50%" : `left:${50 - w}%`};width:${w}%;background:${colorFor(h.score)}"></span>`;
    const when = new Date(h.published).toLocaleString("en-IE", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
    const drivers = (h.drivers || []).map(([word, v]) => `<span class="drv ${v > 0 ? "p" : "n"}">${esc(word)} ${sign(v, 1)}</span>`).join("");
    const title = h.url ? `<a href="${esc(h.url)}" target="_blank" rel="noopener">${esc(h.title)}</a>` : esc(h.title);
    return `<li class="item">
      <div class="score" aria-label="Score ${sign(h.score)}"><span class="score-num ${h.label}">${sign(h.score)}</span><div class="bar">${bar}</div></div>
      <div><h3>${title}</h3><p class="meta">${esc(h.source)} · ${when}</p>${drivers ? `<div class="drivers">${drivers}</div>` : ""}</div>
    </li>`;
  }).join("");
  $("more").hidden = items.length <= state.shown;
}

function corrWords(r) {
  const a = Math.abs(r);
  return a < 0.1 ? "no meaningful" : a < 0.3 ? `a weak ${r > 0 ? "positive" : "negative"}` : a < 0.5 ? `a moderate ${r > 0 ? "positive" : "negative"}` : `a strong ${r > 0 ? "positive" : "negative"}`;
}

function renderStats(d) {
  const st = d.stats;
  if (!st || st.same_day.pearson == null) {
    $("stats").innerHTML = `<p class="muted">Not enough trading days with both news and prices to measure this. Try a longer look-back.</p>`;
    return;
  }
  const sd = st.same_day, nd = st.next_day, sig = st.signal;
  const significant = (x) => x.t_stat != null && Math.abs(x.t_stat) >= 2;
  $("stats").innerHTML = `
    <dl class="stat-grid">
      <div><dt>Same-day correlation</dt><dd style="color:${colorFor(sd.pearson)}">${sign(sd.pearson)}</dd></div>
      <div><dt>Next-day correlation</dt><dd style="color:${colorFor(nd.pearson)}">${nd.pearson == null ? "–" : sign(nd.pearson)}</dd></div>
    </dl>
    <p>Across ${sd.n} sessions, daily sentiment shows ${corrWords(sd.pearson)} relationship with that day's return${significant(sd) ? " (t = " + sd.t_stat + ")" : ", not statistically significant"}.</p>
    ${nd.pearson != null ? `<p>Against the <em>next</em> session's return it shows ${corrWords(nd.pearson)} relationship${significant(nd) ? " (t = " + nd.t_stat + ")" : ", not significant"}. Same-day links usually mean news reacts to price, not the other way round.</p>` : ""}
    ${sig.hit_rate != null ? `<p>Going long the session after a positive day would have been right on ${Math.round(sig.hit_rate * 100)}% of ${sig.long_days} days, averaging ${pctFmt(sig.avg_next_ret_when_positive, 2)}.</p>` : ""}
    <p class="small">Small samples: treat this as exploratory. Spearman: ${sign(sd.spearman)} same day${nd.spearman != null ? `, ${sign(nd.spearman)} next day` : ""}.</p>`;
}

async function scoreText(e) {
  e?.preventDefault();
  const text = $("try-text").value.trim();
  if (!text) return;
  try {
    const r = await getJSON("/api/score", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text, model: $("model").value }) });
    const drivers = (r.drivers || []).map(([w, v]) => `<span class="drv ${v > 0 ? "p" : "n"}">${esc(w)} ${sign(v, 1)}</span>`).join("");
    $("try-out").innerHTML = `<div class="try-result"><span class="big" style="color:${colorFor(r.score)}">${sign(r.score)}</span> <span class="muted">${r.label}</span>
      ${drivers ? `<p class="small" style="margin-top:.4rem">Words that moved the score:</p><div class="drivers">${drivers}</div>` : ""}</div>`;
  } catch (err) { $("try-out").innerHTML = `<p class="warn">${esc(err.message)}</p>`; }
}

async function compare(e) {
  e?.preventDefault();
  const tickers = $("cmp-tickers").value.toUpperCase().split(/[\s,]+/).filter(Boolean).slice(0, 8).join(",");
  if (!tickers) return;
  $("cmp-out").innerHTML = `<p class="muted">Fetching ${tickers.split(",").length} tickers…</p>`;
  try {
    const r = await getJSON(`/api/compare?tickers=${encodeURIComponent(tickers)}&model=${$("model").value}`);
    const rows = r.results.filter((x) => x.count).sort((a, b) => b.mean - a.mean);
    const missing = r.results.filter((x) => !x.count).map((x) => x.ticker);
    $("cmp-out").innerHTML = `<div style="overflow-x:auto"><table class="cmp-table"><thead><tr><th>Ticker</th><th class="num">Sentiment</th><th>−1 … +1</th><th class="num">Headlines</th><th class="num">Price change</th></tr></thead><tbody>
      ${rows.map((x) => {
        const w = Math.min(50, Math.abs(x.mean) * 100);
        return `<tr><td><button type="button" class="link-t" data-t="${esc(x.ticker)}" style="background:none;border:0;padding:0;font-weight:600;text-decoration:underline">${esc(x.ticker)}</button></td>
          <td class="num" style="color:${colorFor(x.mean)}">${sign(x.mean)}</td>
          <td class="bar-cell"><div class="bar"><span style="${x.mean >= 0 ? "left:50%" : `left:${50 - w}%`};width:${w}%;background:${colorFor(x.mean)}"></span></div></td>
          <td class="num">${x.count}</td>
          <td class="num" style="color:${x.period_return == null ? C.soft : x.period_return >= 0 ? C.bull : C.bear}">${x.period_return == null ? "–" : pctFmt(x.period_return)}</td></tr>`;
      }).join("")}</tbody></table></div>
      ${missing.length ? `<p class="small">No recent headlines found for ${missing.map(esc).join(", ")}.</p>` : ""}
      <p class="small">Bar scale is doubled for readability: a full half-bar is ±0.5.</p>`;
    $("cmp-out").querySelectorAll(".link-t").forEach((b) => b.addEventListener("click", () => { $("ticker").value = b.dataset.t; run(); window.scrollTo({ top: 0, behavior: "smooth" }); }));
  } catch (err) { $("cmp-out").innerHTML = `<p class="warn">${esc(err.message)}</p>`; }
}

document.querySelectorAll(".filters button").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll(".filters button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
  state.filter = b.dataset.f; state.shown = PAGE; renderList();
}));
$("clear-day").addEventListener("click", () => { state.day = null; drawTape(state.data); renderList(); });
$("more").addEventListener("click", () => { state.shown += PAGE; renderList(); });
$("search").addEventListener("submit", (e) => { e.preventDefault(); run(); });
$("model").addEventListener("change", run);
$("try").addEventListener("submit", scoreText);
$("cmp").addEventListener("submit", compare);

(async () => {
  const q = new URLSearchParams(location.search).get("t");
  if (q) $("ticker").value = q;
  try {
    const h = await getJSON("/api/health");
    if (!h.finbert) { const o = $("model").querySelector('[value="finbert"]'); o.disabled = true; o.textContent = "FinBERT (not installed)"; }
  } catch { /* health is optional */ }
  run(); scoreText(); compare();
})();
