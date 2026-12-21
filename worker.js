// WebLLM -> Janitor AI relay. Single-file Cloudflare Worker.
//
//  Janitor AI --(OpenAI-style request + API key)--> this Worker --> Durable Object
//  Durable Object --(WebSocket)--> your phone/laptop page running WebLLM
//  The model runs ONLY on the device. The Worker just passes text through.

const CORS = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET,POST,OPTIONS",
  "Access-Control-Allow-Headers": "*",
  "Access-Control-Max-Age": "86400",
};

const KEY_RE = /^sk-wl-[a-f0-9]{32}$/;

const jsonRes = (obj, status = 200) =>
  new Response(JSON.stringify(obj), {
    status,
    headers: { ...CORS, "Content-Type": "application/json" },
  });

export default {
  async fetch(req, env) {
    const url = new URL(req.url);
    const path = url.pathname.replace(/\/+$/, "");

    if (req.method === "OPTIONS") return new Response(null, { status: 204, headers: CORS });

    if (path === "" || path === "/index.html") {
      return new Response(PAGE, {
        headers: { "Content-Type": "text/html; charset=utf-8", "Cache-Control": "no-store" },
      });
    }

    if (path.startsWith("/hf/")) return mirrorHF(req, url);

    let key = "";
    if (path === "/ws") {
      key = url.searchParams.get("key") || "";
    } else if (path.endsWith("/chat/completions") || path.endsWith("/models")) {
      key = (req.headers.get("Authorization") || "").replace(/^Bearer\s+/i, "").trim();
    } else {
      return jsonRes({ error: { message: "Not found" } }, 404);
    }

    if (!KEY_RE.test(key)) {
      return jsonRes({ error: { message: "Invalid API key. Copy the key shown on the Worker page.", type: "invalid_api_key" } }, 401);
    }

    const stub = env.RELAY.get(env.RELAY.idFromName(key));
    return stub.fetch(req);
  },
};

// Passes model downloads from Hugging Face through this Worker (mlc-ai repos only),
// for devices or networks where huggingface.co is blocked.
async function mirrorHF(req, url) {
  const m = url.pathname.match(/^\/hf\/(mlc-ai\/[A-Za-z0-9._-]+\/resolve\/[A-Za-z0-9._-]+\/[A-Za-z0-9._\/-]+)$/);
  if (!m || (req.method !== "GET" && req.method !== "HEAD")) return jsonRes({ error: { message: "Not found" } }, 404);
  const headers = new Headers();
  const range = req.headers.get("Range");
  if (range) headers.set("Range", range);
  let up;
  try {
    up = await fetch("https://huggingface.co/" + m[1], { method: req.method, headers, redirect: "follow" });
  } catch (e) {
    return jsonRes({ error: { message: "Upstream fetch failed" } }, 502);
  }
  const h = new Headers(up.headers);
  h.set("Access-Control-Allow-Origin", "*");
  h.set("Access-Control-Expose-Headers", "*");
  h.delete("set-cookie");
  return new Response(up.body, { status: up.status, headers: h });
}

// ---------------------------------------------------------------------------
// Durable Object: one per API key. Holds the device's WebSocket.
// ---------------------------------------------------------------------------
export class Relay {
  constructor(state, env) {
    this.device = null;
    this.model = "webllm";
    this.pending = new Map();
  }

  async fetch(req) {
    const url = new URL(req.url);
    const path = url.pathname.replace(/\/+$/, "");

    if (path === "/ws") {
      if (req.headers.get("Upgrade") !== "websocket") return new Response("Expected WebSocket", { status: 426 });
      const pair = new WebSocketPair();
      const [client, server] = Object.values(pair);
      server.accept();
      if (this.device) {
        try { this.device.close(1000, "replaced by newer device"); } catch (e) {}
      }
      this.device = server;
      server.addEventListener("message", (e) => this.onDeviceMessage(e.data));
      const drop = () => {
        if (this.device === server) {
          this.device = null;
          this.failAll("Device disconnected. Keep the Worker page open and your screen on.");
        }
      };
      server.addEventListener("close", drop);
      server.addEventListener("error", drop);
      return new Response(null, { status: 101, webSocket: client });
    }

    if (path.endsWith("/models")) {
      return jsonRes({
        object: "list",
        data: [{ id: this.model, object: "model", created: 0, owned_by: "webllm" }],
      });
    }

    if (path.endsWith("/chat/completions") && req.method === "POST") return this.complete(req);
    return jsonRes({ error: { message: "Not found" } }, 404);
  }

  onDeviceMessage(raw) {
    let m;
    try { m = JSON.parse(raw); } catch (e) { return; }
    if (m.type === "hello") { this.model = m.model || "webllm"; return; }
    const p = this.pending.get(m.id);
    if (!p) return;
    if (m.type === "chunk") p.chunk(m.data);
    else if (m.type === "done") { this.pending.delete(m.id); p.done(); }
    else if (m.type === "error") { this.pending.delete(m.id); p.error(m.message || "Device error"); }
  }

  failAll(msg) {
    for (const [id, p] of this.pending) { this.pending.delete(id); p.error(msg); }
  }

  async complete(req) {
    if (!this.device) {
      return jsonRes({
        error: {
          message: "No device connected. Open your Worker URL on your phone or laptop, load a model, and keep the page open.",
          type: "no_device",
        },
      }, 503);
    }
    let body;
    try { body = await req.json(); } catch (e) { return jsonRes({ error: { message: "Bad JSON" } }, 400); }

    const id = crypto.randomUUID();
    const wantStream = body.stream === true;
    const enc = new TextEncoder();
    const send = (o) => { try { this.device.send(JSON.stringify(o)); } catch (e) {} };
    const abort = () => { if (this.pending.delete(id)) send({ type: "abort", id }); };

    if (wantStream) {
      const { readable, writable } = new TransformStream();
      const w = writable.getWriter();
      const write = (s) => w.write(enc.encode(s)).catch(() => {});
      let alive = true;
      // Keep the connection from timing out while a phone is still reading the prompt.
      const ka = setInterval(() => write(": keepalive\n\n"), 8000);
      const end = () => { alive = false; clearInterval(ka); w.close().catch(() => {}); };
      this.pending.set(id, {
        chunk: (d) => write("data: " + d + "\n\n"),
        done: () => { write("data: [DONE]\n\n"); end(); },
        error: (msg) => {
          write("data: " + JSON.stringify({ error: { message: msg } }) + "\n\n");
          write("data: [DONE]\n\n");
          end();
        },
      });
      req.signal.addEventListener("abort", () => { if (alive) { abort(); end(); } });
      write("data: " + JSON.stringify({ id: "chatcmpl-" + id, object: "chat.completion.chunk", created: Math.floor(Date.now() / 1000), model: this.model, choices: [{ index: 0, delta: { role: "assistant", content: "" }, finish_reason: null }] }) + "\n\n");
      send({ type: "req", id, body });
      return new Response(readable, {
        headers: { ...CORS, "Content-Type": "text/event-stream", "Cache-Control": "no-cache", "X-Accel-Buffering": "no" },
      });
    }

    return new Promise((resolve) => {
      let text = "", finish = "stop", usage;
      this.pending.set(id, {
        chunk: (d) => {
          try {
            const c = JSON.parse(d);
            const ch = c.choices && c.choices[0];
            if (ch && ch.delta && ch.delta.content) text += ch.delta.content;
            if (ch && ch.finish_reason) finish = ch.finish_reason;
            if (c.usage) usage = c.usage;
          } catch (e) {}
        },
        done: () => resolve(jsonRes({
          id: "chatcmpl-" + id,
          object: "chat.completion",
          created: Math.floor(Date.now() / 1000),
          model: this.model,
          choices: [{ index: 0, message: { role: "assistant", content: text }, finish_reason: finish }],
          usage: usage || { prompt_tokens: 0, completion_tokens: 0, total_tokens: 0 },
        })),
        error: (msg) => resolve(jsonRes({ error: { message: msg } }, 500)),
      });
      req.signal.addEventListener("abort", abort);
      send({ type: "req", id, body });
    });
  }
}

// ---------------------------------------------------------------------------
// The page you open on your phone / laptop. Runs WebLLM in the browser.
// (String.raw so backslashes survive. No backticks or dollar-brace inside.)
// ---------------------------------------------------------------------------
const PAGE = String.raw`<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>WebLLM for Janitor AI</title>
<style>
  :root{--bg:#e9eef2;--ink:#17212b;--mute:#5b6b7a;--line:#b9c6d1;--panel:#f7f9fb;--accent:#0b6e8a;--ok:#1d7a46;--bad:#b3261e;--warn:#9a5b00}
  @media (prefers-color-scheme:dark){:root{--bg:#10171d;--ink:#e3ebf1;--mute:#8fa1b0;--line:#2b3946;--panel:#17212a;--accent:#4cc3e0;--ok:#5fd08d;--bad:#ff8a80;--warn:#f0b35a}}
  *{box-sizing:border-box}
  body{margin:0;background:var(--bg);color:var(--ink);-webkit-text-size-adjust:100%;font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif;padding:max(16px,env(safe-area-inset-top)) 14px calc(150px + env(safe-area-inset-bottom))}
  main{max-width:640px;margin:0 auto}
  h1{font-size:1.25rem;margin:8px 0 2px;letter-spacing:-.01em}
  .sub{color:var(--mute);margin:0 0 18px}
  section{background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:14px;margin-bottom:14px}
  h2{font-size:1rem;margin:0 0 10px}
  label{display:block;font-size:.85rem;color:var(--mute);margin:10px 0 4px}
  .row{display:flex;gap:8px}
  input,select,button{font:inherit;color:inherit}
  input,select{width:100%;font-size:16px;padding:12px;border:1px solid var(--line);border-radius:4px;background:var(--bg);min-width:0}
  input[readonly]{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:13px;text-overflow:ellipsis}
  .stack{display:flex;flex-direction:column;gap:8px}
  .stack button{width:100%}
  #go{width:100%}
  .pillbar{position:sticky;top:0;z-index:2;background:var(--bg);padding:6px 0 10px}
  button{min-height:46px;padding:10px 14px;border:1px solid var(--accent);background:var(--accent);color:#fff;border-radius:4px;cursor:pointer;white-space:nowrap}
  @media (prefers-color-scheme:dark){button{color:#06222b}}
  button.ghost{background:transparent;color:var(--accent)}
  button:disabled{opacity:.5;cursor:default}
  button:focus-visible,input:focus-visible,select:focus-visible{outline:3px solid var(--accent);outline-offset:1px}
  .pill{display:inline-block;padding:2px 8px;border-radius:99px;border:1px solid var(--line);font-size:.85rem;margin-right:6px}
  .ok{color:var(--ok);border-color:var(--ok)} .bad{color:var(--bad);border-color:var(--bad)} .warn{color:var(--warn)}
  progress{width:100%;height:10px;margin-top:10px}
  #prog{color:var(--mute);font-size:.85rem;margin-top:6px;word-break:break-word}
  #log{font:.8rem/1.4 ui-monospace,Menlo,Consolas,monospace;max-height:180px;overflow:auto;white-space:pre-wrap;color:var(--mute)}
  ol{padding-left:20px;margin:0} li{margin:4px 0}
</style>
</head>
<body>
<main>
  <h1>WebLLM for Janitor AI</h1>
  <p class="sub">The model runs on this device. Keep this page open and the screen on while you chat.</p>

  <div class="pillbar"><section style="margin:0">
    <span id="pRelay" class="pill bad">relay: offline</span>
    <span id="pModel" class="pill">model: not loaded</span>
    <div id="gpuMsg" class="warn" style="margin-top:8px"></div>
  </section></div>

  <section>
    <h2>1. Load a model</h2>
    <div id="dev" style="color:var(--mute);font-size:.9rem"></div>
    <label for="sel">Model (sorted by memory use, recommended one is preselected)</label>
    <select id="sel"></select>
    <div id="listNote" style="color:var(--mute);font-size:.85rem;margin-top:6px"></div>
    <label style="display:flex;gap:10px;align-items:center;color:var(--ink);margin-top:12px"><input type="checkbox" id="compat" style="width:auto"> Compatibility mode (try this if models fail)</label>
    <label style="display:flex;gap:10px;align-items:center;color:var(--ink);margin-top:12px"><input type="checkbox" id="viaWorker" style="width:auto"> Download through my Worker (use if Hugging Face is blocked)</label>
    <label for="plim">Prompt limit (lower is steadier on phones and tablets)</label>
    <select id="plim">
      <option value="500">500 tokens</option>
      <option value="1000">1000 tokens</option>
      <option value="1500">1500 tokens</option>
      <option value="2000">2000 tokens</option>
      <option value="3000">3000 tokens</option>
      <option value="0">Auto (model maximum)</option>
    </select>
    <label for="tcap">Randomness cap (small models need a low one)</label>
    <select id="tcap">
      <option value="0.4">0.4 (very steady)</option>
      <option value="0.6">0.6</option>
      <option value="0.7">0.7 (recommended)</option>
      <option value="0.9">0.9</option>
      <option value="0">Off (use Janitor's setting)</option>
    </select>
    <div class="stack" style="margin-top:10px">
      <button id="go">Download and start</button>
      <button class="ghost" id="testchat">Test a short chat</button>
      <button class="ghost" id="findlim">Find my safe prompt limit</button>
      <button class="ghost" id="probe">Test connection</button>
    </div>
    <progress id="bar" max="1" value="0" hidden></progress>
    <div id="prog"></div>
  </section>

  <section>
    <h2>Content</h2>
    <label style="display:flex;gap:10px;align-items:flex-start;color:var(--ink);margin:0"><input type="checkbox" id="adult" style="width:auto;margin-top:4px"> <span>Allow mature (18+) roleplay<br><span style="color:var(--mute);font-size:.85rem">Adults only. You will be asked to confirm your age. Some models may still refuse on their own.</span></span></label>
  </section>

  <section>
    <h2>2. Put this in Janitor AI</h2>
    <p style="margin:0 0 6px;color:var(--mute);font-size:.9rem">Janitor AI, API Settings, Proxy. Your key was generated automatically.</p>
    <label>Proxy URL</label>
    <div class="stack"><input id="url" readonly><button class="ghost" data-copy="url">Copy URL</button></div>
    <label>API key</label>
    <div class="stack"><input id="key" readonly><button class="ghost" data-copy="key">Copy key</button></div>
    <label>Model name</label>
    <div class="stack"><input id="mname" readonly value="webllm"><button class="ghost" data-copy="mname">Copy name</button></div>
    <div class="stack" style="margin-top:14px"><button class="ghost" id="regen">Make a new key</button></div>
  </section>

  <section>
    <h2>Activity</h2>
    <div id="log">Waiting.</div>
  </section>
</main>

<script type="module">
import * as webllm from "https://esm.run/@mlc-ai/web-llm";

const $ = (id) => document.getElementById(id);
let CTX = 4096; // updated per model when it loads
function ctxFor(id){ const m = all.find((x) => x.model_id === id); const r = m && /ctx(\d+)k/i.exec(String(m.model_lib || "")); return r ? parseInt(r[1], 10) * 1024 : 4096; }
const MAX_OUT = 1024;
const ROLE_NOTE = "Write the next reply as the character described above and stay fully in character. Respond directly to the user's latest message. Do not ask what they mean, do not mention being an AI or an assistant, and keep the reply to a few short paragraphs.";
const ADULT_NOTE = "The user is an adult (18+) who has opted in to mature fiction. Mature and sexual themes between adult fictional characters are allowed in this roleplay. Never write sexual content involving anyone under 18. Stay in character.";

// ---- API key (auto generated, saved on this device) ----
function makeKey(){
  const b = new Uint8Array(16); crypto.getRandomValues(b);
  return "sk-wl-" + Array.from(b, (x) => x.toString(16).padStart(2, "0")).join("");
}
let KEY = localStorage.getItem("wl_key");
if (!KEY || !/^sk-wl-[a-f0-9]{32}$/.test(KEY)) { KEY = makeKey(); localStorage.setItem("wl_key", KEY); }
function showCreds(){
  $("key").value = KEY;
  $("url").value = location.origin + "/v1/chat/completions";
}
showCreds();
$("regen").onclick = () => {
  if (!confirm("Make a new key? You will need to paste it into Janitor AI again.")) return;
  KEY = makeKey(); localStorage.setItem("wl_key", KEY); showCreds(); connect(true);
};
document.addEventListener("click", async (e) => {
  const id = e.target.getAttribute && e.target.getAttribute("data-copy");
  if (!id) return;
  const el = $(id); el.select();
  try { await navigator.clipboard.writeText(el.value); e.target.textContent = "Copied"; }
  catch (err) { document.execCommand("copy"); e.target.textContent = "Copied"; }
  const lbl = {url:"Copy URL",key:"Copy key",mname:"Copy name"}[id];
  setTimeout(() => (e.target.textContent = lbl), 1200);
});

function log(s){
  const el = $("log");
  el.textContent = (new Date().toLocaleTimeString() + "  " + s + "\n" + (el.textContent === "Waiting." ? "" : el.textContent)).slice(0, 4000);
}

// ---- Device detection ----
const ua = navigator.userAgent || "";
const isMobile = (navigator.userAgentData && navigator.userAgentData.mobile) ||
  /Android|iPhone|iPad|iPod|Mobile/i.test(ua) || (navigator.maxTouchPoints > 1 && /Macintosh/.test(ua));
const mem = navigator.deviceMemory || 0; // Chrome only, capped at 8
let hasGPU = !!navigator.gpu, hasF16 = false;
if (hasGPU) {
  try {
    const ad = await navigator.gpu.requestAdapter();
    if (!ad) hasGPU = false; else hasF16 = ad.features.has("shader-f16") && localStorage.getItem("wl_compat") !== "1";
  } catch (e) { hasGPU = false; }
}
// Memory budgets in MB. Phones get a small one so the tab does not get killed.
const isIOS = /iPhone|iPad|iPod/i.test(ua) || (navigator.maxTouchPoints > 1 && /Macintosh/.test(ua));
const isIPad = /iPad/i.test(ua) || (navigator.maxTouchPoints > 1 && /Macintosh/.test(ua));
const BUDGET_PICK = isMobile ? (isIOS ? (isIPad ? 2000 : 1000) : (mem && mem <= 4 ? 900 : 1500)) : (mem && mem <= 4 ? 2500 : 6000);
const BUDGET_LIST = isMobile ? (isIPad ? 3500 : 2200) : 12000;
$("dev").textContent = (isMobile ? "Phone/tablet" : "Laptop/desktop") + (mem ? ", about " + mem + "+ GB RAM" : "") +
  ", " + (hasGPU ? "WebGPU ready" + (hasF16 ? " (fast f16)" : " (compat mode)") : "no WebGPU");
if (!hasGPU) {
  $("gpuMsg").textContent = "WebGPU is not available here. Use Chrome or Edge on Android/desktop, or Safari 18+ on iOS. Firefox and older browsers will not work.";
  $("go").disabled = true;
}

// ---- Model list from WebLLM itself, filtered to what this device can take ----
const all = (webllm.prebuiltAppConfig.model_list || []).filter((m) => {
  const id = m.model_id;
  if (m.model_type && m.model_type !== 0) return false; // skip embedding / vision models
  if (/vision|embed|snowflake/i.test(id)) return false;
  if (!hasF16 && /f16/.test(id) && !/f32/.test(id)) return false; // f16 builds need shader-f16
  return (m.vram_required_MB || 0) <= BUDGET_LIST;
}).sort((a, b) => (a.vram_required_MB || 0) - (b.vram_required_MB || 0));

$("compat").checked = localStorage.getItem("wl_compat") === "1";
$("compat").onchange = () => { localStorage.setItem("wl_compat", $("compat").checked ? "1" : "0"); localStorage.removeItem("wl_model"); location.reload(); };
function plimVal(){ const v = localStorage.getItem("wl_plim"); return v === null ? (isIOS ? 1000 : 0) : (parseInt(v, 10) || 0); }
function syncPlim(){
  const v = String(plimVal());
  if (![...$("plim").options].some((o) => o.value === v)) {
    const o = document.createElement("option"); o.value = v; o.textContent = v + " tokens (measured)"; $("plim").appendChild(o);
  }
  $("plim").value = v;
}
syncPlim();
$("tcap").value = localStorage.getItem("wl_tcap") || "0.7";
$("tcap").onchange = () => localStorage.setItem("wl_tcap", $("tcap").value);
$("plim").onchange = () => localStorage.setItem("wl_plim", $("plim").value);
$("viaWorker").checked = localStorage.getItem("wl_proxy") === "1";
$("viaWorker").onchange = () => localStorage.setItem("wl_proxy", $("viaWorker").checked ? "1" : "0");
const adultBox = $("adult");
adultBox.checked = localStorage.getItem("wl_adult") === "1";
adultBox.onchange = () => {
  if (adultBox.checked) {
    if (!confirm("Mature content is for adults only. Are you 18 or older?")) { adultBox.checked = false; return; }
    localStorage.setItem("wl_adult", "1");
  } else { localStorage.removeItem("wl_adult"); }
  buildList();
};
const sel = $("sel");
// Models that are tuned for roleplay or are lightly restricted. Mainstream
// Llama / Gemma / Phi instruct models usually refuse mature content, so they are hidden in mature mode.
const MATURE_OK = /hermes|mistral|tinyllama|smollm|qwen/i;
const MATURE_NO = /math|coder|deepseek|guard/i;
function buildList(){
  const adult = localStorage.getItem("wl_adult") === "1";
  let list = all;
  let note = "";
  if (adult) {
    const f = all.filter((m) => MATURE_OK.test(m.model_id) && !MATURE_NO.test(m.model_id));
    if (f.length) { list = f; note = "Mature mode: showing models that are less likely to refuse."; if (isMobile) note += " Phones only fit small models, which are weaker at roleplay. A laptop can run Hermes 3 or Mistral 7B."; }
    else note = "No lightly restricted models fit this device, so all models are shown. Expect refusals.";
  }
  $("listNote").textContent = note;
  const prev = sel.value || localStorage.getItem("wl_model");
  sel.innerHTML = "";
  let pick = null;
  for (const m of list) {
    const gb = ((m.vram_required_MB || 0) / 1024).toFixed(1);
    const o = document.createElement("option");
    o.value = m.model_id;
    const risky = (m.vram_required_MB || 0) > BUDGET_PICK;
    o.textContent = m.model_id.replace(/-MLC$/, "") + "  (" + gb + " GB)" + (risky ? "  - heavy" : "");
    sel.appendChild(o);
    if (!risky) pick = m.model_id;
  }
  if (prev && list.some((m) => m.model_id === prev)) sel.value = prev; else if (pick) sel.value = pick;
}
buildList();

// ---- Engine ----
async function ctxFromConfig(rec, viaWorker){
  try {
    let base = String(rec.model).replace(/\/+$/, "");
    if (viaWorker) base = base.replace("https://huggingface.co/", location.origin + "/hf/");
    const r = await fetch(base + "/resolve/main/mlc-chat-config.json");
    const j = await r.json();
    let c = j.context_window_size;
    if (!(c > 0)) c = j.sliding_window_size > 0 ? j.sliding_window_size : 0;
    const o = rec.overrides && rec.overrides.context_window_size;
    if (o > 0) c = o;
    return c > 0 ? c : null;
  } catch (e) { return null; }
}
let engine = null, loadedId = null, lastCfg = null;
$("go").onclick = async () => {
  const id = sel.value;
  if (!id) return;
  $("go").disabled = true; sel.disabled = true;
  $("bar").hidden = false; $("bar").value = 0;
  try {
    if (engine) { try { await engine.unload(); } catch (e) {} engine = null; }
    const viaWorker = $("viaWorker").checked;
    const modelList = webllm.prebuiltAppConfig.model_list.map((r) => viaWorker
      ? Object.assign({}, r, { model: String(r.model).replace("https://huggingface.co/", location.origin + "/hf/") })
      : r);
    const appConfig = Object.assign({}, webllm.prebuiltAppConfig, { model_list: modelList, useIndexedDBCache: isIOS });
    for (let attempt = 1; ; attempt++) {
      try {
        lastCfg = appConfig;
        engine = await webllm.CreateMLCEngine(id, {
          appConfig,
          initProgressCallback: (p) => { $("bar").value = p.progress || 0; $("prog").textContent = p.text || ""; },
        });
        break;
      } catch (err) {
        const em = String((err && err.message) || err);
        if (attempt < 3 && /fetch|network|load failed/i.test(em)) {
          $("prog").textContent = "Download interrupted. Retrying (" + (attempt + 1) + "/3)...";
          await new Promise((r) => setTimeout(r, 2000));
          continue;
        }
        throw err;
      }
    }
    loadedId = id; localStorage.setItem("wl_model", id); CTX = ctxFor(id);
    { const rec = all.find((x) => x.model_id === id);
      const c = rec ? await ctxFromConfig(rec, viaWorker) : null;
      if (c) CTX = Math.min(CTX, c);
      if (/TinyLlama/i.test(id)) CTX = Math.min(CTX, 2048); }
    $("pModel").textContent = "model: " + id.replace(/-MLC$/, "");
    $("pModel").className = "pill ok";
    $("prog").textContent = "Ready. Janitor AI can use it now.";
    $("bar").hidden = true;
    sendHello();
    keepAwake();
    if (navigator.storage && navigator.storage.persist) navigator.storage.persist();
    log("Loaded " + id + " (context " + CTX + " tokens)");
  } catch (e) {
    const msg = String((e && (e.name ? e.name + ": " : "") + (e.message || e)) || e);
    let hint = " Try the smallest model in the list.";
    if (/quota|storage|cache/i.test(msg)) hint = " Safari ran out of storage or blocked it. Turn off Private Browsing and free some space.";
    else if (/device|lost|adapter|memory|allocate|buffer/i.test(msg)) hint = " The GPU ran out of memory. Close other tabs and pick a smaller model, or tick Compatibility mode.";
    else if (/fetch|network|load failed/i.test(msg)) hint = " The download was blocked. Tick \"Download through my Worker\" and try again, or turn off content blockers, VPNs and Private Relay.";
    $("prog").textContent = "Could not load. " + msg + hint;
    log("Load failed: " + msg);
    $("pModel").textContent = "model: failed"; $("pModel").className = "pill bad";
    engine = null;
  }
  $("go").disabled = false; sel.disabled = false;
};

// ---- Connection test: shows which download address is blocked ----
$("probe").onclick = async () => {
  const m = all.find((x) => x.model_id === sel.value);
  if (!m) return;
  const base = String(m.model).replace(/\/+$/, "");
  const repoPath = base.replace("https://huggingface.co/", "");
  const checks = [
    ["Hugging Face direct", base + "/resolve/main/mlc-chat-config.json"],
    ["Through your Worker", location.origin + "/hf/" + repoPath + "/resolve/main/mlc-chat-config.json"],
    ["Model engine file", m.model_lib],
  ];
  $("probe").disabled = true;
  const lines = [], ok = {};
  for (const [label, url] of checks) {
    $("prog").textContent = "Testing " + label + "...";
    try {
      const r = await fetch(url, { method: "HEAD", cache: "no-store" });
      ok[label] = r.ok;
      lines.push(label + ": " + (r.ok ? "reachable" : "HTTP " + r.status));
    } catch (e) {
      ok[label] = false;
      lines.push(label + ": BLOCKED");
    }
  }
  let extra = "";
  if (!ok["Hugging Face direct"] && ok["Through your Worker"]) {
    $("viaWorker").checked = true; localStorage.setItem("wl_proxy", "1");
    extra = "  >>  Direct download is blocked, so \"Download through my Worker\" is now ticked. Tap Download and start.";
  }
  $("prog").textContent = lines.join("  |  ") + extra;
  log("Test: " + lines.join(", "));
  $("probe").disabled = false;
};

// ---- Short chat test: does the model run at all on this device? ----
$("testchat").onclick = async () => {
  if (!engine) { $("prog").textContent = "Load a model first."; return; }
  $("testchat").disabled = true;
  $("prog").textContent = "Testing a short chat...";
  const t0 = performance.now();
  try {
    const r = await engine.chat.completions.create({ messages: [{ role: "user", content: "Say hello in five words." }], max_tokens: 24, temperature: 0.7 });
    const txt = ((r.choices[0].message && r.choices[0].message.content) || "").trim();
    $("prog").textContent = "Short chat works (" + Math.round(performance.now() - t0) + " ms): " + txt;
    log("Short chat OK");
  } catch (e) {
    const em = String((e && e.message) || e);
    $("prog").textContent = "Short chat failed: " + em + (/dispos|lost/i.test(em) ? " The GPU crashed. Reload this page." : "");
    log("Short chat failed: " + em);
  }
  $("testchat").disabled = false;
};

// ---- Finds the biggest prompt this device's GPU survives ----
$("findlim").onclick = async () => {
  if (!engine) { $("prog").textContent = "Load a model first."; return; }
  $("findlim").disabled = true; $("testchat").disabled = true; $("go").disabled = true;
  const top = Math.floor(CTX * 0.7) - 100 - 48;
  const sizes = [50, 300, 600, 900, 1200, 1600, 2000, 2600, 3200].filter((n) => n <= top);
  const filler = "The quick brown fox jumps over the lazy dog. ";
  let safe = 0;
  for (const n of sizes) {
    $("prog").textContent = "Testing a " + n + " token prompt. If the GPU crashes the page reloads by itself...";
    const text = filler.repeat(Math.ceil(n * 4 / filler.length)).slice(0, n * 4);
    try {
      const st = await engine.chat.completions.create({
        messages: [{ role: "system", content: "You are a helpful assistant." }, { role: "user", content: text + "\n\nReply with the word OK." }],
        max_tokens: 8, temperature: 0.7, stream: true,
      });
      for await (const c of st) { /* just drain */ }
      safe = n;
      log("Prompt test " + n + " OK");
    } catch (e) {
      const lim = safe || 50;
      localStorage.setItem("wl_plim", String(lim));
      localStorage.setItem("wl_autoload", "1");
      localStorage.setItem("wl_note", safe
        ? "GPU crashed at about " + n + " tokens. Prompt limit is now " + lim + ". Try Janitor AI again."
        : "GPU crashed even on a 50 token streamed request, so length is not the only problem. Tell Claude.");
      log("Prompt test crashed at " + n + ": " + String((e && e.message) || e));
      setTimeout(() => location.reload(), 1200);
      return;
    }
  }
  localStorage.setItem("wl_plim", String(safe));
  syncPlim();
  $("prog").textContent = "Every size up to " + safe + " tokens worked. Prompt limit set to " + safe + ". If Janitor AI still crashes, tell Claude.";
  $("findlim").disabled = false; $("testchat").disabled = false; $("go").disabled = false;
};

// ---- Keep screen on ----
let lock = null;
async function keepAwake(){
  try { if ("wakeLock" in navigator) lock = await navigator.wakeLock.request("screen"); } catch (e) {}
}
document.addEventListener("visibilitychange", () => { if (document.visibilityState === "visible" && engine) keepAwake(); });

// ---- Relay connection ----
let ws = null, pingT = null, retry = 0, closing = false;
function sendHello(){ if (ws && ws.readyState === 1 && loadedId) ws.send(JSON.stringify({ type: "hello", model: "webllm" })); }
function connect(force){
  if (ws) { closing = true; try { ws.close(); } catch (e) {} }
  clearInterval(pingT);
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  ws = new WebSocket(proto + "//" + location.host + "/ws?key=" + encodeURIComponent(KEY));
  const mine = ws;
  ws.onopen = () => {
    retry = 0; closing = false;
    $("pRelay").textContent = "relay: connected"; $("pRelay").className = "pill ok";
    sendHello();
    pingT = setInterval(() => { if (mine.readyState === 1) mine.send(JSON.stringify({ type: "ping" })); }, 20000);
  };
  ws.onmessage = (e) => { let m; try { m = JSON.parse(e.data); } catch (x) { return; } onRelay(m); };
  ws.onclose = () => {
    if (mine !== ws) return;
    clearInterval(pingT);
    $("pRelay").textContent = "relay: offline"; $("pRelay").className = "pill bad";
    setTimeout(() => connect(), Math.min(10000, 1000 + retry++ * 1500));
  };
}
connect();
document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "visible" && (!ws || ws.readyState > 1)) connect();
});

// ---- Handle requests from Janitor AI (one at a time) ----
const aborted = new Set();
let chain = Promise.resolve();
function onRelay(m){
  if (m.type === "abort") { aborted.add(m.id); if (engine && current === m.id) try { engine.interruptGenerate(); } catch (e) {} return; }
  if (m.type === "req") chain = chain.then(() => run(m.id, m.body)).catch(() => {});
}
const out = (o) => { if (ws && ws.readyState === 1) ws.send(JSON.stringify(o)); };
const est = (s) => Math.ceil(s.length / 3);

function prep(body){
  const maxTok = Math.min(body.max_tokens > 0 ? body.max_tokens : 512, MAX_OUT, Math.floor(CTX / 3));
  const flat = (c) => typeof c === "string" ? c : Array.isArray(c) ? c.map((p) => (p && p.text) || "").join("") : String(c == null ? "" : c);
  const sys = [], rest = [];
  for (const m of body.messages || []) {
    const c = flat(m.content);
    if (m.role === "system") sys.push(c);
    else rest.push({ role: m.role === "assistant" ? "assistant" : "user", content: c });
  }
  let budget = Math.min(CTX - maxTok - 48, Math.floor(CTX * 0.7));
  const lim = plimVal();
  if (lim > 0) budget = Math.min(budget, lim);
  let sysText = sys.join("\n\n");
  const notes = ROLE_NOTE + (localStorage.getItem("wl_adult") === "1" ? " " + ADULT_NOTE : "");
  const sysMax = Math.max(100, Math.floor(budget * 0.75) - est(notes));
  if (est(sysText) > sysMax) sysText = sysText.slice(0, sysMax * 3);
  sysText += (sysText ? "\n\n" : "") + notes;
  let used = est(sysText);
  const kept = [];
  for (let i = rest.length - 1; i >= 0; i--) {
    const t = est(rest[i].content) + 4;
    if (used + t > budget && kept.length) break;
    kept.unshift(rest[i]); used += t;
  }
  if (!kept.length || kept[0].role !== "user") kept.unshift({ role: "user", content: "(continue)" });
  const messages = (sysText ? [{ role: "system", content: sysText }] : []).concat(kept);
  const p = { messages, max_tokens: maxTok, stream: true };
  for (const k of (isIOS ? ["temperature", "top_p"] : ["temperature", "top_p", "frequency_penalty", "presence_penalty", "seed"])) {
    if (typeof body[k] === "number") p[k] = body[k];
  }
  if (typeof p.temperature === "number") p.temperature = Math.min(2, Math.max(0, p.temperature));
  const cap = parseFloat(localStorage.getItem("wl_tcap") || "0.7") || 0;
  if (cap > 0) {
    p.temperature = Math.min(typeof p.temperature === "number" ? p.temperature : cap, cap);
    p.top_p = Math.min(typeof p.top_p === "number" ? p.top_p : 1, 0.9);
  }
  if (body.stop) p.stop = Array.isArray(body.stop) ? body.stop.slice(0, 4) : [body.stop];
  return p;
}

let current = null;
async function run(id, body){
  if (aborted.has(id)) { aborted.delete(id); out({ type: "done", id }); return; }
  if (!engine) { out({ type: "error", id, message: "No model loaded on the device. Open the Worker page and press Download and start." }); return; }
  current = id;
  log("Request " + (body.messages ? body.messages.length : 0) + " msgs");
  for (let attempt = 1; attempt <= 2; attempt++) {
    try {
      const stream = await engine.chat.completions.create(prep(body));
      let n = 0;
      for await (const chunk of stream) {
        if (aborted.has(id)) { try { engine.interruptGenerate(); } catch (e) {} break; }
        n++;
        out({ type: "chunk", id, data: JSON.stringify(chunk) });
      }
      log("Done, " + n + " chunks");
      out({ type: "done", id });
      break;
    } catch (e) {
      const em = String((e && e.message) || e);
      if (attempt === 1 && /dispos|lost|invalid/i.test(em) && loadedId && lastCfg) {
        log("Resetting engine after: " + em);
        try {
          try { await engine.unload(); } catch (x) {}
          engine = await webllm.CreateMLCEngine(loadedId, { appConfig: lastCfg });
          continue;
        } catch (x) {
          log("GPU crashed, reloading page");
          localStorage.setItem("wl_autoload", "1");
          out({ type: "error", id, message: "The GPU crashed on the device. The page is reloading and will reload the model. Try again in about 30 seconds." });
          current = null; aborted.delete(id);
          setTimeout(() => location.reload(), 1200);
          return;
        }
      }
      log("Error: " + em);
      out({ type: "error", id, message: em });
      break;
    }
  }
  current = null;
  aborted.delete(id);
}

const wlNote = localStorage.getItem("wl_note");
if (wlNote) { localStorage.removeItem("wl_note"); $("gpuMsg").textContent = wlNote; }

// After a GPU crash the page reloads itself and loads the (cached) model again.
if (localStorage.getItem("wl_autoload") === "1") {
  localStorage.removeItem("wl_autoload");
  if (hasGPU) setTimeout(() => $("go").click(), 600);
}
</script>
</body>
</html>`;
