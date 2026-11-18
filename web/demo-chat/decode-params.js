/* 演示页「⚙ 参数」面板（2026-11-18）
 * 三个下拉：温度 / 重复惩罚 / 最大 token
 * 选择存 localStorage，并在聊天请求里带上 temp / rep_penalty / no_repeat / max_tokens
 */
(function () {
  var KEY = "oss_decode_params";
  var saved = {};
  try { saved = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) { saved = {}; }
  var cfg = {
    temp: saved.temp !== undefined ? Number(saved.temp) : 0.0,
    rep: saved.rep !== undefined ? Number(saved.rep) : 0,
    nr: saved.nr !== undefined ? Number(saved.nr) : 0,
    maxTokens: saved.maxTokens !== undefined ? Number(saved.maxTokens) : 0
  };

  function persist() { localStorage.setItem(KEY, JSON.stringify(cfg)); }

  //: 注入到聊天请求
  var origFetch = window.fetch.bind(window);
  window.fetch = function (input, init) {
    try {
      var url = typeof input === "string" ? input : (input && input.url) || "";
      if (/\/api\/(chat|chat\/stream|agent)/.test(url) && init && typeof init.body === "string") {
        var obj = JSON.parse(init.body);
        if (obj && typeof obj === "object") {
          if (cfg.temp > 0) obj.temp = cfg.temp;
          if (cfg.rep > 0) { obj.rep_penalty = cfg.rep; obj.rep = cfg.rep; }
          if (cfg.nr > 0) obj.no_repeat = cfg.nr;
          if (cfg.maxTokens > 0) obj.max_tokens = cfg.maxTokens;
        }
        init = Object.assign({}, init, { body: JSON.stringify(obj) });
      }
    } catch (e) { /* 忽略 */ }
    return origFetch(input, init);
  };

  function makeSelect(options, value, onChange) {
    var sel = document.createElement("select");
    sel.style.cssText = "background:#1d1a26;color:#d9d0ff;border:1px solid rgba(150,120,255,.4);" +
      "border-radius:6px;padding:2px 6px;font:12px/1.4 'Microsoft YaHei';margin:2px 0;width:100%";
    options.forEach(function (o) {
      var op = document.createElement("option");
      op.value = String(o.v); op.textContent = o.t;
      if (String(o.v) === String(value)) op.selected = true;
      sel.appendChild(op);
    });
    sel.onchange = function () { onChange(Number(sel.value)); persist(); };
    return sel;
  }

  function buildPanel() {
    if (document.getElementById("dshParamBtn")) return;
    var host = document.getElementById("chatTools") || document.querySelector(".composer-tools");
    if (!host) return;

    var btn = document.createElement("button");
    btn.id = "dshParamBtn";
    btn.type = "button";
    btn.className = "tool-btn tool-toggle";
    btn.title = "解码参数：温度 / 重复惩罚 / 最大 token";
    btn.innerHTML = "<span>⚙ 参数</span>";

    var panel = document.createElement("div");
    panel.id = "dshParamPanel";
    panel.style.cssText = "position:fixed;right:24px;bottom:120px;z-index:99998;width:190px;display:none;" +
      "background:rgba(24,22,32,.97);border:1px solid rgba(150,120,255,.45);border-radius:10px;" +
      "padding:10px;font:12px/1.6 'Microsoft YaHei';color:#cfc7e6;box-shadow:0 10px 30px rgba(0,0,0,.5)";
    panel.innerHTML = "<div style='margin-bottom:6px;color:#efeaf7'>解码参数</div>" +
      "<div style='opacity:.75'>温度</div><div id='pTemp'></div>" +
      "<div style='opacity:.75;margin-top:4px'>重复惩罚</div><div id='pRep'></div>" +
      "<div style='opacity:.75;margin-top:4px'>3-gram 硬禁</div><div id='pNr'></div>" +
      "<div style='opacity:.75;margin-top:4px'>最大 token</div><div id='pMax'></div>" +
      "<div style='margin-top:8px;opacity:.6'>0 = 使用默认值</div>";

    document.body.appendChild(panel);
    panel.querySelector("#pTemp").appendChild(makeSelect(
      [{ v: 0, t: "默认（贪心 0）" }, { v: 0.3, t: "0.3 稳" }, { v: 0.7, t: "0.7 活" }, { v: 1.0, t: "1.0 很飘" }],
      cfg.temp, function (v) { cfg.temp = v; }));
    panel.querySelector("#pRep").appendChild(makeSelect(
      [{ v: 0, t: "默认（1.05）" }, { v: 1.15, t: "1.15" }, { v: 1.3, t: "1.3 强" }, { v: 1.5, t: "1.5 很强" }],
      cfg.rep, function (v) { cfg.rep = v; }));
    panel.querySelector("#pNr").appendChild(makeSelect(
      [{ v: 0, t: "默认（关）" }, { v: 3, t: "3（治复读）" }, { v: 4, t: "4 更严" }, { v: 5, t: "5 最严" }],
      cfg.nr, function (v) { cfg.nr = v; }));
    panel.querySelector("#pMax").appendChild(makeSelect(
      [{ v: 0, t: "默认（420）" }, { v: 120, t: "120 短" }, { v: 240, t: "240" }, { v: 420, t: "420" }, { v: 700, t: "700 长" }],
      cfg.maxTokens, function (v) { cfg.maxTokens = v; }));

    btn.onclick = function () {
      panel.style.display = panel.style.display === "none" ? "block" : "none";
    };

    var anchor = document.getElementById("dshDocBtn") || document.getElementById("thinkToggle");
    if (anchor && anchor.parentNode === host) host.insertBefore(btn, anchor.nextSibling);
    else host.appendChild(btn);
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", buildPanel);
  else buildPanel();
  setInterval(buildPanel, 1500);
})();
