/* 附件入库（2026-11-18）
 * - 给每个浏览器分配一个 session id（localStorage），聊天请求自动带上
 * - 新增「文档入库」按钮：选文件 → base64 → POST /v1/kb/ingest → toast
 * - 上传内容只对当前会话可见（临时库，6 小时后自动过期）
 */
(function () {
  var ADAPTER = (window.DSH_ADAPTER || "http://127.0.0.1:8768");
  var KEY = "oss_upload_session";
  var sid = localStorage.getItem(KEY);
  if (!sid) {
    sid = "s-" + Math.random().toString(36).slice(2, 10) + Date.now().toString(36);
    localStorage.setItem(KEY, sid);
  }

  //: 1) 聊天请求带上 session（只补 JSON body，不动流式响应）
  var origFetch = window.fetch.bind(window);
  window.fetch = function (input, init) {
    try {
      var url = typeof input === "string" ? input : (input && input.url) || "";
      if (/\/api\/(chat|chat\/stream|agent)/.test(url) && init && typeof init.body === "string") {
        var obj = JSON.parse(init.body);
        if (obj && typeof obj === "object" && !("session" in obj)) obj.session = sid;
        init = Object.assign({}, init, { body: JSON.stringify(obj) });
      }
    } catch (e) { /* 保底：解析失败就原样发 */ }
    return origFetch(input, init);
  };

  function toast(text) {
    var el = document.getElementById("dshDocToast");
    if (!el) {
      el = document.createElement("div");
      el.id = "dshDocToast";
      el.style.cssText = "position:fixed;left:50%;top:14%;transform:translateX(-50%);z-index:99999;" +
        "background:rgba(24,22,32,.95);color:#efeaf7;padding:10px 16px;border-radius:10px;" +
        "font:13px/1.6 'Microsoft YaHei',sans-serif;border:1px solid rgba(150,120,255,.45);" +
        "box-shadow:0 8px 30px rgba(0,0,0,.45);max-width:70vw";
      document.body.appendChild(el);
    }
    el.textContent = text;
    el.style.opacity = "1";
    clearTimeout(el._t);
    el._t = setTimeout(function () { el.style.opacity = "0"; }, 4200);
  }

  function readB64(file) {
    return new Promise(function (resolve, reject) {
      var fr = new FileReader();
      fr.onload = function () { resolve(String(fr.result).split(",")[1] || ""); };
      fr.onerror = reject;
      fr.readAsDataURL(file);
    });
  }

  function ingest(name, b64, displayName) {
    return origFetch(ADAPTER + "/v1/kb/ingest", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name: name, session: sid, content_b64: b64 })
    }).then(function (r) { return r.json(); }).then(function (j) {
      if (j && j.ok) toast("已入库 " + j.chunks + " 段（" + (displayName || name) + "）——现在可以就它提问了");
      else toast("入库失败：" + ((j && j.error) || "未知原因"));
    });
  }

  function extractPptx(file) {
    toast("正在解析 PPT：" + file.name + " …");
    return origFetch("/api/extract/pptx", {
      method: "POST",
      headers: {
        "Content-Type": "application/octet-stream",
        "X-File-Name": encodeURIComponent(file.name)
      },
      body: file
    }).then(function (r) {
      return r.json().then(function (j) {
        if (!r.ok) throw new Error((j && j.error) || ("HTTP " + r.status));
        return j;
      });
    }).then(function (j) {
      var text = String(j.text || "");
      if (!text) throw new Error("PPT 里没有可提取文字");
      toast("已提取 " + (j.slides || "?") + " 页，正在入库…");
      return readB64(new Blob([text], { type: "text/plain" })).then(function (b64) {
        return ingest(file.name.replace(/\.pptx$/i, ".txt"), b64, file.name);
      });
    });
  }

  function upload(file) {
    if (/\.ppt$/i.test(file.name)) {
      toast("旧版 .ppt 不支持，请先另存为 .pptx");
      return;
    }
    var run = /\.pptx$/i.test(file.name)
      ? extractPptx(file)
      : (toast("正在解析并入库：" + file.name + " …"), readB64(file).then(function (b64) {
          return ingest(file.name, b64, file.name);
        }));
    run.catch(function (e) { toast("入库失败：" + e.message); });
  }

  function addButton() {
    if (document.getElementById("dshDocBtn")) return;
    var host = document.getElementById("chatTools") || document.querySelector(".composer-tools");
    if (!host) return;
    var btn = document.createElement("button");
    btn.id = "dshDocBtn";
    btn.type = "button";
    btn.className = "tool-btn tool-toggle";     //: 复用「长答模式」的按钮样式，天然并排
    btn.title = "文档入库（pdf/docx/xlsx/pptx/图片）";
    btn.innerHTML = "<span>📄 文档入库</span>";
    var anchor = document.getElementById("thinkToggle");
    if (anchor && anchor.parentNode === host) {
      host.insertBefore(btn, anchor.nextSibling);
    } else {
      host.appendChild(btn);
    }
    var input = document.createElement("input");
    input.type = "file";
    input.accept = ".pdf,.docx,.xlsx,.xlsm,.pptx,.txt,.md,.csv,.png,.jpg,.jpeg,.bmp,.webp";
    input.style.display = "none";
    input.onchange = function () { if (input.files && input.files[0]) upload(input.files[0]); };
    btn.onclick = function () { input.click(); };
    host.appendChild(input);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", addButton);
  } else {
    addButton();
  }
  setInterval(addButton, 1500);
})();
