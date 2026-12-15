(function () {
  "use strict";

  /* 年份 */
  document.querySelectorAll("[data-year]").forEach(function (el) {
    el.textContent = new Date().getFullYear();
  });


  /* 原生链接是默认入口；只有脚本可用时才收起另外两条路线。 */
  function setupTrails(root) {
    var bar = root.querySelector('[role="tablist"]');
    var tabs = Array.from(bar.children);
    var panels = tabs.map(function (tab) { return document.getElementById(tab.getAttribute("aria-controls")); });
    if (!tabs.length || panels.some(function (panel) { return !panel; })) return;

    function choose(index, updateUrl) {
      tabs.forEach(function (tab, i) {
        tab.tabIndex = i === index ? 0 : -1;
        tab.setAttribute("aria-selected", String(i === index));
        panels[i].hidden = i !== index;
      });
      if (updateUrl) {
        var url = new URL(location.href);
        url.hash = panels[index].id;
        replaceURL(url);
      }
    }
    function fromHash() {
      var index = panels.findIndex(function (panel) { return "#" + panel.id === location.hash; });
      choose(Math.max(0, index), false);
    }
    tabs.forEach(function (tab, i) {
      var panel = panels[i];
      panel.setAttribute("role", "tabpanel");
      panel.setAttribute("aria-labelledby", tab.id);
      panel.querySelector(".trail-name").hidden = true;
      tab.addEventListener("click", function () { choose(i, true); });
      tab.addEventListener("keydown", function (event) {
        var next;
        switch (event.key) {
          case "ArrowLeft": next = (i + tabs.length - 1) % tabs.length; break;
          case "ArrowRight": next = (i + 1) % tabs.length; break;
          case "Home": next = 0; break;
          case "End": next = tabs.length - 1; break;
          default: return;
        }
        event.preventDefault();
        choose(next, true);
        tabs[next].focus();
      });
    });
    fromHash();
    bar.hidden = false;
    window.addEventListener("hashchange", fromHash);
  }

  function replaceURL(url) {
    try { history.replaceState(history.state, "", url.href); } catch (_) { /* local preview */ }
  }

  function setupArchive(root) {
    var form = root.querySelector("form");
    var query = form.elements.q;
    var section = form.elements.section;
    var topic = form.elements.topic;
    var groups = Array.from(topic.querySelectorAll("optgroup"));
    var meta = root.querySelector(".search-meta");
    var count = meta.querySelector('[role="status"]');
    var clear = meta.querySelector("[data-clear]");
    var empty = document.querySelector("[data-no-results]");
    var years = Array.from(document.querySelectorAll(".archive-year"));
    function normalize(value) { return value.normalize("NFKC").toLowerCase().trim(); }
    var items = Array.from(document.querySelectorAll(".archive-year .post-item"), function (node) {
      return { node: node, text: normalize(node.textContent + " " + node.dataset.search) };
    });

    function updateTopics() {
      var selected = topic.value;
      // 移除不匹配的分组，避免部分移动端仍显示被隐藏的 option。
      groups.forEach(function (group) {
        if (!section.value || group.dataset.section === section.value) topic.appendChild(group);
        else group.remove();
      });
      topic.value = selected;
      if (topic.selectedIndex < 0) topic.selectedIndex = 0;
    }
    function apply(sync) {
      var terms = normalize(query.value).split(/\s+/).filter(Boolean);
      var shown = 0;
      items.forEach(function (item) {
        var data = item.node.dataset;
        var matches = (!section.value || section.value === data.section) &&
          (!topic.value || topic.value === data.topic) &&
          terms.every(function (word) { return item.text.includes(word); });
        item.node.hidden = !matches;
        if (matches) shown++;
      });
      years.forEach(function (year) { year.hidden = !year.querySelector(".post-item:not([hidden])"); });
      empty.hidden = shown !== 0;
      clear.hidden = !query.value && !section.value && !topic.value;
      count.textContent = clear.hidden ? "共 " + shown + " 篇" : "找到 " + shown + " 篇，共 " + items.length + " 篇";
      if (sync) {
        var url = new URL(location.href);
        [query, section, topic].forEach(function (control) {
          if (control.value.trim()) url.searchParams.set(control.name, control.value.trim());
          else url.searchParams.delete(control.name);
        });
        replaceURL(url);
      }
    }
    function fromURL() {
      var params = new URLSearchParams(location.search);
      query.value = params.get("q") || "";
      section.value = params.get("section") || "";
      if (section.selectedIndex < 0) section.selectedIndex = 0;
      updateTopics();
      topic.value = params.get("topic") || "";
      if (topic.selectedIndex < 0) topic.selectedIndex = 0;
      apply(false);
    }
    function reset() {
      query.value = section.value = topic.value = "";
      updateTopics();
      apply(true);
      query.focus();
    }
    form.addEventListener("submit", function (event) { event.preventDefault(); apply(true); });
    query.addEventListener("input", function (event) { if (!event.isComposing) apply(true); });
    query.addEventListener("compositionend", function () { apply(true); });
    section.addEventListener("change", function () { updateTopics(); apply(true); });
    topic.addEventListener("change", function () { apply(true); });
    clear.addEventListener("click", reset);
    window.addEventListener("popstate", fromURL);
    form.hidden = meta.hidden = false;
    fromURL();
    function focusSearch() {
      if (location.hash === "#archive-search") {
        window.requestAnimationFrame(function () { query.focus({ preventScroll: true }); });
      }
    }
    window.addEventListener("pageshow", function (event) { if (!event.persisted) focusSearch(); });
    window.addEventListener("hashchange", focusSearch);
    document.querySelector(".search-link").addEventListener("click", function (event) {
      if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
      event.preventDefault();
      root.scrollIntoView({ block: "nearest" });
      query.focus({ preventScroll: true });
    });
  }

  function setupOrder(control) {
    var list = document.querySelector(".topic-posts");
    var items = Array.from(list.children);
    function render() {
      var ordered = control.value === "first" ? items.slice().reverse() : items;
      ordered.forEach(function (item) { list.appendChild(item); });
    }
    var url = new URL(location.href);
    if (url.searchParams.get("order") === "first") control.value = "first";
    control.addEventListener("change", function () {
      var current = new URL(location.href);
      if (control.value === "first") current.searchParams.set("order", "first");
      else current.searchParams.delete("order");
      replaceURL(current);
      render();
    });
    control.hidden = false;
    render();
  }

  /* 只在本机记录上次阅读的文章和小节，不依赖登录或远端接口。 */
  var resumeKey = "redmoon-reading-v1";
  function saveReading(post, heading) {
    try {
      localStorage.setItem(resumeKey, JSON.stringify({
        url: post.dataset.url, title: post.querySelector(".post-title").textContent,
        id: heading ? heading.id : "", section: heading ? heading.textContent : ""
      }));
    } catch (_) { /* storage may be disabled */ }
  }
  function setupResume(row) {
    var link = row.querySelector("a");
    function refresh() {
      row.hidden = true;
      try {
        var item = JSON.parse(localStorage.getItem(resumeKey));
        if (!item || typeof item.title !== "string" || typeof item.url !== "string") return;
        // 正文、随文实验和论文库子页均可续读，仅接受站内路径。
        if (!/^\/(?:\d{4}\/\d{2}\/\d{2}\/[\w-]+(?:\/[\w-]+)?|papers\/[\w-]+\/library\/[\w-]+)\/$/.test(item.url)) return;
        link.href = item.url + (item.id ? "#" + encodeURIComponent(item.id) : "");
        var label = item.title + (item.section ? " · " + item.section : "");
        link.querySelector("strong").textContent = label;
        link.title = label;
        row.hidden = false;
      } catch (_) { /* malformed or blocked storage */ }
    }
    row.querySelector("button").addEventListener("click", function () {
      try { localStorage.removeItem(resumeKey); } catch (_) {}
      row.hidden = true;
      var active = document.querySelector('.trail-tabs [aria-selected="true"]');
      if (active) active.focus();
    });
    window.addEventListener("pageshow", refresh);
    window.addEventListener("storage", function (e) { if (!e.key || e.key === resumeKey) refresh(); });
    refresh();
  }
  document.querySelectorAll("[data-trails]").forEach(setupTrails);
  document.querySelectorAll("[data-resume]").forEach(setupResume);
  document.querySelectorAll(".archive-search").forEach(setupArchive);
  document.querySelectorAll("[data-sort]").forEach(setupOrder);

  /* Keep wide tables and figure notes readable without changing article Markdown. */
  var article = document.querySelector("article.post");
  if (article) {
    var prose = article.querySelector(".prose");
    article.closest("main").classList.add("reading-wrap");
    prose.querySelectorAll("table").forEach(function (table, index) {
      var wrapper = document.createElement("div");
      wrapper.className = "table-scroll";
      if (table.rows[0] && table.rows[0].cells.length >= 4) wrapper.classList.add("is-wide");
      if (table.rows[0] && table.rows[0].cells.length <= 2) wrapper.classList.add("is-compact");
      wrapper.tabIndex = 0;
      wrapper.setAttribute("role", "region");
      wrapper.setAttribute("aria-label", "表格 " + (index + 1));
      table.parentNode.insertBefore(wrapper, table);
      wrapper.appendChild(table);
    });
    prose.querySelectorAll("blockquote").forEach(function (quote) {
      var previous = quote.previousElementSibling;
      if (previous && previous.querySelector("img") && /^图\s*\d/.test(quote.textContent.trim())) {
        quote.classList.add("figure-note");
      }
    });

    var headings = Array.from(prose.querySelectorAll("h2"));
    saveReading(article, null);
    if (headings.length >= 3) {
      var sidebar = document.createElement("aside");
      sidebar.className = "post-toc";
      var details = document.createElement("details");
      var summary = document.createElement("summary");
      summary.textContent = "本文目录";
      details.appendChild(summary);
      var nav = document.createElement("nav");
      nav.setAttribute("aria-label", "文章章节");
      var list = document.createElement("ol");
      var links = headings.map(function (heading, index) {
        if (!heading.id) heading.id = "section-" + (index + 1);
        var item = document.createElement("li");
        var link = document.createElement("a");
        link.href = "#" + encodeURIComponent(heading.id);
        link.textContent = heading.textContent;
        link.addEventListener("click", function () {
          if (!desktop.matches) details.open = false;
        });
        item.appendChild(link);
        list.appendChild(item);
        return link;
      });
      nav.appendChild(list);
      details.appendChild(nav);
      sidebar.appendChild(details);
      article.insertBefore(sidebar, prose);
      article.classList.add("has-toc");
      var desktop = window.matchMedia("(min-width: 1051px)");
      details.open = desktop.matches;
      if (desktop.addEventListener) desktop.addEventListener("change", function (event) { details.open = event.matches; });

      var queued = false;
      var previous = -1;
      function markSection() {
        queued = false;
        var current = -1;
        for (var i = 0; i < headings.length; i++) {
          if (headings[i].getBoundingClientRect().top > 120) break;
          current = i;
        }
        var scroller = document.scrollingElement;
        if (scroller.scrollTop > 0 && scroller.scrollHeight - scroller.clientHeight - scroller.scrollTop <= 2) {
          current = headings.length - 1;
        }
        if (current === previous) return;
        if (previous >= 0) links[previous].removeAttribute("aria-current");
        if (current >= 0) links[current].setAttribute("aria-current", "location");
        previous = current;
        if (current >= 0) saveReading(article, headings[current]);
      }
      function scheduleSection() {
        if (queued) return;
        queued = true;
        window.requestAnimationFrame(markSection);
      }
      window.addEventListener("scroll", scheduleSection, { passive: true });
      window.addEventListener("resize", scheduleSection);
      window.addEventListener("load", scheduleSection);
      markSection();
    }
  }

  /* 签名元素：checkpoint 打字日志 */
  var el = document.getElementById("log-text");
  if (!el) return;
  var LINES = [
    "nvidia-smi --query-gpu=memory.total → 8188 MiB · 够用，开训",
    "[phase 0] LangGraph 收尾中 · miniGPT 手写进行时",
    "git push origin main   # checkpoint 已保存",
    "next: CS336 assignment 1 · BPE tokenizer from scratch",
    "loss ↓ · curiosity ↑"
  ];
  var toggle = document.querySelector(".log-toggle");
  var motion = window.matchMedia("(prefers-reduced-motion: reduce)");
  var paused = false, timer, li = 0, ci = 0, deleting = false;
  function tick() {
    if (paused || motion.matches || document.hidden) return;
    var line = LINES[li];
    ci = deleting ? Math.max(0, ci - 3) : ci + 1;
    el.textContent = line.slice(0, ci);
    var delay = deleting ? 14 : 36;
    if (ci === line.length) { deleting = true; delay = 3000; }
    if (ci === 0) { deleting = false; li = (li + 1) % LINES.length; delay = 420; }
    timer = setTimeout(tick, delay);
  }
  function updateMotion() {
    clearTimeout(timer);
    toggle.hidden = motion.matches;
    toggle.classList.toggle("is-paused", paused);
    toggle.setAttribute("aria-label", paused ? "继续日志动画" : "暂停日志动画");
    if (motion.matches) el.textContent = LINES[0];
    else tick();
  }
  toggle.addEventListener("click", function () { paused = !paused; updateMotion(); });
  if (motion.addEventListener) motion.addEventListener("change", updateMotion);
  document.addEventListener("visibilitychange", updateMotion);
  updateMotion();
})();
