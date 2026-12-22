/* RAG-Course-Tutor 展示页交互 —— 无依赖、渐进增强 */
(function () {
  "use strict";

  var doc = document;
  var $ = function (sel, root) { return (root || doc).querySelector(sel); };
  var $$ = function (sel, root) { return Array.prototype.slice.call((root || doc).querySelectorAll(sel)); };

  /* ---------- 导航：滚动阴影 ---------- */
  var header = $("#siteHeader");
  var onScroll = function () {
    if (header) header.classList.toggle("scrolled", window.scrollY > 8);
  };
  window.addEventListener("scroll", onScroll, { passive: true });
  onScroll();

  /* ---------- 导航：移动端菜单 ---------- */
  var menuBtn = $("#menuBtn");
  var navLinks = $("#navLinks");
  var setMenu = function (open) {
    if (!menuBtn || !navLinks) return;
    navLinks.classList.toggle("open", open);
    menuBtn.setAttribute("aria-expanded", open ? "true" : "false");
    menuBtn.setAttribute("aria-label", open ? "关闭菜单" : "打开菜单");
    var icon = $("use", menuBtn);
    if (icon) icon.setAttribute("href", open ? "#i-close" : "#i-menu");
  };
  if (menuBtn && navLinks) {
    menuBtn.addEventListener("click", function () {
      setMenu(!navLinks.classList.contains("open"));
    });
    $$("a", navLinks).forEach(function (a) {
      a.addEventListener("click", function () { setMenu(false); });
    });
    doc.addEventListener("click", function (e) {
      if (!navLinks.classList.contains("open")) return;
      if (navLinks.contains(e.target) || menuBtn.contains(e.target)) return;
      setMenu(false);
    });
    window.addEventListener("resize", function () {
      if (window.innerWidth > 960) setMenu(false);
    });
  }

  /* ---------- 进场动画 ---------- */
  var reveals = $$(".reveal");
  if ("IntersectionObserver" in window && !window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        if (entry.isIntersecting) {
          entry.target.classList.add("in");
          io.unobserve(entry.target);
        }
      });
    }, { threshold: 0.06, rootMargin: "0px 0px -36px 0px" });
    reveals.forEach(function (el) { io.observe(el); });
  } else {
    reveals.forEach(function (el) { el.classList.add("in"); });
  }

  /* ---------- 当前区块高亮 ---------- */
  var sections = ["features", "preview", "method", "quickstart", "deploy"].map(function (id) {
    return doc.getElementById(id);
  }).filter(Boolean);
  var navAnchors = $$('#navLinks a[href^="#"]');
  if (sections.length) {
    var updateSpy = function () {
      var probe = window.scrollY + 140;
      var current = null;
      sections.forEach(function (s) {
        if (s.offsetTop <= probe) current = s;
      });
      navAnchors.forEach(function (a) {
        a.classList.toggle("active", !!current && a.getAttribute("href") === "#" + current.id);
      });
    };
    window.addEventListener("scroll", updateSpy, { passive: true });
    window.addEventListener("resize", updateSpy);
    updateSpy();
  }

  /* ---------- 截图 Lightbox ---------- */
  var lightbox = $("#lightbox");
  var lightboxImg = $("#lightboxImg");
  var lightboxCap = $("#lightboxCap");
  var lightboxClose = $("#lightboxClose");
  var lastFocus = null;

  var openLightbox = function (figure) {
    if (!lightbox || !lightboxImg) return;
    var img = $("img", figure);
    if (!img) return;
    lastFocus = doc.activeElement;
    lightboxImg.src = img.currentSrc || img.src;
    lightboxImg.alt = img.alt || "";
    if (lightboxCap) lightboxCap.textContent = figure.getAttribute("data-caption") || img.alt || "";
    lightbox.hidden = false;
    doc.body.classList.add("lightbox-open");
    if (lightboxClose) lightboxClose.focus();
  };
  var closeLightbox = function () {
    if (!lightbox || lightbox.hidden) return;
    lightbox.hidden = true;
    doc.body.classList.remove("lightbox-open");
    if (lightboxImg) lightboxImg.removeAttribute("src");
    if (lastFocus && typeof lastFocus.focus === "function") lastFocus.focus();
  };

  $$(".shot-btn").forEach(function (btn) {
    btn.addEventListener("click", function () {
      var figure = btn.closest("figure");
      if (figure) openLightbox(figure);
    });
  });
  if (lightbox) {
    lightbox.addEventListener("click", function (e) {
      if (e.target === lightbox || e.target === $(".lightbox-figure", lightbox)) closeLightbox();
    });
  }
  if (lightboxClose) lightboxClose.addEventListener("click", closeLightbox);
  doc.addEventListener("keydown", function (e) {
    if (e.key === "Escape") {
      closeLightbox();
      setMenu(false);
    }
  });

  /* ---------- 复制启动命令 ---------- */
  var copyBtn = $("#copyBtn");
  var codeBlock = $("#codeBlock");
  if (copyBtn && codeBlock) {
    var label = $("span", copyBtn);
    var iconUse = $("use", copyBtn);
    var resetTimer = null;

    var fallbackCopy = function (text) {
      var ta = doc.createElement("textarea");
      ta.value = text;
      ta.setAttribute("readonly", "");
      ta.style.position = "fixed";
      ta.style.top = "-1000px";
      ta.style.opacity = "0";
      doc.body.appendChild(ta);
      ta.select();
      var ok = false;
      try { ok = doc.execCommand("copy"); } catch (err) { ok = false; }
      doc.body.removeChild(ta);
      return ok;
    };

    var done = function (ok) {
      copyBtn.classList.toggle("copied", ok);
      if (label) label.textContent = ok ? "已复制" : "复制失败";
      if (iconUse) iconUse.setAttribute("href", ok ? "#i-check" : "#i-copy");
      if (resetTimer) window.clearTimeout(resetTimer);
      resetTimer = window.setTimeout(function () {
        copyBtn.classList.remove("copied");
        if (label) label.textContent = "复制";
        if (iconUse) iconUse.setAttribute("href", "#i-copy");
      }, 2000);
    };

    copyBtn.addEventListener("click", function () {
      // 去掉每行行首的 "$ " 提示符，只复制可执行命令
      var text = codeBlock.innerText.replace(/^\$\s?/gm, "").trim();
      if (navigator.clipboard && window.isSecureContext) {
        // 剪贴板权限被拒或回调挂起时，回退到 execCommand，保证按钮状态一定有反馈
        var settled = false;
        var fallbackTimer = window.setTimeout(function () {
          if (settled) return;
          settled = true;
          done(fallbackCopy(text));
        }, 700);
        navigator.clipboard.writeText(text).then(function () {
          if (settled) return;
          settled = true;
          window.clearTimeout(fallbackTimer);
          done(true);
        }, function () {
          if (settled) return;
          settled = true;
          window.clearTimeout(fallbackTimer);
          done(fallbackCopy(text));
        });
      } else {
        done(fallbackCopy(text));
      }
    });
  }

  /* ---------- 页脚年份 ---------- */
  var yearEl = $("#year");
  if (yearEl) yearEl.textContent = String(new Date().getFullYear());
})();
