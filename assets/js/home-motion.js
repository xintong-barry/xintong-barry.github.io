// Homepage motion. Blocks fade up into place the first time they scroll into
// the window and then stay put, so scrolling back up to reread something never
// makes it vanish; the hero text fades and the snow scene drifts slower than
// the page as you scroll past it.
//
// Runs only when <html> has the home-motion class, which an inline script in
// _layouts/about.liquid adds unless the reader prefers reduced motion. That
// script removes the class again if this file never runs, so nothing can
// stay hidden.
(function () {
  "use strict";
  window.__homeMotion = true;
  var root = document.documentElement;
  var home = document.querySelector(".optical-home");
  if (!home || !root.classList.contains("home-motion")) return;

  // Keep in step with the motion section of _sass/_homepage.scss.
  var selector = [
    ".hero-scene",
    ".section-heading",
    ".section-quote",
    ".research-overview > p",
    ".research-map",
    ".research-directions > li",
    ".publications ol.bibliography > li",
    ".news tr",
    ".personal-note",
  ].join(",");

  // The first screen (name, portrait, bio) is there from the first paint;
  // only the snow scene redraws in. Everything below arrives as you reach it.

  var observer = new IntersectionObserver(
    function (entries) {
      entries.forEach(function (entry) {
        var el = entry.target;
        if (entry.isIntersecting) {
          el.classList.add("is-visible");
          el.removeAttribute("data-side");
          observer.unobserve(el);
        } else if (entry.boundingClientRect.top < 0) {
          // Starts above the window (a jump link or restored scroll): when it
          // comes into view, slide it down from above, not up from below.
          el.setAttribute("data-side", "above");
        }
      });
    },
    { rootMargin: "0px 0px -6% 0px", threshold: 0.1 }
  );
  home.querySelectorAll(selector).forEach(function (el) {
    observer.observe(el);
  });

  // Hero parallax, in whole landscape pixels so the pixel art stays crisp.
  var hero = home.querySelector(".about-hero");
  var scene = home.querySelector(".hero-scene");
  var sceneImg = scene && scene.querySelector("img");
  var copy = home.querySelector(".hero-copy");
  var wide = window.matchMedia("(min-width: 720px)");
  var queued = false;

  function frame() {
    queued = false;
    var height = hero.offsetHeight;
    var y = Math.min(window.scrollY, height * 1.5);
    if (wide.matches) {
      var px = sceneImg.offsetWidth / 360;
      scene.style.translate = "0 " + Math.round((y * 0.22) / px) * px + "px";
    } else {
      scene.style.translate = "";
    }
    copy.style.opacity = Math.max(0, 1 - y / (height * 0.85)).toFixed(3);
    copy.style.translate = "0 " + Math.round(y * 0.1) + "px";
  }

  if (hero && scene && sceneImg && copy) {
    window.addEventListener(
      "scroll",
      function () {
        if (!queued) {
          queued = true;
          window.requestAnimationFrame(frame);
        }
      },
      { passive: true }
    );
    frame();
  }
})();
