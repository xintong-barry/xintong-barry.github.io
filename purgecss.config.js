module.exports = {
  content: ["_site/**/*.html", "_site/**/*.js"],
  css: ["_site/assets/css/*.css"],
  output: "_site/assets/css/",
  skippedContentGlobs: ["_site/assets/**/*.html"],
  // PhotoSwipe adds its .pswp elements at run time (_sass/_photos.scss).
  safelist: { greedy: [/pswp/] },
};
