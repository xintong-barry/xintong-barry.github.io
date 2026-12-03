---
permalink: /assets/js/photos-lightbox.js
---
// Full-screen viewer for the photo series pages (_layouts/photo-series.liquid),
// on the site's paper colour; styled in _sass/_photos.scss.
import PhotoSwipeLightbox from "{{ site.third_party_libraries.photoswipe-lightbox.url.js }}";
import PhotoSwipe from "{{ site.third_party_libraries.photoswipe.url.js }}";

const lightbox = new PhotoSwipeLightbox({
  gallery: ".photo-rows",
  children: "a",
  pswpModule: PhotoSwipe,
  bgOpacity: 1,
  wheelToZoom: true,
  paddingFn: (viewport) => (viewport.x < 720 ? { top: 56, bottom: 56, left: 0, right: 0 } : { top: 64, bottom: 64, left: 72, right: 72 }),
});
lightbox.init();
