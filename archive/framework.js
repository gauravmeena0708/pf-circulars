// Fills the live counts on framework.html from data/framework.json (written by scripts/build_framework.py).
// A link whose data is not built yet (data-needs) is hidden rather than shown with an empty number.
'use strict';
(function () {
  async function init() {
    let counts = {};
    try {
      const response = await fetch('data/framework.json');
      if (response.ok) counts = (await response.json()).counts || {};
    } catch { /* the page reads well without counts */ }
    document.querySelectorAll('[data-needs]').forEach(link => { link.hidden = !(link.dataset.needs in counts); });
    document.querySelectorAll('[data-count]').forEach(slot => {
      const value = counts[slot.dataset.count];
      if (value == null) {
        // Without its number the phrase reads badly: hide the link rather than print a gap.
        const link = slot.closest('a');
        if (link) link.hidden = true;
      } else {
        slot.textContent = Number(value).toLocaleString('en-IN');
      }
    });
    // Mark the layer in view in the strip at the top.
    const links = new Map([...document.querySelectorAll('.strip a')].map(a => [a.getAttribute('href').slice(1), a]));
    if ('IntersectionObserver' in window) {
      const seen = new IntersectionObserver(entries => entries.forEach(entry => {
        if (!entry.isIntersecting) return;
        links.forEach(a => a.removeAttribute('aria-current'));
        links.get(entry.target.id)?.setAttribute('aria-current', 'true');
      }), {rootMargin: '-40% 0px -55% 0px'});
      document.querySelectorAll('.layer').forEach(layer => seen.observe(layer));
    }
  }
  window.FrameworkPage = {init};
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init); else init();
})();
