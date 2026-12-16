(function () {
  // Table of contents from h2 headings in the post.
  var body = document.querySelector('.post-body');
  var tocList = document.querySelector('.toc-list');
  if (body && tocList) {
    var heads = body.querySelectorAll('h2[id]');
    heads.forEach(function (h) {
      var a = document.createElement('a');
      a.href = '#' + h.id;
      a.textContent = h.textContent;
      tocList.appendChild(a);
    });
    if (!heads.length) { var t = document.querySelector('.toc'); if (t) t.style.display = 'none'; }
    if ('IntersectionObserver' in window && heads.length) {
      var links = tocList.querySelectorAll('a');
      var io = new IntersectionObserver(function (entries) {
        entries.forEach(function (e) {
          if (e.isIntersecting) {
            links.forEach(function (l) { l.classList.toggle('is-active', l.getAttribute('href') === '#' + e.target.id); });
          }
        });
      }, { rootMargin: '-20% 0px -70% 0px' });
      heads.forEach(function (h) { io.observe(h); });
    }
  }

  // Reading progress bar.
  var bar = document.querySelector('.reading-progress span');
  if (bar && body) {
    var hero = document.querySelector('.post-hero');
    var stage = hero && getComputedStyle(hero).getPropertyValue('--stage');
    if (stage) bar.style.background = stage;
    var onScroll = function () {
      var r = body.getBoundingClientRect();
      var total = r.height - window.innerHeight * 0.6;
      var done = Math.min(Math.max(-r.top / total, 0), 1);
      bar.style.width = (done * 100).toFixed(1) + '%';
    };
    window.addEventListener('scroll', onScroll, { passive: true });
    onScroll();
  }

  // Mermaid diagrams: ```mermaid code blocks become rendered diagrams.
  var blocks = document.querySelectorAll('pre code.language-mermaid, div.language-mermaid pre code');
  if (blocks.length) {
    blocks.forEach(function (code) {
      var wrap = code.closest('div.language-mermaid') || code.parentElement;
      var fig = document.createElement('div');
      fig.className = 'diagram';
      var m = document.createElement('div');
      m.className = 'mermaid';
      m.textContent = code.textContent;
      fig.appendChild(m);
      var next = wrap.nextElementSibling;
      if (next && next.classList.contains('diagram-caption')) { fig.appendChild(next); }
      wrap.replaceWith(fig);
    });
    var s = document.createElement('script');
    s.src = 'https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.min.js';
    s.onload = function () {
      window.mermaid.initialize({
        startOnLoad: false,
        theme: 'base',
        themeVariables: {
          fontFamily: 'Schibsted Grotesk, system-ui, sans-serif',
          fontSize: '15px',
          primaryColor: '#e9edff',
          primaryBorderColor: '#2546f5',
          primaryTextColor: '#142033',
          lineColor: '#5a6a80',
          secondaryColor: '#e7f6f1',
          tertiaryColor: '#fdecef'
        },
        flowchart: { curve: 'basis', htmlLabels: true }
      });
      window.mermaid.run({ querySelector: '.mermaid' });
    };
    document.head.appendChild(s);
  }
})();
