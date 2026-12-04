# VLD-WAM project page

A static project page with no frontend build step. All videos, VLD visualizations,
and images used by the page are included in `assets/`. No GPU, model weights,
datasets, or training environment are required.

## Local preview

After cloning the repository, run from the repository root:

```bash
python3 docs/preview.py
```

Open <http://127.0.0.1:8000/>. Only the Python 3 standard library and a modern browser
are required. If the port is in use, add `--port 8001`. The preview server supports
video seeking and chapter navigation.

## Page files

- `index.html`: page content, results, authors, external links, and BibTeX.
- `assets/css/site.css`, `assets/css/research.css`: styles and responsive layouts.
- `assets/js/site.js`: video chapters, VLD teacher/task selection, rollouts, and result switching.
- `assets/images/`, `assets/videos/`: final media used by the page.
- `preview.py`: local preview server.
- `.nojekyll`: enables direct static publishing without Jekyll processing.
