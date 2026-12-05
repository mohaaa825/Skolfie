# Skolfie website

A static landing page for teachers and schools (plain HTML, CSS and JS; no build step).
Look: calm and almost monochrome, in the spirit of vesence.com without copying it. Near-black
serif headlines (Source Serif 4, regular weight) with a grey lead-in, a plain sans for everything
else, warm grey panels, black main buttons. Baby blue and pink appear only inside the product
demo (human / AI signals) and in the logo dot, matching `THEME_TOKENS` in `skolfie/app/gradio_app.py`.

- `index.html` page, `styles.css` look, `main.js` menu/links/reveal, `demo.js` product demo, `config.js` settings.
- **First screen:** headline, one grey sentence and two buttons on plain white; nothing else.
- **Logo:** `assets/logo.svg` (nav, footer), `assets/icon.svg` (favicon; the S turns white in dark
  mode) and `assets/apple-touch-icon.png` (180 px), traced from the owner's S. artwork.
- **Product demo:** a ~50 s live UI animation just below the first screen, on a warm grey panel (`demo.js`, HTML in the `.demo` figure).
  One running example (Maya's climate essay, class 9B) in 10 chapters, each with one caption lit word
  by word; chapter progress bar (click a chapter to jump), play/pause, cursor, and a blurred end frame
  with "Watch again" + "Request access". Chapters, timings and captions are the `CH` list in `demo.js`.
  It autoplays only while on screen; with reduced motion it shows a still frame and waits for play.
  Keep captions true to the product: update the accuracy card and the "coming soon" tag on
  highlights when the app changes.
- **Tone and detail:** the page speaks for teachers who trust their students: it frames Skolfie
  as a fair second look, not a hunt for cheaters. "How it works" describes the four steps a
  teacher takes, not the detector's internals (model names, feature sets); keep it that way.
- **Link the checker:** set `appUrl` in `config.js` to the app link (for example the Gradio
  share link from `notebooks/app.ipynb`, or your own server). Until it is set, the checker buttons
  read "Request access"; once it is set they switch to their `data-live-label` ("Open the
  checker" / "Check a text") and open the app.
- **Contact:** set `contactEmail` in `config.js`. Then "Request access" opens an email to that
  address; without it, those buttons scroll to the "Try Skolfie" section, which has no way to reach you.
- **Fonts:** headlines in Source Serif 4 (Google Fonts). Body text in Neue Montreal, like vesence.com. It's a commercial font from Pangram Pangram
  (free for personal use only), so it isn't bundled; the site falls back to Hanken Grotesk, a
  free look-alike. After buying a web licence, put the files in `assets/fonts/` and add an
  `@font-face { font-family: "Neue Montreal"; src: url(assets/fonts/NeueMontreal-Regular.woff2) format("woff2"); font-weight: 400; }`
  (plus one for Medium, weight 500) at the top of `styles.css`.
- **Background photos:** `try-harbour.jpg` (behind the "Try Skolfie" card), with a `-sm` version
  for phones, is a painting supplied by the site owner. `aerial-*.jpg` are three crops of an aerial
  Stockholm painting (also supplied) on the who-it's-for cards. Keep each file under 400 KB. The
  earlier landing-page painting (`hero-blossom.jpg`) is in the git history if it is ever needed.
- **Motion:** kept quiet on purpose, since this is a tool schools need to trust: short fade-ins
  as sections come into view, plus the product demo. No hover lifts, button shine, drifting or
  parallax photos, or counting numbers. All motion switches off for visitors who ask their device
  for reduced motion (the demo then shows a still frame and waits for play).
- **Preview locally:** `python -m http.server -d website 8000`, then open http://localhost:8000.
- **Publish:** GitHub Pages via `.github/workflows/pages.yml`. Once: Settings -> Pages ->
  Source "GitHub Actions". Each push to `main` that touches `website/` redeploys.

The numbers on the page come from the 8 Nov 2026 models (`My Drive/skolfie/reports_modern/`);
update them after a retrain.
