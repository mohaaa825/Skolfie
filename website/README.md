# Skolfie website

Static site for schools and investors, published to GitHub Pages by
`.github/workflows/pages.yml` on every push to `main` that touches `website/`
(one-time setup: repo Settings → Pages → Source: GitHub Actions).

## Pages

| File | Page |
|---|---|
| `index.html` | Home: hero, example texts, how it works, principles, limits, pilot |
| `how-it-works.html` | The readers, result states, length and language, limits, testing |
| `schools.html` | Founding-school pilot and school FAQ |
| `privacy.html` | Privacy today and before schools (marked Draft) |
| `contact.html` | Pilot interest form (builds an email; nothing is posted to a server) |

The header and footer are repeated in every page; change them in all five.

## Settings

`config.js` holds `contactEmail` and `appUrl`, both empty by default.
Set `contactEmail` before launch, or the form can only show text to copy.
Only set `appUrl` to a checker that is safe for real student texts.

## Brand

From the brand book (round 4): Playfair Display for headlines and the
wordmark, Inter Tight for text, white/ink with one yellow (#FFD50B) used only
for highlights and the main control. Results are shown in four states, in
ink, never as a percentage. Fonts are self-hosted under the SIL Open Font
License (`assets/fonts/`).

`assets/logo.svg` is the outlined Playfair wordmark, `assets/icon.svg` and
`assets/mark.svg` the pen-ring mark. The photos in `assets/photos/` are
generated film-style stand-ins; replace them with real analogue photos under
the same names (keep each under 400 KB). No faces of real pupils.

## Claims

Website claims go through the board review first. No accuracy numbers until
new results with error margins are published; no customer logos or quotes.
