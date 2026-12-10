# Publish the project on GitHub

This folder is the repository root. Upload **its contents**, not the parent research directory.

## 1. Create a repository

On GitHub, create a repository with your chosen name, for example `DC-GRPO`. Review the contents before making it public:

- The private manuscript is not included.
- No checkpoints, raw benchmark text, credentials, or third-party reference papers are included.
- Notebook outputs are cleared. Source code is preserved, including documented historical portability/resume caveats.
- No code/content license has been assigned on your behalf.

## 2. Upload

From inside this folder:

```bash
git init
git add .
git commit -m "Add DC-GRPO research project and reproducibility release"
git branch -M main
# Set the URL to the repository YOU created:
git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
git push -u origin main
```

The placeholders above are instructions, not site links. There are no guessed repository URLs in the website.

## 3. Enable GitHub Pages

1. Open **Settings → Pages**.
2. Set **Build and deployment → Source → GitHub Actions**.
3. Open **Actions → Deploy research page → Run workflow** if the first push has already happened.
4. After the deployment succeeds, use the URL shown in the workflow/deployment.

The workflow runs on pushes to `main` and `master`, and can be triggered manually. If you use another default branch, update the branch filter.

The whole **public release folder** is the Pages artifact. The website intentionally omits the code section and source-download links, but notebooks/modules are retained in the package. Hiding those links is not access control: the files remain accessible through GitHub and their direct URLs. All relative website URLs also work when hosted under a repository subpath.

Alternatively, deploy from a branch using `main` and `/(root)`; `.nojekyll` prevents Jekyll processing. Choose one deployment approach, not two competing workflows.

## 4. Finish the GitHub presentation

- Add the deployed page URL to the repository **About → Website** field.
- Suggested description: “Semantic-consensus-conditioned GRPO: method, audited evidence, and reproducibility checks for low-resource MT. Paper in preparation.”
- Suggested topics: `reinforcement-learning`, `grpo`, `machine-translation`, `uncertainty-estimation`, `reproducible-research`, `low-resource-nlp`.
- GitHub renders an HTML file link as a source view, not a live site. After deployment, add the live Pages URL near the top of the README.
- Optionally upload a raster screenshot as the repository social preview. The bundled SVG social card is a reusable design asset, but some social crawlers do not render SVG or resolve relative Open Graph image URLs. After the public URL is known, use an absolute PNG URL for consistent social sharing.
- Choose licenses only after confirming the authors' and institution's requirements.

## Local preview

Double-click `index.html`, or serve the folder:

```bash
python3 -m http.server 8000 --bind 127.0.0.1
```

Open `http://127.0.0.1:8000`. Stop the local server with Ctrl+C.

No Node.js, npm, framework, CDN, tracking, cookies, or build step is required. Fonts (Mona Sans, Inter, Plus Jakarta Sans, Monaspace Neon) are self-hosted variable WOFF2 files in `assets/fonts/` under the SIL Open Font License, so the page makes no third-party font requests.

The light/dark toggle uses local storage only to remember the color preference; there is no analytics or user tracking. Without a saved preference the page follows the system theme. If storage is blocked, the toggle still works for the current visit and logs a warning. A global pause control and the system reduced-motion preference stop the automatic demonstration and decorative animations. Every finding has an automatic figure reveal when it enters the viewport; the claim text and final numeric labels do not count upward or change during those reveals.

## Updating the research

1. Update the underlying source result artifacts.
2. Regenerate the chart data with `python3 tools/build_research_data.py`, then update the rounded headline text and the evidence ledger together.
3. Keep training-seed uncertainty separate from decoding-seed uncertainty.
4. Retain the current limitations unless new evidence actually resolves them.
5. Update publication status only when it changes. Add a public manuscript or DOI only with author approval.

The target journal's scope informs the research-first presentation; its name and branding are not used to imply submission, acceptance, or endorsement.
