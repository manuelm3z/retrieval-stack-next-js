# Deployment

The demo is a static Vite build deployed to Cloudflare Pages Free. Models run
in the browser; there is no retrieval server.

## Cloudflare Pages Free limits (verified 2026-12-29)

Checked against the Cloudflare Pages limits documentation
(<https://developers.cloudflare.com/pages/platform/limits/>) and the
Cloudflare Pages pricing page:

| Limit | Free plan |
| --- | --- |
| Builds | 1 concurrent build, 500 builds per month; builds time out after 20 minutes |
| Files per site | 20,000 |
| Maximum single file | 25 MiB |
| Custom domains | 100 per project |
| Projects per account | 100 |
| Deployment retention | 30 days or the 100 most recent deployments |
| Static asset requests and bandwidth | No additional charge on the Free plan |

Cloudflare Pages Free does not require a payment card; paid plans are optional
and not needed here. No metered service is enabled.

## Model delivery

- Dense query model: `Xenova/multilingual-e5-small` at revision
  `761b726dd34fb83930e26aab4e9ac3899aa1fa78`, `dtype: "q8"` (about 120 MB),
  downloaded by `transformers.js` from the Hugging Face CDN on first query.
- Optional reranker: `Horizon-Labs/multilingual-reranker-small` at revision
  `71cee4be46041e0d204350b57189e5903fe735e1`, `dtype: "q8"` (about 290 MB),
  downloaded from the Hugging Face CDN only when the user enables reranking.
- ONNX runtime wasm and loader files are fetched from the jsDelivr CDN by
  `transformers.js`. The Vite build removes the unused local 28 MiB wasm copy
  (see `web/vite.config.ts`) so every static asset stays under 25 MiB.

Weights are never served from the Pages host and no API keys are needed in
the browser.

## Build

From the repository root:

```sh
cd web
pnpm install --frozen-lockfile
pnpm run build
```

Output directory: `web/dist`. It contains `index.html`, hashed JS/CSS in
`assets/`, and the generated artifacts in `artifacts/`. Total output is about
19 MB, with the largest file `artifacts/dense.json` at 8,026,478 bytes. The
browser loads `artifacts/manifest.json` and the five artifact files at startup;
no corpus checkout is needed at runtime.

Local checks:

```sh
pnpm run lint
pnpm run typecheck
pnpm test
pnpm run preview
```

## Deploy with GitHub Actions (on release)

`.github/workflows/deploy.yml` runs when a GitHub Release is **published**
(`on: release: types: [published]`). It does not run on merge to `main`.

Setup once:

1. Create a Cloudflare account (no card required for the Free plan).
2. Create the Pages project once, either in the dashboard with direct upload
   (name `retrieval-stack`) or with Wrangler:

   ```sh
   npx wrangler login
   npx wrangler pages project create retrieval-stack --production-branch=main
   ```

3. Create a Cloudflare API token with the **Cloudflare Pages: Edit** permission
   and add these repository secrets under Settings → Secrets and variables →
   Actions:
   - `CLOUDFLARE_API_TOKEN`
   - `CLOUDFLARE_ACCOUNT_ID`

Then publish a GitHub Release from the commit you want live. The workflow
checks out that release tag, runs `pnpm install --frozen-lockfile` and `pnpm run build` in `web/`, and
runs `wrangler pages deploy dist --project-name=retrieval-stack --branch=main`.
The `--branch=main` value makes the deployment the production deployment.

Manual alternative (no GitHub Actions):

```sh
cd web
pnpm install --frozen-lockfile
pnpm run build
pnpm dlx wrangler pages deploy dist --project-name=retrieval-stack --branch=main
```

## Publishing constraints

- Attribution: `web/src/content/attribution.ts` carries the MIT notice,
  copyright line, source link at the pinned commit and license link; the app
  shows them in both languages. Chunks include documentation excerpts, which
  MIT permits with those notices. See `docs/corpus.md` and
  `docs/artifact-schema.md`.
- Size: artifacts total 17,056,791 bytes and the build is ~19 MB, under the
  20,000-file and 25 MiB-per-file Free limits.
- Cost: only static files and external CDN model/runtime downloads; no
  billing setup.

## Smoke checklist

Verified locally on 2026-12-29:

- [x] `pnpm run lint`, `pnpm run typecheck`, `pnpm test` (56 tests) and
  `pnpm run build` pass.
- [x] Component tests cover language switching, query submission, empty and
  no-result states, embedding-model failure with BM25 still shown, optional
  reranker, metrics table and visible attribution.
- [x] The static build contains all artifacts and no asset over 25 MiB.

Not verified in this session (needs Cloudflare credentials and a real
browser):

- [ ] Published site loads from the Pages URL.
- [ ] Both interface languages switch in the deployed site.
- [ ] BM25 works before the embedding model loads.
- [ ] Dense and hybrid results appear after the browser model loads.
- [ ] The optional reranker loads and reranks.
- [ ] Metrics table, source links and attribution render in the deployed site.

Run this checklist after the first release deployment. Browser model download
and query latency have not been measured in a real browser yet.
