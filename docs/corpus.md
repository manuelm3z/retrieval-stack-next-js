# Pinned corpus

## Source and revision

- Upstream repository: <https://github.com/vercel/next.js>
- Documentation directory: `docs/` (MDX)
- Pinned commit SHA: `038bada18562e9fbc3485306c97cfda058c8496e`
- Commit date: 2026-12-29
- Recorded revision file: `data/corpus-revision.txt`
- Local checkout destination: `data/corpus/` (ignored by Git)
- Checkout contents: `docs/` and `license.md` only, fetched as a sparse Git checkout
- MDX files at this revision: 492

The checkout contains only documentation MDX files and the upstream license file.
Nothing under `data/corpus/` is committed to this repository.

## Tooling versions verified on 2026-12-29

- `uv` 0.14.0, installed with the official installer: <https://docs.astral.sh/uv/getting-started/installation/>
- Python 3.12.16, pinned in `pipeline/.python-version` and managed by `uv`
- `requires-python = ">=3.12"` in `pipeline/pyproject.toml`

Why Python 3.12 is the floor: current `sentence-transformers` 6.3.0 requires
Python >= 3.10 and `torch` 2.16.0 requires Python >= 3.11; 3.12 has broad wheel
support for the later retrieval phases. Pytest 9.2.0 requires Python >= 3.10.
`pipeline/uv.lock` is committed and must be used with `uv sync --locked`.

## Reproduce the checkout

Install `uv` if it is not available (this installs to `~/.local/bin`):

```sh
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
```

From the repository root, install the locked Python environment and check out
the recorded revision:

```sh
cd pipeline
uv sync --locked
uv run python -c "from pathlib import Path; from retrieval_stack.corpus import read_corpus_revision, sync_corpus; root = Path('..').resolve(); sync_corpus('https://github.com/vercel/next.js.git', read_corpus_revision(root / 'data' / 'corpus-revision.txt'), root / 'data' / 'corpus')"
```

Verify the local checkout is exactly the recorded revision:

```sh
git -C ../data/corpus rev-parse HEAD
# expected: 038bada18562e9fbc3485306c97cfda058c8496e
```

List the checked-out MDX pages:

```sh
uv run python -c "from pathlib import Path; from retrieval_stack.corpus import list_mdx_files; files = list_mdx_files(Path('../data/corpus')); print(len(files)); print(files[0]); print(files[-1])"
# expected: 492, then docs/01-app/01-getting-started/01-installation.mdx and docs/index.mdx
```

Run the corpus tests:

```sh
uv run pytest -q
# expected: all corpus tests pass
```

`sync_corpus` reuses an existing checkout, restores tracked local edits, checks
out the exact SHA requested, and fails if the resulting `HEAD` does not match.
It refuses a malformed SHA, an unknown revision, and a non-Git destination.

## License and attribution review

Verified at the pinned commit using repository files and official project
sources:

- Repository root [`license.md`](https://github.com/vercel/next.js/blob/038bada18562e9fbc3485306c97cfda058c8496e/license.md):
  MIT License, `Copyright (c) 2025 Vercel, Inc.`
- [`packages/next/package.json`](https://github.com/vercel/next.js/blob/038bada18562e9fbc3485306c97cfda058c8496e/packages/next/package.json)
  declares `"license": "MIT"`.
- No separate license or attribution file exists under `docs/` at this
  revision, and the documentation contribution guide points to the same
  public `vercel/next.js` repository as the docs source:
  <https://github.com/vercel/next.js/tree/038bada18562e9fbc3485306c97cfda058c8496e/docs>
- Vercel's open-source commitment page: <https://vercel.com/oss>

### Terms recorded

- License name: MIT.
- Copyright notice required in copies or substantial portions:
  `Copyright (c) 2025 Vercel, Inc.`
- Permission notice required in copies or substantial portions: the full MIT
  permission and warranty notice from the repository `license.md`.
- Allowed redistribution: use, copy, modify, merge, publish, distribute,
  sublicense, and sell copies of the docs and derived works, provided the
  copyright and permission notices are included. The software is provided
  "as is" without warranty. MIT does not grant trademark rights, so names are
  used only for factual attribution.

### Publish decision

**Publish with attribution.** MIT permits redistributing documentation excerpts
and derived retrieval artifacts (chunks, indexes, vectors, and metrics) when
the copyright and permission notices are included. The demo must visibly show
attribution, a link to the source documentation at the pinned commit, a link
to the upstream license, and the full MIT notice. If upstream terms change or
a separate restriction is discovered before deployment, stop and revise the
artifact strategy before publishing.

The app-facing content model is in `web/src/content/attribution.ts`; its
English and Spanish notice, copyright line, source link, license link, and MIT
license text must stay aligned with this section.
