import { useEffect, useMemo, useRef, useState } from "react";
import { EvaluationTable } from "./components/EvaluationTable";
import { ResultsComparison, type SearchResults } from "./components/ResultsComparison";
import { SearchPanel } from "./components/SearchPanel";
import { nextjsAttribution } from "./content/attribution";
import { en } from "./i18n/en";
import { es } from "./i18n/es";
import { loadArtifacts, type ArtifactBundle, type ScoredChunk } from "./lib/artifacts";
import { BM25Index } from "./lib/bm25";
import { createQueryEmbedder, DenseIndex } from "./lib/dense";
import { rrf } from "./lib/fusion";
import { createBrowserReranker, rerank } from "./lib/rerank";

type Language = "en" | "es";
type ArtifactStatus = "loading" | "ready" | "error";

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function idleResults(query: string, rerankEnabled: boolean): SearchResults {
  return {
    query,
    bm25: [],
    dense: [],
    denseStatus: "idle",
    denseError: null,
    rrf: [],
    rrfStatus: "idle",
    rerank: [],
    rerankStatus: rerankEnabled ? "loading" : "idle",
    rerankError: null,
  };
}

export default function App() {
  const [language, setLanguage] = useState<Language>("en");
  const strings = language === "en" ? en : es;

  const [bundle, setBundle] = useState<ArtifactBundle | null>(null);
  const [artifactStatus, setArtifactStatus] =
    useState<ArtifactStatus>("loading");
  const [artifactError, setArtifactError] = useState<string | null>(null);

  const [query, setQuery] = useState("");
  const [rerankEnabled, setRerankEnabled] = useState(false);
  const [results, setResults] = useState<SearchResults | null>(null);
  const [validationMessage, setValidationMessage] = useState<string | null>(
    null,
  );
  const requestId = useRef(0);

  useEffect(() => {
    let active = true;
    loadArtifacts()
      .then((loaded) => {
        if (!active) return;
        setBundle(loaded);
        setArtifactStatus("ready");
      })
      .catch((error: unknown) => {
        if (!active) return;
        setArtifactStatus("error");
        setArtifactError(errorMessage(error));
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    document.documentElement.lang = strings.htmlLang;
  }, [strings.htmlLang]);

  const bm25Index = useMemo(
    () => (bundle ? BM25Index.fromArtifact(bundle.bm25, bundle.chunks) : null),
    [bundle],
  );
  const denseIndex = useMemo(
    () =>
      bundle
        ? new DenseIndex(bundle.chunks, bundle.denseVectors, bundle.dense.dimensions)
        : null,
    [bundle],
  );
  const embedder = useMemo(
    () =>
      bundle
        ? createQueryEmbedder({
            model_id: bundle.models.dense.model_id,
            revision: bundle.models.dense.revision,
            dtype: bundle.models.dense.dtype,
            query_prefix: bundle.models.dense.query_prefix,
          })
        : null,
    [bundle],
  );
  const reranker = useMemo(
    () =>
      bundle
        ? createBrowserReranker({
            model_id: bundle.models.reranker.model_id,
            revision: bundle.models.reranker.revision,
            dtype: bundle.models.reranker.dtype,
            max_sequence_length: bundle.models.reranker.max_sequence_length,
          })
        : null,
    [bundle],
  );

  const handleSearch = async () => {
    if (!bundle || !bm25Index || !denseIndex || !embedder || !reranker) {
      if (artifactStatus === "error") {
        setValidationMessage(strings.artifactsError);
      }
      return;
    }
    const trimmed = query.trim();
    if (!trimmed) {
      setValidationMessage(strings.emptyQuery);
      setResults(null);
      return;
    }
    setValidationMessage(null);

    const currentRequest = requestId.current + 1;
    requestId.current = currentRequest;
    const topK = bundle.manifest.evaluation.top_k;
    const sourceTopK = bundle.manifest.rrf.source_top_k;
    const rrfK = bundle.manifest.rrf.k;
    const rerankCandidates = bundle.manifest.reranker.candidates;
    const rerankTopN = bundle.manifest.reranker.top_n;

    const bm25Hits = bm25Index.search(trimmed, topK);
    const initial = idleResults(trimmed, rerankEnabled);
    initial.bm25 = bm25Hits;
    initial.denseStatus = "loading";
    initial.rrfStatus = "loading";
    setResults(initial);

    try {
      const vector = await embedder(trimmed);
      if (requestId.current !== currentRequest) return;
      const denseHits = denseIndex.search(vector, topK);
      const bm25Source = bm25Index.search(trimmed, sourceTopK);
      const denseSource = denseIndex.search(vector, sourceTopK);
      const fused = rrf([bm25Source, denseSource], { k: rrfK, topK });
      setResults((previous) =>
        previous
          ? {
              ...previous,
              dense: denseHits,
              denseStatus: "ready",
              rrf: fused,
              rrfStatus: "ready",
            }
          : previous,
      );

      if (rerankEnabled) {
        try {
          const candidates = rrf([bm25Source, denseSource], {
            k: rrfK,
            topK: rerankCandidates,
          });
          const reranked: ScoredChunk[] = await rerank(
            trimmed,
            candidates,
            reranker,
            rerankTopN,
          );
          if (requestId.current !== currentRequest) return;
          setResults((previous) =>
            previous
              ? { ...previous, rerank: reranked, rerankStatus: "ready" }
              : previous,
          );
        } catch (error) {
          if (requestId.current !== currentRequest) return;
          setResults((previous) =>
            previous
              ? {
                  ...previous,
                  rerankStatus: "error",
                  rerankError: errorMessage(error),
                }
              : previous,
          );
        }
      }
    } catch (error) {
      if (requestId.current !== currentRequest) return;
      setResults((previous) =>
        previous
          ? {
              ...previous,
              dense: [],
              denseStatus: "error",
              denseError: errorMessage(error),
              rrf: [],
              rrfStatus: "error",
              ...(rerankEnabled
                ? {
                    rerank: [],
                    rerankStatus: "error" as const,
                    rerankError: strings.hybridNeedsDense,
                  }
                : {}),
            }
          : previous,
      );
    }
  };

  const visibleNotice =
    language === "en"
      ? nextjsAttribution.en.visibleNotice
      : nextjsAttribution.es.visibleNotice;

  return (
    <div className="app">
      <header className="app-header">
        <div>
          <h1>{strings.siteTitle}</h1>
          <p>{strings.siteSubtitle}</p>
        </div>
        <div
          className="language-switcher"
          role="group"
          aria-label={strings.languageLabel}
        >
          <button
            type="button"
            aria-pressed={language === "en"}
            onClick={() => setLanguage("en")}
          >
            {strings.languageEnglish}
          </button>
          <button
            type="button"
            aria-pressed={language === "es"}
            onClick={() => setLanguage("es")}
          >
            {strings.languageSpanish}
          </button>
        </div>
      </header>

      <main>
        {artifactStatus === "loading" && (
          <p role="status">{strings.loadingArtifacts}</p>
        )}
        {artifactStatus === "error" && (
          <div role="alert" className="panel">
            <p>{strings.artifactsError}</p>
            {artifactError && <p className="error-detail">{artifactError}</p>}
          </div>
        )}
        {artifactStatus === "ready" && bundle && (
          <>
            <SearchPanel
              strings={strings}
              query={query}
              onQueryChange={setQuery}
              onSubmit={handleSearch}
              rerankEnabled={rerankEnabled}
              onRerankChange={setRerankEnabled}
            />
            {validationMessage && (
              <p role="alert" className="panel">
                {validationMessage}
              </p>
            )}
            <ResultsComparison
              strings={strings}
              results={results}
              rerankEnabled={rerankEnabled}
            />
            <EvaluationTable
              strings={strings}
              metrics={bundle.metrics}
              coldLoadMs={bundle.models.evaluation.model_load_ms}
            />
          </>
        )}
      </main>

      <footer className="attribution" aria-labelledby="attribution-heading">
        <h2 id="attribution-heading">{strings.attributionTitle}</h2>
        <p>{visibleNotice}</p>
        <p>{nextjsAttribution.copyrightNotice}</p>
        <ul>
          <li>
            <a href={nextjsAttribution.sourceUrl} target="_blank" rel="noreferrer">
              {strings.sourceLinkLabel}
            </a>
          </li>
          <li>
            <a
              href={nextjsAttribution.licenseUrl}
              target="_blank"
              rel="noreferrer"
            >
              {strings.licenseLinkLabel}
            </a>
          </li>
        </ul>
        <details>
          <summary>{strings.licenseTextSummary}</summary>
          <pre>{nextjsAttribution.licenseText}</pre>
        </details>
      </footer>
    </div>
  );
}
