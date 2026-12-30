import type { ScoredChunk } from "../lib/artifacts";
import type { Strings } from "../i18n/en";
import { nextjsAttribution } from "../content/attribution";

export type ListStatus = "idle" | "loading" | "ready" | "error";

export interface SearchResults {
  query: string;
  bm25: ScoredChunk[];
  dense: ScoredChunk[];
  denseStatus: ListStatus;
  denseError: string | null;
  rrf: ScoredChunk[];
  rrfStatus: ListStatus;
  rerank: ScoredChunk[];
  rerankStatus: ListStatus;
  rerankError: string | null;
}

interface ResultsComparisonProps {
  strings: Strings;
  results: SearchResults | null;
  rerankEnabled: boolean;
}

function snippet(text: string, limit = 180): string {
  const collapsed = text.replace(/\s+/g, " ").trim();
  if (collapsed.length <= limit) return collapsed;
  return `${collapsed.slice(0, limit - 3).trimEnd()}...`;
}

function ResultList({
  strings,
  results,
}: {
  strings: Strings;
  results: ScoredChunk[];
}) {
  if (results.length === 0) {
    return <p>{strings.noResults}</p>;
  }
  return (
    <ol className="result-list">
      {results.map((hit) => (
        <li key={hit.chunk.chunk_id}>
          <a
            href={`https://github.com/vercel/next.js/blob/${nextjsAttribution.commitSha}/${hit.chunk.page_path}`}
            target="_blank"
            rel="noreferrer"
          >
            {hit.chunk.page_path}
          </a>
          {hit.chunk.heading_path.length > 0 && (
            <span className="heading-path">
              {" "}
              › {hit.chunk.heading_path.join(" › ")}
            </span>
          )}
          <p className="snippet">{snippet(hit.chunk.text)}</p>
          <span className="score">
            {strings.scoreLabel}: {hit.score.toFixed(4)}
          </span>
        </li>
      ))}
    </ol>
  );
}

export function ResultsComparison({
  strings,
  results,
  rerankEnabled,
}: ResultsComparisonProps) {
  if (results === null) {
    return (
      <section className="panel" aria-labelledby="results-heading">
        <h2 id="results-heading">{strings.searchSectionTitle}</h2>
        <p>{strings.resultsIdle}</p>
      </section>
    );
  }

  return (
    <section className="panel" aria-labelledby="results-heading">
      <h2 id="results-heading">{results.query}</h2>
      <p className="note">{strings.resultsSourceNote}</p>
      <div className="columns">
        <article aria-labelledby="column-bm25">
          <h3 id="column-bm25">{strings.bm25Title}</h3>
          <ResultList strings={strings} results={results.bm25} />
        </article>

        <article aria-labelledby="column-dense">
          <h3 id="column-dense">{strings.denseTitle}</h3>
          {results.denseStatus === "loading" && (
            <p role="status">{strings.denseLoading}</p>
          )}
          {results.denseStatus === "error" && (
            <div role="alert">
              <p>{strings.denseError}</p>
              {results.denseError && (
                <p className="error-detail">{results.denseError}</p>
              )}
            </div>
          )}
          {results.denseStatus === "ready" && (
            <ResultList strings={strings} results={results.dense} />
          )}
        </article>

        <article aria-labelledby="column-hybrid">
          <h3 id="column-hybrid">{strings.hybridTitle}</h3>
          {results.rrfStatus === "loading" && results.denseStatus !== "error" && (
            <p role="status">{strings.denseLoading}</p>
          )}
          {results.rrfStatus === "error" && <p>{strings.hybridNeedsDense}</p>}
          {results.rrfStatus === "ready" && (
            <ResultList strings={strings} results={results.rrf} />
          )}
        </article>

        <article aria-labelledby="column-rerank">
          <h3 id="column-rerank">{strings.rerankTitle}</h3>
          {!rerankEnabled && <p>{strings.rerankHint}</p>}
          {rerankEnabled && results.rerankStatus === "loading" && (
            <p role="status">{strings.rerankLoading}</p>
          )}
          {rerankEnabled && results.rerankStatus === "error" && (
            <div role="alert">
              <p>{strings.rerankError}</p>
              {results.rerankError && (
                <p className="error-detail">{results.rerankError}</p>
              )}
            </div>
          )}
          {rerankEnabled && results.rerankStatus === "ready" && (
            <ResultList strings={strings} results={results.rerank} />
          )}
          {rerankEnabled && results.rerankStatus === "idle" && (
            <p>{strings.rerankIdle}</p>
          )}
        </article>
      </div>
    </section>
  );
}
