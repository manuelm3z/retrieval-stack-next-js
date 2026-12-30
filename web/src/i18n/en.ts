export interface Strings {
  htmlLang: string;
  siteTitle: string;
  siteSubtitle: string;
  languageLabel: string;
  languageEnglish: string;
  languageSpanish: string;
  searchSectionTitle: string;
  queryLabel: string;
  queryPlaceholder: string;
  searchButton: string;
  rerankLabel: string;
  rerankHint: string;
  emptyQuery: string;
  noResults: string;
  loadingArtifacts: string;
  artifactsError: string;
  denseLoading: string;
  denseError: string;
  hybridNeedsDense: string;
  rerankIdle: string;
  rerankLoading: string;
  rerankError: string;
  bm25Title: string;
  denseTitle: string;
  hybridTitle: string;
  rerankTitle: string;
  resultsIdle: string;
  resultsSourceNote: string;
  scoreLabel: string;
  metricsTitle: string;
  metricsIntro: string;
  metricVariant: string;
  metricGroup: string;
  metricQuestions: string;
  metricRecall: string;
  metricMrr: string;
  metricMedian: string;
  metricP95: string;
  groupOverall: string;
  groupEn: string;
  groupEs: string;
  variantBm25: string;
  variantDense: string;
  variantRrf: string;
  variantRrfRerank: string;
  latencyNote: string;
  coldLoadNote: string;
  attributionTitle: string;
  sourceLinkLabel: string;
  licenseLinkLabel: string;
  licenseTextSummary: string;
}

export const en: Strings = {
  htmlLang: "en",
  siteTitle: "Next.js docs retrieval stack",
  siteSubtitle:
    "Compare BM25, dense embeddings, hybrid RRF and cross-encoder reranking in your browser. Ask in Spanish or English; the source documentation stays in English.",
  languageLabel: "Interface language",
  languageEnglish: "English",
  languageSpanish: "Español",
  searchSectionTitle: "Try a query",
  queryLabel: "Query",
  queryPlaceholder: "Ask about the Next.js documentation…",
  searchButton: "Search",
  rerankLabel:
    "Enable cross-encoder reranker (loads a ~290 MB model on first use)",
  rerankHint:
    "The reranker is optional. Enable it to score the hybrid candidates in your browser on the next search.",
  emptyQuery: "Enter a query to search.",
  noResults: "No results in this list.",
  loadingArtifacts: "Loading retrieval artifacts…",
  artifactsError: "The retrieval artifacts could not load.",
  denseLoading:
    "Loading the embedding model (about 120 MB on first use)…",
  denseError:
    "The embedding model could not load. BM25 results are still available; dense and hybrid results are unavailable.",
  hybridNeedsDense:
    "Hybrid results need the embedding model, which is unavailable.",
  rerankIdle: "Enable the reranker to see these results.",
  rerankLoading:
    "Loading the reranker model (about 290 MB on first use)…",
  rerankError:
    "The reranker model could not load. Other result lists are still available.",
  bm25Title: "BM25",
  denseTitle: "Dense (embeddings)",
  hybridTitle: "Hybrid (RRF)",
  rerankTitle: "Hybrid + reranker",
  resultsIdle: "Submit a query to compare the four result lists.",
  resultsSourceNote:
    "Source pages open in vercel/next.js at the pinned commit.",
  scoreLabel: "Score",
  metricsTitle: "Offline evaluation",
  metricsIntro:
    "Page-level retrieval quality and query latency measured offline on {count} hand-written questions (overall, Spanish and English).",
  metricVariant: "Variant",
  metricGroup: "Group",
  metricQuestions: "Questions",
  metricRecall: "recall@{k}",
  metricMrr: "MRR",
  metricMedian: "Median latency (ms)",
  metricP95: "p95 latency (ms)",
  groupOverall: "Overall",
  groupEn: "English",
  groupEs: "Spanish",
  variantBm25: "BM25",
  variantDense: "Dense",
  variantRrf: "Hybrid (RRF)",
  variantRrfRerank: "Hybrid + reranker",
  latencyNote:
    "Latency is measured in Python offline on CPU (scope: {scope}), not in the browser. Per-language rows do not include latency because the report aggregates latency per variant.",
  coldLoadNote:
    "Cold model load is excluded from query latency: dense encoder {dense} ms, reranker {reranker} ms.",
  attributionTitle: "Attribution",
  sourceLinkLabel: "Next.js documentation at the pinned commit",
  licenseLinkLabel: "MIT License",
  licenseTextSummary: "Full MIT license text",
};
