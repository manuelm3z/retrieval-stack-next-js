import type { Strings } from "./en";

export const es: Strings = {
  htmlLang: "es",
  siteTitle: "Stack de recuperación sobre la documentación de Next.js",
  siteSubtitle:
    "Compara BM25, embeddings densos, RRF híbrido y reranking con cross-encoder en tu navegador. Pregunta en español o inglés; la documentación original está en inglés.",
  languageLabel: "Idioma de la interfaz",
  languageEnglish: "English",
  languageSpanish: "Español",
  searchSectionTitle: "Prueba una consulta",
  queryLabel: "Consulta",
  queryPlaceholder: "Pregunta sobre la documentación de Next.js…",
  searchButton: "Buscar",
  rerankLabel:
    "Activar reranker cross-encoder (carga un modelo de ~290 MB la primera vez)",
  rerankHint:
    "El reranker es opcional. Actívalo para puntuar los candidatos híbridos en tu navegador en la próxima búsqueda.",
  emptyQuery: "Escribe una consulta para buscar.",
  noResults: "No hay resultados en esta lista.",
  loadingArtifacts: "Cargando artefactos de recuperación…",
  artifactsError: "No se pudieron cargar los artefactos de recuperación.",
  denseLoading:
    "Cargando el modelo de embeddings (unos 120 MB la primera vez)…",
  denseError:
    "No se pudo cargar el modelo de embeddings. Los resultados BM25 siguen disponibles; los densos y el híbrido no.",
  hybridNeedsDense:
    "El resultado híbrido necesita el modelo de embeddings, que no está disponible.",
  rerankIdle: "Activa el reranker para ver estos resultados.",
  rerankLoading:
    "Cargando el modelo reranker (unos 290 MB la primera vez)…",
  rerankError:
    "No se pudo cargar el modelo reranker. Las demás listas siguen disponibles.",
  bm25Title: "BM25",
  denseTitle: "Denso (embeddings)",
  hybridTitle: "Híbrido (RRF)",
  rerankTitle: "Híbrido + reranker",
  resultsIdle: "Envía una consulta para comparar las cuatro listas de resultados.",
  resultsSourceNote:
    "Las páginas fuente se abren en vercel/next.js en el commit fijado.",
  scoreLabel: "Puntuación",
  metricsTitle: "Evaluación offline",
  metricsIntro:
    "Calidad de recuperación por página y latencia de consulta medidas offline con {count} preguntas escritas a mano (general, español e inglés).",
  metricVariant: "Variante",
  metricGroup: "Grupo",
  metricQuestions: "Preguntas",
  metricRecall: "recall@{k}",
  metricMrr: "MRR",
  metricMedian: "Latencia mediana (ms)",
  metricP95: "Latencia p95 (ms)",
  groupOverall: "General",
  groupEn: "Inglés",
  groupEs: "Español",
  variantBm25: "BM25",
  variantDense: "Denso",
  variantRrf: "Híbrido (RRF)",
  variantRrfRerank: "Híbrido + reranker",
  latencyNote:
    "La latencia se mide en Python offline sobre CPU (scope: {scope}), no en el navegador. Las filas por idioma no incluyen latencia porque el informe la agrega por variante.",
  coldLoadNote:
    "La carga en frío de los modelos se excluye de la latencia: encoder denso {dense} ms, reranker {reranker} ms.",
  attributionTitle: "Atribución",
  sourceLinkLabel: "Documentación de Next.js en el commit fijado",
  licenseLinkLabel: "Licencia MIT",
  licenseTextSummary: "Texto completo de la licencia MIT",
};
