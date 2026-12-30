import type { EvaluationMetrics, MetricGroup } from "../lib/artifacts";
import type { Strings } from "../i18n/en";

interface EvaluationTableProps {
  strings: Strings;
  metrics: EvaluationMetrics;
  coldLoadMs: Record<string, number>;
}

const VARIANT_ORDER = ["bm25", "dense", "rrf", "rrf_rerank"] as const;
const GROUPS = [
  { key: "overall", label: "groupOverall" },
  { key: "es", label: "groupEs" },
  { key: "en", label: "groupEn" },
] as const;

function formatMs(value: number | undefined): string {
  return value === undefined ? "n/a" : value.toFixed(1);
}

function formatMetric(value: number): string {
  return Number.isFinite(value) ? value.toFixed(3) : "n/a";
}

export function EvaluationTable({
  strings,
  metrics,
  coldLoadMs,
}: EvaluationTableProps) {
  const variantLabels: Record<string, string> = {
    bm25: strings.variantBm25,
    dense: strings.variantDense,
    rrf: strings.variantRrf,
    rrf_rerank: strings.variantRrfRerank,
  };
  const kValues = metrics.evaluation?.recall_k_values ?? [1, 5, 10];
  const firstVariant = Object.values(metrics.variants)[0];
  const questionCount =
    metrics.questions?.count ?? firstVariant?.metrics.overall?.questions;
  const intro = strings.metricsIntro.replace(
    "{count}",
    questionCount === undefined ? "?" : String(questionCount),
  );
  const latencyNote = strings.latencyNote.replace("{scope}", metrics.pipeline);

  const denseLoad = coldLoadMs.dense_encoder_ms;
  const rerankerLoad = coldLoadMs.reranker_ms;
  const coldNote =
    denseLoad !== undefined || rerankerLoad !== undefined
      ? strings.coldLoadNote
          .replace("{dense}", formatMs(denseLoad))
          .replace("{reranker}", formatMs(rerankerLoad))
      : null;

  const rows = VARIANT_ORDER.flatMap((variant) => {
    const section = metrics.variants[variant];
    if (!section) return [];
    return GROUPS.flatMap((group) => {
      const groupMetrics = section.metrics[group.key] as
        | (MetricGroup & Record<string, number>)
        | undefined;
      if (!groupMetrics) return [];
      return [
        {
          variant,
          variantLabel: variantLabels[variant] ?? variant,
          groupKey: group.key,
          groupLabel: strings[group.label],
          metrics: groupMetrics,
          latency: section.latency_ms,
          isOverall: group.key === "overall",
        },
      ];
    });
  });

  return (
    <section className="panel" aria-labelledby="evaluation-heading">
      <h2 id="evaluation-heading">{strings.metricsTitle}</h2>
      <p>{intro}</p>
      <div className="table-scroll">
        <table>
          <caption className="visually-hidden">{strings.metricsTitle}</caption>
          <thead>
            <tr>
              <th scope="col">{strings.metricVariant}</th>
              <th scope="col">{strings.metricGroup}</th>
              <th scope="col">{strings.metricQuestions}</th>
              {kValues.map((k) => (
                <th scope="col" key={k}>
                  {strings.metricRecall.replace("{k}", String(k))}
                </th>
              ))}
              <th scope="col">{strings.metricMrr}</th>
              <th scope="col">{strings.metricMedian}</th>
              <th scope="col">{strings.metricP95}</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => (
              <tr key={`${row.variant}-${row.groupKey}`}>
                <th scope="row">{row.variantLabel}</th>
                <td>{row.groupLabel}</td>
                <td>{row.metrics.questions}</td>
                {kValues.map((k) => (
                  <td key={k}>{formatMetric(row.metrics[`recall@${k}`])}</td>
                ))}
                <td>{formatMetric(row.metrics.mrr)}</td>
                <td>
                  {row.isOverall
                    ? formatMs(row.latency?.median_ms)
                    : "—"}
                </td>
                <td>
                  {row.isOverall ? formatMs(row.latency?.p95_ms) : "—"}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="note">{latencyNote}</p>
      {coldNote && <p className="note">{coldNote}</p>}
    </section>
  );
}
