import type { FormEvent } from "react";
import type { Strings } from "../i18n/en";

interface SearchPanelProps {
  strings: Strings;
  query: string;
  onQueryChange: (value: string) => void;
  onSubmit: () => void;
  rerankEnabled: boolean;
  onRerankChange: (value: boolean) => void;
}

export function SearchPanel({
  strings,
  query,
  onQueryChange,
  onSubmit,
  rerankEnabled,
  onRerankChange,
}: SearchPanelProps) {
  const handleSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    onSubmit();
  };

  return (
    <section className="panel" aria-labelledby="search-heading">
      <h2 id="search-heading">{strings.searchSectionTitle}</h2>
      <form onSubmit={handleSubmit} noValidate>
        <label htmlFor="search-query">{strings.queryLabel}</label>
        <div className="search-row">
          <input
            id="search-query"
            type="search"
            value={query}
            placeholder={strings.queryPlaceholder}
            onChange={(event) => onQueryChange(event.target.value)}
            autoComplete="off"
          />
          <button type="submit">{strings.searchButton}</button>
        </div>
        <label className="checkbox-row" htmlFor="rerank-toggle">
          <input
            id="rerank-toggle"
            type="checkbox"
            checked={rerankEnabled}
            onChange={(event) => onRerankChange(event.target.checked)}
          />
          <span>{strings.rerankLabel}</span>
        </label>
      </form>
    </section>
  );
}
