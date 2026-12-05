import { useCallback, useEffect, useState } from "react";
import { rpc, ui, usePluginI18n } from "../host/runtime";

type Text = { en: string; "pt-BR": string };
type Property = { flag: string; kind: "number" | "integer"; min: number; max: number; label: Text; description: Text };
type Entry = {
  key: string;
  model?: string;
  context?: number;
  gpus?: number[];
  vision?: boolean;
  settings?: Record<string, string>;
  source?: "calibrated" | "manual";
  updated_at?: number;
};
type Current = { key: string; model: string; context: number; gpus: number[]; vision: boolean; tuned: boolean; ready: boolean };
type Running = {
  key: string;
  model: string;
  progress: { stage?: string; completed?: number; total?: number; started?: number; lines?: string[] } | null;
};
type TuningStatus = {
  properties: Property[];
  entries: Entry[];
  current: Current | null;
  running: Running | null;
  last: { ok?: boolean; cancelled?: boolean; error?: string; seconds?: number } | null;
  state: string;
};

function useTuning() {
  const [status, setStatus] = useState<TuningStatus | null>(null);
  const [failed, setFailed] = useState(false);
  const refresh = useCallback(async () => {
    try {
      const answer = await rpc<TuningStatus & { error?: string }>("tuning.status", {});
      if (typeof answer.error === "string") throw new Error(answer.error);
      setStatus(answer);
      setFailed(false);
    } catch {
      setFailed(true);
    }
  }, []);
  useEffect(() => {
    void refresh();
    const timer = window.setInterval(() => void refresh(), 3000);
    return () => window.clearInterval(timer);
  }, [refresh]);
  return { status, failed, refresh };
}

function local(text: Text, locale?: string): string {
  return locale?.startsWith("pt") ? text["pt-BR"] : text.en;
}

/** The Tuning tab: calibrates the loaded model for this machine and edits the saved values. */
export function TuningView() {
  const { t, locale } = usePluginI18n();
  const { Panel, PanelHeader, Button, Badge, Progress, KeyValue } = ui();
  const { status, failed, refresh } = useTuning();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const act = async (op: string, params?: unknown) => {
    setBusy(true);
    setError(null);
    try {
      const answer = await rpc<{ error?: string } | null>(op, params ?? {});
      if (answer && typeof answer.error === "string") throw new Error(answer.error);
      await refresh();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : String(cause));
    } finally {
      setBusy(false);
    }
  };

  if (!status) {
    return <div className="pb-page pb-page-pad">{failed && <p className="pb-note pb-note-error">{t("unreachable")}</p>}</div>;
  }
  const { current, running, last, properties } = status;
  const progress = running?.progress;
  const share =
    progress && typeof progress.completed === "number" && progress.total ? progress.completed / progress.total : null;
  const entries = [...status.entries].sort((a, b) => (b.updated_at ?? 0) - (a.updated_at ?? 0));
  const hasCurrentEntry = current ? entries.some((entry) => entry.key === current.key) : false;
  const shown: Entry[] =
    current && !hasCurrentEntry
      ? [{ key: current.key, model: current.model, context: current.context, gpus: current.gpus, settings: {} }, ...entries]
      : entries;

  return (
    <div className="pb-page pb-page-pad">
      <Panel className="pb-panel">
        <PanelHeader
          title={t("tuning.title")}
          subtitle={t("tuning.subtitle")}
          actions={
            running ? (
              <Button variant="outline" size="sm" disabled={busy} onClick={() => void act("tuning.stop")}>
                {t("tuning.stop")}
              </Button>
            ) : (
              <Button
                variant="primary"
                size="sm"
                loading={busy}
                disabled={!current?.ready}
                onClick={() => void act("tuning.start")}
              >
                {t("tuning.start")}
              </Button>
            )
          }
        />
        <div className="pb-body">
          {error && <p className="pb-note pb-note-error" role="alert">{error}</p>}
          {current ? (
            <dl className="pb-facts">
              <KeyValue label={t("model")}>
                <span className="pb-mono">{current.model}</span>
              </KeyValue>
              <KeyValue label={t("context")}>{current.context.toLocaleString()}</KeyValue>
              <KeyValue label={t("gpus")}>{current.gpus.length ? current.gpus.join(", ") : t("tuning.allGpus")}</KeyValue>
              <KeyValue label={t("tuning.applied")}>
                <Badge tone={current.tuned ? "aqua" : "neutral"}>{current.tuned ? t("tuning.yes") : t("tuning.defaults")}</Badge>
              </KeyValue>
            </dl>
          ) : (
            !running && <p className="pb-note">{t("tuning.noModel")}</p>
          )}
          {running ? (
            <>
              <p className="pb-note" role="status">
                {t("tuning.running", { stage: progress?.stage ?? t("tuning.loading") })}
              </p>
              <Progress value={share} tone="sky" />
              {progress?.lines && progress.lines.length > 0 && (
                <pre className="pb-mono pb-tune-lines">{progress.lines.join("\n")}</pre>
              )}
            </>
          ) : (
            <p className="pb-note">{t("tuning.warning")}</p>
          )}
          {!running && last && (
            <p className={last.ok ? "pb-note" : "pb-note pb-note-error"} role="status">
              {last.ok
                ? t("tuning.lastOk", { minutes: Math.round((last.seconds ?? 0) / 60) })
                : last.cancelled
                  ? t("tuning.lastCancelled")
                  : t("tuning.lastFailed", { error: last.error ?? "" })}
            </p>
          )}
        </div>
      </Panel>

      {shown.map((entry) => (
        <EntryPanel
          key={entry.key}
          entry={entry}
          properties={properties}
          locale={locale}
          current={entry.key === current?.key}
          disabled={busy || !!running}
          onSave={(settings) => act("tuning.save", { key: entry.key, settings })}
          onDelete={entry.source ? () => act("tuning.delete", { key: entry.key }) : undefined}
        />
      ))}
    </div>
  );
}

function EntryPanel({
  entry,
  properties,
  locale,
  current,
  disabled,
  onSave,
  onDelete,
}: {
  entry: Entry;
  properties: Property[];
  locale?: string;
  current: boolean;
  disabled: boolean;
  onSave: (settings: Record<string, string>) => Promise<void>;
  onDelete?: () => Promise<void>;
}) {
  const { t } = usePluginI18n();
  const { Panel, PanelHeader, Button, Badge } = ui();
  const saved = entry.settings ?? {};
  const [values, setValues] = useState<Record<string, string>>(saved);
  const savedText = JSON.stringify(saved);
  useEffect(() => setValues(JSON.parse(savedText) as Record<string, string>), [savedText]);
  const changed = JSON.stringify(values) !== savedText;
  const when = entry.updated_at ? new Date(entry.updated_at * 1000).toLocaleString(locale) : null;

  return (
    <Panel className="pb-panel">
      <PanelHeader
        title={<span className="pb-mono">{entry.model ?? entry.key}</span>}
        subtitle={
          <>
            {t("context")}: {entry.context?.toLocaleString() ?? "-"} · {t("gpus")}:{" "}
            {entry.gpus?.length ? entry.gpus.join(", ") : t("tuning.allGpus")}
            {when ? ` · ${when}` : ""}
          </>
        }
        actions={
          <>
            {current && <Badge tone="aqua">{t("tuning.loaded")}</Badge>}
            {entry.source && <Badge tone={entry.source === "calibrated" ? "iris" : "amber"}>{t(`tuning.source.${entry.source}`)}</Badge>}
          </>
        }
      />
      <div className="pb-body">
        <div className="pb-tune-grid">
          {properties.map((property) => (
            <label key={property.flag} className="pb-tune-field">
              <span className="pb-tune-label">
                {local(property.label, locale)} <span className="pb-mono pb-tune-flag">{property.flag}</span>
              </span>
              <input
                className="pb-tune-input"
                type="number"
                inputMode="decimal"
                min={property.min}
                max={property.max}
                step={property.kind === "integer" ? 1 : 0.01}
                placeholder={t("tuning.default")}
                value={values[property.flag] ?? ""}
                disabled={disabled}
                onChange={(event) => setValues({ ...values, [property.flag]: event.target.value })}
              />
              <span className="pb-note">{local(property.description, locale)}</span>
            </label>
          ))}
        </div>
        <p className="pb-note">{t("tuning.nextLoad")}</p>
        <div className="pb-tune-actions">
          {onDelete && (
            <Button variant="danger" size="sm" disabled={disabled} onClick={() => void onDelete()}>
              {t("tuning.delete")}
            </Button>
          )}
          <Button variant="outline" size="sm" disabled={disabled || !changed} onClick={() => setValues(saved)}>
            {t("tuning.reset")}
          </Button>
          <Button
            variant="primary"
            size="sm"
            disabled={disabled || !changed}
            onClick={() => void onSave(Object.fromEntries(Object.entries(values).filter(([, value]) => value !== "")))}
          >
            {t("tuning.save")}
          </Button>
        </div>
      </div>
    </Panel>
  );
}
