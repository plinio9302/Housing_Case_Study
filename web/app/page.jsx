"use client";

import { useEffect, useState } from "react";

const usd = new Intl.NumberFormat("en-US", { style: "currency", currency: "USD", maximumFractionDigits: 0 });

function defaultsFrom(features) {
  return Object.fromEntries(features.map((f) => [f.name, String(f.default)]));
}

export default function Home() {
  const [schema, setSchema] = useState(null);
  const [loadError, setLoadError] = useState("");
  const [values, setValues] = useState({});
  const [fieldErrors, setFieldErrors] = useState({});
  const [result, setResult] = useState(null);
  const [submitError, setSubmitError] = useState("");
  const [busy, setBusy] = useState(false);

  // The form is built from the API schema, so the fields, ranges and choices
  // always match what the model was trained on.
  useEffect(() => {
    fetch("/api/schema")
      .then((res) => {
        if (!res.ok) throw new Error(`status ${res.status}`);
        return res.json();
      })
      .then((data) => {
        setSchema(data);
        setValues(defaultsFrom(data.features));
      })
      .catch(() => setLoadError("Could not reach the prediction API. Start it with: python -m api.app"));
  }, []);

  function update(name, value) {
    setValues((v) => ({ ...v, [name]: value }));
    setFieldErrors((e) => ({ ...e, [name]: undefined }));
    setResult(null);
  }

  function fill(inputs) {
    setValues(Object.fromEntries(Object.entries(inputs).map(([k, v]) => [k, String(v)])));
    setFieldErrors({});
    setResult(null);
    setSubmitError("");
  }

  async function submit(event) {
    event.preventDefault();
    setBusy(true);
    setSubmitError("");
    setResult(null);

    // Numbers travel as numbers. Empty inputs are sent as null so the API
    // reports them as "Required." instead of silently reading them as 0.
    const payload = Object.fromEntries(
      schema.features.map((f) => {
        const raw = values[f.name];
        if (f.type !== "number") return [f.name, raw];
        return [f.name, raw === "" || raw === undefined ? null : Number(raw)];
      })
    );

    try {
      const res = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const body = await res.json();
      if (res.ok) {
        setResult(body);
      } else if (body.fields) {
        setFieldErrors(body.fields);
        setSubmitError("Please fix the highlighted fields.");
      } else {
        setSubmitError(body.error || "Something went wrong.");
      }
    } catch {
      setSubmitError("Could not reach the prediction API.");
    } finally {
      setBusy(false);
    }
  }

  if (loadError) {
    return (
      <main>
        <h1>House Price Estimator</h1>
        <p className="banner error" role="alert">{loadError}</p>
      </main>
    );
  }
  if (!schema) {
    return (
      <main>
        <h1>House Price Estimator</h1>
        <p className="muted">Loading the model…</p>
      </main>
    );
  }

  const metrics = schema.model.test_metrics;
  const level = Math.round(schema.model.interval_level * 100);

  return (
    <main>
      <header>
        <h1>House Price Estimator</h1>
        <p className="muted">
          Describe a house in Ames, Iowa and a machine learning model estimates its sale price.
          Trained on sales from 2006 to 2010, so prices are in dollars of that period.
        </p>
      </header>

      <form onSubmit={submit} noValidate>
        <div className="grid">
          {schema.features.map((f) => {
            const error = fieldErrors[f.name];
            const id = `field-${f.name}`;
            return (
              <div className={`field${error ? " invalid" : ""}`} key={f.name}>
                <label htmlFor={id}>{f.label}</label>
                {f.type === "number" ? (
                  <div className="input-row">
                    <input
                      id={id}
                      type="number"
                      inputMode="numeric"
                      min={f.min}
                      max={f.max}
                      step="1"
                      value={values[f.name] ?? ""}
                      onChange={(e) => update(f.name, e.target.value)}
                      aria-invalid={Boolean(error)}
                      aria-describedby={`${id}-hint`}
                    />
                    <span className="unit">{f.unit}</span>
                  </div>
                ) : (
                  <select
                    id={id}
                    value={values[f.name] ?? ""}
                    onChange={(e) => update(f.name, e.target.value)}
                    aria-invalid={Boolean(error)}
                    aria-describedby={`${id}-hint`}
                  >
                    {f.choices.map((c) => (
                      <option key={c.value} value={c.value}>{c.label}</option>
                    ))}
                  </select>
                )}
                <small id={`${id}-hint`} className={error ? "error-text" : "muted"}>
                  {error || (f.type === "number" ? `${f.min} to ${f.max}` : " ")}
                </small>
              </div>
            );
          })}
        </div>

        <div className="actions">
          <button type="submit" disabled={busy}>{busy ? "Estimating…" : "Estimate price"}</button>
          <button type="button" className="secondary" onClick={() => fill(schema.example.inputs)}>
            Load example: {schema.example.name}
          </button>
          <button type="button" className="secondary" onClick={() => fill(defaultsFrom(schema.features))}>
            Reset
          </button>
        </div>
        {submitError && <p className="banner error" role="alert">{submitError}</p>}
      </form>

      {result && (
        <section className="result" aria-live="polite">
          <p className="muted">Estimated sale price</p>
          <p className="price">{usd.format(result.predicted_price)}</p>
          <p>
            Likely range: <strong>{usd.format(result.interval.low)}</strong> to{" "}
            <strong>{usd.format(result.interval.high)}</strong>
          </p>
          <p className="muted small">
            About {level} out of 100 houses like this one sold inside that range.
          </p>
        </section>
      )}

      <footer className="muted small">
        Model: {schema.model.name} regression on the Ames Housing dataset. On houses it never saw,
        its typical error was {usd.format(metrics.mae)} (median {metrics.median_abs_pct_error.toFixed(1)}% of the price).
        The example house actually sold for {usd.format(schema.example.actual_price)}.
      </footer>
    </main>
  );
}
