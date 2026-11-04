import React, { useState } from "react";
import { DataComponent, DataTable, Button, Slider, Switch, SectionHeader } from "../../../data-app-public.jsx";
import { colors, fmt, uniq, Prose, Select } from "../../shared/evidence-ui.jsx";

export function Geometry({ rows }) {
  const [index, setIndex] = useState(9),
    [seed, setSeed] = useState(0),
    [feature, setFeature] = useState(0),
    [amplitude, setAmplitude] = useState(0.8),
    [pair, setPair] = useState(false);
  if (!rows.length)
    return <p role="status">Geometry experiments are still running.</p>;
  const ps = uniq(rows.map((r) => r.p)).sort((a, b) => b - a),
    r = rows.find(
      (r) => r.seed === seed && r.p === ps[Math.min(index, ps.length - 1)],
    );
  if (!r) return <p role="status">This seed has not finished yet.</p>;
  const input = Array.from({ length: 5 }, (_, i) =>
    i === feature ? amplitude : pair && i === (feature + 1) % 5 ? 0.6 : 0,
  );
  const hidden = r.w.map((w) => w.reduce((s, v, i) => s + v * input[i], 0));
  const out = r.b.map((b, i) =>
    Math.max(0, b + r.w.reduce((s, w, j) => s + w[i] * hidden[j], 0)),
  );
  const marks = r.norms.map((v, i) => ({
    feature: `F${i + 1}`,
    norm: v,
    importance: r.importance[i],
    mse: r.mse[i],
    input: input[i],
    prediction: out[i],
  }));
  return (
    <>
      <SectionHeader
        as="h3"
        id="geometry-explorer-controls"
        title="Choose a trained model"
        filters={
          <>
            <div className="study-controls">
              <Select
                label="Feature occurrence"
                value={index}
                onChange={(v) => setIndex(+v)}
                values={ps.map((p, i) => [
                  i,
                  p === 1
                    ? "Every input (dense)"
                    : `${Math.round(p * 100)}% of inputs (p = ${fmt(p)})`,
                ])}
              />
              <Select
                label="Independent run"
                value={seed}
                onChange={(v) => setSeed(+v)}
                values={[0, 1, 2, 3, 4].map((s) => [s, `Seed ${s}`])}
              />
              <Button
                onClick={() => {
                  setIndex(9);
                  setSeed(0);
                  setFeature(0);
                  setAmplitude(0.8);
                  setPair(false);
                }}
              >
                Reset example
              </Button>
            </div>
          </>
        }
      />
      <DataComponent
        variant="card"
        id="geometry-explorer"
        queryId="geometry"
        kind="custom"
        title="Five features, two dimensions"
        sourceRows={[r]}
        displayRows={marks}
      >
        <div className="study-grid" data-reviewed-rows>
          <div>
            <svg
              viewBox="0 0 360 340"
              role="img"
              aria-label={`Learned feature vectors for seed ${seed}, p ${r.p}`}
              className="study-vector"
            >
              <circle
                cx="180"
                cy="165"
                r="115"
                fill="none"
                stroke="var(--border)"
                strokeDasharray="4 5"
              />
              <line x1="25" y1="165" x2="335" y2="165" stroke="var(--border)" />
              <line x1="180" y1="20" x2="180" y2="310" stroke="var(--border)" />
              <text x="330" y="185" textAnchor="end">
                h₁
              </text>
              <text x="191" y="22">
                h₂
              </text>
              {r.norms.map(
                (norm, i) =>
                  norm > 0.15 && (
                    <g
                      key={i}
                      opacity={feature === i ? 1 : 0.85}
                      role="button"
                      tabIndex={0}
                      aria-label={`Select vector F${i + 1}`}
                      onClick={() => setFeature(i)}
                      onKeyDown={(e) => {
                        if (e.key === "Enter" || e.key === " ") {
                          e.preventDefault();
                          setFeature(i);
                        }
                      }}
                    >
                      <title>{`F${i + 1}: norm ${fmt(norm)}, importance ${fmt(r.importance[i])}`}</title>
                      <line
                        x1="180"
                        y1="165"
                        x2={180 + 115 * r.w[0][i]}
                        y2={165 - 115 * r.w[1][i]}
                        stroke={colors[i]}
                        strokeWidth={feature === i ? 4 : 2}
                      />
                      <circle
                        cx={180 + 115 * r.w[0][i]}
                        cy={165 - 115 * r.w[1][i]}
                        r={feature === i ? 7 : 5}
                        fill={colors[i]}
                      />
                      <text
                        x={180 + 128 * r.w[0][i]}
                        y={165 - 128 * r.w[1][i]}
                        fill={colors[i]}
                      >{`F${i + 1}`}</text>
                    </g>
                  ),
              )}
              <text x="180" y="335" textAnchor="middle">
                Dashed circle: unit norm · original orientation
              </text>
            </svg>
            <div className="study-feature-buttons">
              {colors.map((c, i) => (
                <Button
                  key={c}
                  aria-pressed={feature === i}
                  style={{
                    color: c,
                    borderColor: feature === i ? c : undefined,
                  }}
                  onClick={() => setFeature(i)}
                  title={`Feature ${i + 1}: norm ${fmt(r.norms[i])}, importance ${fmt(r.importance[i])}`}
                >
                  F{i + 1}
                </Button>
              ))}
            </div>
          </div>
          <div className="study-example">
            <div className="study-stat">
              {r.represented}
              <span>
                          of 5 features above norm 0.5
                <br />
                in only 2 dimensions
              </span>
            </div>
            <DataTable searchable={false} label={`Selected feature F${feature + 1}`}
              columns={[{ field: "measure", label: "Selected feature" }, { field: "value", label: `F${feature + 1}`, renderCell: (v) => v }]}
              rows={[
                { measure: "Importance", value: fmt(r.importance[feature]) },
                { measure: "Weight norm", value: fmt(r.norms[feature]) },
                { measure: "Interference", value: fmt(r.interference[feature]) },
                { measure: "Held-out MSE", value: fmt(r.mse[feature], 5) },
              ]} />
            <Slider
              label="Input amplitude"
              min={0}
              max={1}
              step={0.1}
              value={amplitude}
              onChange={setAmplitude}
              formatValue={(v) => fmt(v, 1)}
            />
            <Switch
              label={`Also activate F${((feature + 1) % 5) + 1} at 0.6`}
              checked={pair}
              onChange={setPair}
            />
            <div className="study-bars">
              {marks.map((m, i) => (
                <div key={i}>
                  <span style={{ color: colors[i] }}>{m.feature}</span>
                  <div>
                    <div
                      style={{
                        width: `${(100 * m.input) / 1.5}%`,
                        background: "var(--chart-8)",
                      }}
                    />
                    <div
                      style={{
                        width: `${(100 * m.prediction) / 1.5}%`,
                        background: colors[i],
                      }}
                    />
                  </div>
                  <span>
                    {fmt(m.input, 2)} → {fmt(m.prediction, 2)}
                  </span>
                </div>
              ))}
            </div>
            <small>
              Gray: input · color: reconstruction. Fixed axis 0–1.5.
            </small>
          </div>
        </div>
        <Prose
          id="geometry-caption"
          text="Choose the occurrence rate to inspect another **trained model**. The amplitude control only changes an input to that fixed model; it does not retrain it. Feature buttons link the vector, measurements, and input example. The example is illustrative, while held-out metrics use 65,536 independent samples."
        />
      </DataComponent>
    </>
  );
}
