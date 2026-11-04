import React, { useState } from "react";
import { DataComponent, DataTable, EvidenceChart, SectionHeader } from "../../../data-app-public.jsx";
import { fmt, mean, uniq, Prose, Select } from "../../shared/evidence-ui.jsx";

export function MainResults({ rows }) {
  const [metric, setMetric] = useState("normalized_loss"),
    [p, setP] = useState(0.01),
    [threshold, setThreshold] = useState("represented");
  const ps = uniq(rows.map((r) => r.p)).sort((a, b) => b - a);
  const selected = rows.filter((r) => r.p === p);
  const field = metric === "represented" ? threshold : metric;
  const chartRows = ps.map((p) => ({
    p,
    sparsity: Number((1 - p).toFixed(4)),
    ...Object.fromEntries(
      ["linear", "relu"].map((model) => [
        model,
        mean(
          rows
            .filter((r) => r.p === p && r.model === model)
            .map((r) => r[field]),
        ),
      ]),
    ),
  }));
  const countField = metric === "represented" ? threshold : "represented";
  const countThreshold = { represented_low: "0.25", represented: "0.5", represented_high: "0.75" }[countField];
  const summary = ["linear", "relu"].map((model) => {
    const runs = selected.filter((row) => row.model === model);
    return {
      model, mean_relative_error: mean(runs.map((row) => row.normalized_loss)),
      min_relative_error: Math.min(...runs.map((row) => row.normalized_loss)),
      max_relative_error: Math.max(...runs.map((row) => row.normalized_loss)),
      min_represented: Math.min(...runs.map((row) => row[countField])),
      max_represented: Math.max(...runs.map((row) => row[countField])),
    };
  });
  const controls = (
    <div className="study-controls">
      <Select
        label="Measure"
        value={metric}
        onChange={setMetric}
        values={[
          ["normalized_loss", "Error relative to constant baseline"],
          ["represented", "Represented feature count"],
        ]}
      />
      {metric === "represented" && (
        <Select
          label="Norm threshold"
          value={threshold}
          onChange={setThreshold}
          values={[
            ["represented_low", "0.25"],
            ["represented", "0.50 (primary)"],
            ["represented_high", "0.75"],
          ]}
        />
      )}
    </div>
  );
  return (
    <>
      <SectionHeader
        as="h3"
        id="main-trend-controls"
        title="Compare model outputs"
        filters={controls}
      />
      <EvidenceChart
        variant="card"
        id="main-trend"
        queryId="main"
        title={
          metric === "represented"
            ? "Represented feature count"
            : "Relative reconstruction error"
        }
        sourceRows={rows}
        rows={chartRows}
        height={340}
        chartOptions={{
          getMarkActions: ({ row }) => [
            { label: `Inspect p = ${row.p}`, onSelect: () => setP(row.p) },
          ],
        }}
        spec={{
          type: "line",
          x: "sparsity",
          y: "linear",
          fields: ["linear", "relu"],
          xLabel: "Sparsity S = 1 − p",
          yLabel:
            metric === "represented"
              ? "Mean feature count"
              : "MSE / constant baseline",
          valueDecimals: 3,
          stackable: false,
          colors: { linear: "var(--chart-1)", relu: "var(--chart-2)" },
          legend: { labels: { linear: "Linear output", relu: "ReLU output" } },
        }}
      />
      <Prose
        id="main-plot-caption"
        text="Each point is the mean of five independent training runs. Curves are visual guides between sampled conditions, not fitted scientific laws. Click a data point and choose Inspect to update the run table. The table shows the full seed range, not a confidence interval."
      />
      <SectionHeader
        as="h3"
        id="main-detail-controls"
        title="Inspect independent runs"
        filters={
          <Select
            label="Inspect a trained condition"
            value={p}
            onChange={(v) => setP(+v)}
            values={ps.map((v) => [
              v,
              `p = ${v} · ${Math.round((1 - v) * 100)}% zero probability`,
            ])}
          />
        }
      />
      <DataComponent
        variant="card"
        id="main-detail"
        queryId="main"
        kind="table"
        title={`Independent runs at p = ${p}`}
        sourceRows={selected}
        displayRows={summary}
      >
        <DataTable searchable={false} label={`Model comparison at p = ${p}`} rows={summary}
          columns={[
            { field: "model", label: "Output" },
            { field: "mean_relative_error", label: "Mean relative error", renderCell: (v) => fmt(v) },
            { field: "min_relative_error", label: "Seed range", renderCell: (v, row) => `${fmt(v)}–${fmt(row.max_relative_error)}` },
            { field: "min_represented", label: `Count range (norm > ${countThreshold})`, renderCell: (v, row) => `${v}–${row.max_represented}` },
          ]} />
      </DataComponent>
      <details className="study-disclosure">
        <summary>Show all ten runs and threshold sensitivity</summary>
        <DataComponent id="main-run-records" queryId="main" kind="table" variant="card"
          title={`Individual runs at p = ${p}`} sourceRows={selected} displayRows={selected}>
          <DataTable label="Individual main experiment runs" rows={selected}
            columns={[
              { field: "model", label: "Output" },
              { field: "seed", label: "Seed" },
              { field: "loss", label: "Weighted MSE", renderCell: (v) => fmt(v, 6) },
              { field: "normalized_loss", label: "Relative error", renderCell: (v) => fmt(v) },
              { field: "represented", label: "Count > 0.5" },
              { field: "represented_high", label: "Count > 0.75" },
              { field: "represented_low", label: "Count > 0.25" },
            ]} />
        </DataComponent>
      </details>
      <details className="study-disclosure">
        <summary>What the count means, and what it does not</summary>
        <Prose
          id="count-definition"
          text="A represented feature has a weight-column norm greater than 0.5. Sensitivity at 0.25 and 0.75 is retained. This operational diagnostic does not establish exact feature recovery. Gram matrices, norms, per-feature errors and sampling uncertainty remain in the source data."
        />
      </details>
    </>
  );
}
