import React, { useState } from "react";
import { DataComponent, DataTable } from "../../../data-app-public.jsx";
import { fmt, uniq, Prose } from "../../shared/evidence-ui.jsx";

export function Phase({ rows, diagnostic, quadrature }) {
  const [pi, setPi] = useState(4),
    [ri, setRi] = useState(4);
  if (!rows.length)
    return (
      <p role="status">
        The importance sweep is running; no phase results are shown yet.
      </p>
    );
  const ps = uniq(rows.map((r) => r.p)).sort((a, b) => b - a),
    rs = uniq(rows.map((r) => r.importance[1])).sort((a, b) => a - b);
  const cells = ps.flatMap((p, i) =>
    rs.map((ratio, j) => {
      const runs = rows.filter((r) => r.p === p && r.importance[1] === ratio);
      return {
        p,
        ratio,
        i,
        j,
        fraction:
          runs.filter((r) => r.regime === "Shared").length / runs.length,
        runs,
      };
    }),
  );
  const selected = cells.find((c) => c.i === pi && c.j === ri) || cells[0];
  const q = quadrature.filter(
    (r) => r.p === selected.p && r.importance === selected.ratio,
  );
  const outcomes = ["Shared", "Feature 1", "Feature 2", "Other"].map((regime) => ({
    regime, runs: selected.runs.filter((row) => row.regime === regime).length,
  }));
  const runDetails = selected.runs.map((row) => ({
    seed: row.seed, regime: row.regime, w1: row.w[0][0], w2: row.w[0][1],
    normalized_loss: row.normalized_loss,
    quadrature_relative: q.find((value) => value.seed === row.seed)?.quadrature_relative,
  }));
  const initializationSummary = [{
    condition: "p = 0.01, equal importance; start at W = [1, −1]",
    shared_runs: diagnostic.filter((row) => row.regime === "Shared").length,
    total_runs: diagnostic.length,
  }];
  return (
    <>
      <DataComponent
        variant="card"
        id="phase-grid"
        queryId="phase"
        kind="custom"
        title="Fraction of shared solutions"
        displayRows={cells.map(({ runs, ...c }) => c)}
        sourceRows={rows}
      >
        <div className="study-phase-scroll">
          <div className="study-phase">
            <span />
            <div className="study-phase-label">Relative importance I₂ / I₁ →</div>
            <span />
            {rs.map((r) => (
              <span key={r} className="study-axis">
                {fmt(r, 2)}
              </span>
            ))}
            {ps.map((p, i) => (
              <React.Fragment key={p}>
                <span className="study-axis">p={fmt(p, 3)}</span>
                {rs.map((ratio, j) => {
                  const c = cells.find((c) => c.i === i && c.j === j);
                  return (
                    <button
                      key={j}
                      className="study-cell"
                      aria-pressed={i === pi && j === ri}
                      style={{
                        background: `color-mix(in srgb, var(--chart-1) ${Math.round(c.fraction * 35)}%, var(--background))`,
                        color: "var(--text)",
                      }}
                      onClick={() => {
                        setPi(i);
                        setRi(j);
                      }}
                      title={`p=${fmt(p)}, importance=${fmt(ratio)}, ${c.runs.filter((r) => r.regime === "Shared").length}/${c.runs.length} shared`}
                      aria-label={`Probability ${fmt(p)}, importance ${fmt(ratio)}: ${Math.round(c.fraction * 100)}% shared`}
                    >
                      {Math.round(c.fraction * 100)}%
                    </button>
                  );
                })}
              </React.Fragment>
            ))}
          </div>
        </div>
        <Prose
          id="phase-caption"
          text="Each cell contains ten independently trained models. The percentage is the fraction with **both weight magnitudes above 0.5 and oppositely signed**. The grid samples logarithmically spaced probabilities and importance ratios; it does not locate an exact boundary. Click a cell to inspect every run, including alternative solutions."
        />
      </DataComponent>
      <DataComponent
        variant="card"
        id="phase-detail"
        queryId="phase"
        kind="table"
        title={`Selected: p = ${fmt(selected.p)} · I₂/I₁ = ${fmt(selected.ratio)}`}
        queryIds={["phase", "quadrature"]}
        sourceRowsByQuery={{ phase: selected.runs, quadrature: q }}
        displayRows={outcomes}
      >
        <DataTable searchable={false} label="Selected phase outcome distribution" rows={outcomes}
          columns={[{ field: "regime", label: "Learned regime" }, { field: "runs", label: "Runs out of 10" }]} />
      </DataComponent>
      <details className="study-disclosure">
        <summary>Inspect weights and losses for all ten runs</summary>
        <DataComponent id="phase-run-records" queryId="phase" queryIds={["phase", "quadrature"]}
          sourceRowsByQuery={{ phase: selected.runs, quadrature: q }} displayRows={runDetails}
          kind="table" variant="card" title="All runs in the selected phase cell">
          <DataTable label="Individual phase runs" rows={runDetails} columns={[
            { field: "seed", label: "Seed" },
            { field: "regime", label: "Learned regime" },
            { field: "w1", label: "w₁", renderCell: (v) => fmt(v) },
            { field: "w2", label: "w₂", renderCell: (v) => fmt(v) },
            { field: "normalized_loss", label: "Relative error (MC)", renderCell: (v) => fmt(v) },
            { field: "quadrature_relative", label: "Relative error (quadrature)", renderCell: (v) => fmt(v) },
          ]} />
        </DataComponent>
      </details>
      <DataComponent
        variant="card"
        id="phase-diagnostic"
        queryId="diagnostic"
        kind="table"
        title="A targeted initialization check"
        sourceRows={diagnostic}
        displayRows={initializationSummary}
      >
        <DataTable searchable={false} label="Supplementary initialization diagnostic" rows={initializationSummary}
          columns={[
            { field: "condition", label: "Supplementary condition" },
            { field: "shared_runs", label: "Shared runs" },
            { field: "total_runs", label: "Total runs" },
          ]} />
        <Prose
          id="diagnostic-caption"
          text="This post-hoc test changes initialization, keeps the training settings, and retains every result. Success supports initialization sensitivity; it is not an unbiased replacement for the primary experiment. A simple feasible antipodal candidate already has exact relative error 0.00504, versus 0.5 for the best one-feature candidate, so the sparse single-feature outcomes are demonstrably suboptimal."
        />
      </DataComponent>
      <details className="study-disclosure">
        <summary>Why two loss estimates appear in the run details</summary>
        <Prose
          id="quad-caption"
          text="At p = 0.01, only about 6.6 double activations are expected among 65,536 test samples. Monte Carlo error estimates can therefore fluctuate for shared two-feature models. A supplementary deterministic quadrature integrates the four support patterns and uniform magnitudes. The 64- and 128-point results are compared in the saved analysis; this is a numerical population-loss estimate, not an exact analytic solution. Primary Monte Carlo measurements remain available."
        />
      </details>
    </>
  );
}
