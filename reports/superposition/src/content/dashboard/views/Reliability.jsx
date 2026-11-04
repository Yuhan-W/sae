import React from "react";
import { DataComponent, DataTable } from "../../../data-app-public.jsx";
import { fmt, Prose } from "../../shared/evidence-ui.jsx";

export function Reliability({ audit }) {
  const changed = audit.filter(
    (r) =>
      (r.before - r.after) / r.before > 0.05 ||
      r.count_before !== r.count_after ||
      r.regime_before !== r.regime_after,
  );
  const summary = ["main_linear", "main_relu", "geometry", "phase"].map((experiment) => ({
    experiment: experiment.replace("main_", "Main: "),
    audited_models: audit.filter((row) => row.experiment === experiment).length,
    flagged_models: changed.filter((row) => row.experiment === experiment).length,
  }));
  return (
    <>
      <DataComponent
        variant="card"
        id="audit-summary"
        kind="table"
        queryId="audit"
        title="After 10,000 more steps"
        sourceRows={audit}
        displayRows={summary}
      >
        <DataTable searchable={false} label="Continuation audit summary" rows={summary}
          columns={[
            { field: "experiment", label: "Comparison" },
            { field: "audited_models", label: "Audited models" },
            { field: "flagged_models", label: ">5% improvement or count/regime change" },
          ]} />
      </DataComponent>
      <Prose
        id="audit-explanation"
        text={
          audit.length
            ? `The prespecified audit continued **${audit.length} models** from saved weights and AdamW moments. **${changed.length}** met the discrepancy flag: more than 5% lower relative error, or a changed represented-feature count/regime. Before and after weights are evaluated on identical fresh test inputs, so sampling noise does not masquerade as training improvement. All four flagged cases are dense, equal-importance phase runs; the sparse main-experiment counts remain unchanged. This tests finite-budget sensitivity; it does not certify a global optimum. Primary charts retain the original 10,000-step results.`
            : "The prespecified continuation audit is still running. Convergence has not yet been assessed."
        }
      />
      <details className="study-disclosure">
        <summary>Inspect all continuation outcomes</summary>
        <DataComponent id="audit-run-records" queryId="audit" kind="table" variant="card"
          title="All 60 continuation outcomes" sourceRows={audit} displayRows={audit}>
          <DataTable label="Individual continuation outcomes" rows={audit}
            columns={[
              { field: "experiment", label: "Experiment" },
              { field: "seed", label: "Seed" },
              { field: "p", label: "Occurrence p", renderCell: (v) => fmt(v) },
              { field: "before", label: "Before", renderCell: (v) => fmt(v, 4) },
              { field: "after", label: "After", renderCell: (v) => fmt(v, 4) },
              { field: "count_before", label: "Count before" },
              { field: "count_after", label: "Count after" },
              { field: "regime_before", label: "Regime before" },
              { field: "regime_after", label: "Regime after" },
            ]} />
        </DataComponent>
      </details>
    </>
  );
}
