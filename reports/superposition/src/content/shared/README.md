# Dashboard content architecture

The active surface is `dashboard/DashboardContent.jsx`. It composes a continuous research narrative with the public Data `Section` and `SectionNavigator` primitives. The report entry point is a one-line compatibility re-export required by the shared app shell; there is no separate report implementation.

The four experimental views live in `dashboard/views/`: learned geometry, repeated main results, phase outcomes, and continuation reliability. Each view owns its local state. `evidence-ui.jsx` contains only shared formatting and thin public `Dropdown` / `RichNarrative` adapters.

Use public `DataTable`, `EvidenceChart`, `DataComponent`, `Button`, `Slider`, and `Switch` implementations. Section spacing, typography, page gutters, card surfaces, menus, table sorting, pagination, search, overflow and source inspection belong to the Data runtime. Do not reproduce these in content CSS. The fixed scientific reading order is intentional; evidence cards retain their native source/copy actions.

Custom presentation is limited to scientific vector geometry, linked reconstruction bars, a selectable phase matrix, readable prose measure, disclosure details, and KaTeX. Keep custom source-backed visuals in `DataComponent` with scoped reviewed source rows and explicit displayed rows. Summary tables expose derived summaries; expanded individual-run tables retain the original records and separate source actions.

`equations.json`, `katex.css` and `katex-LICENSE.txt` are regenerated together by `experiments/superposition/render_equations.cjs`. Preserve the twenty embedded WOFF2 font-face declarations. CSS must not target shared buttons, menus, table internals or protected shell geometry.
