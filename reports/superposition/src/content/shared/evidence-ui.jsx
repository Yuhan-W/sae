import React from "react";
import { Dropdown, RichNarrative } from "../../data-app-public.jsx";

export const colors = [1, 2, 3, 4, 5].map((i) => `var(--chart-${i})`);
export const fmt = (value, digits = 3) => value == null ? "—" : Number(value).toFixed(digits);
export const mean = (values) => values.reduce((sum, value) => sum + value, 0) / values.length;
export const uniq = (values) => [...new Set(values)];

export function Prose({ id, text }) {
  return <RichNarrative id={id} value={text} />;
}

export function Select({ label, value, onChange, values }) {
  return <Dropdown label={label} showLabel value={String(value)}
    choices={values.map(([value]) => String(value))}
    choiceLabels={Object.fromEntries(values.map(([value, label]) => [String(value), label]))}
    onChange={onChange} />;
}
