from __future__ import annotations

import csv
import html
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence


QUALITY_FIELDS = [
    "chains_found",
    "path_precision_mean",
    "path_recall_mean",
    "path_f1_mean",
    "truth_coverage_mean",
    "false_path_rate",
]
GRAPH_FIELDS = [
    "nodes",
    "edges",
    "average_out_degree",
    "density_directed",
    "path_entropy",
]
RUNTIME_FIELDS = ["build_seconds", "search_seconds"]


MODEL_LABELS = {
    "sequence": "Последовательная",
    "event_graph": "Граф событий",
    "heterogeneous": "Гетерогенная",
    "aggregated": "Агрегированная",
}


def load_report(path: str | Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        report = json.load(f)
    if not isinstance(report, dict) or "models" not in report:
        raise ValueError("Файл не похож на JSON-отчет анализа: нет ключа 'models'.")
    return report


def generate_visual_report(report_path: str | Path, output_dir: str | Path, top_chains: int = 5) -> Dict[str, str]:
    report = load_report(report_path)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    quality_csv = out / "quality_metrics.csv"
    graph_csv = out / "graph_metrics.csv"
    chains_csv = out / "top_chains.csv"
    html_path = out / "index.html"

    write_quality_csv(report, quality_csv)
    write_graph_csv(report, graph_csv)
    write_top_chains_csv(report, chains_csv, top_chains=top_chains)
    html_path.write_text(build_html_report(report, top_chains=top_chains), encoding="utf-8")

    return {
        "html": str(html_path),
        "quality_csv": str(quality_csv),
        "graph_csv": str(graph_csv),
        "chains_csv": str(chains_csv),
    }


def model_items(report: Mapping[str, Any]) -> List[tuple[str, Mapping[str, Any]]]:
    models = report.get("models", {})
    if not isinstance(models, Mapping):
        return []
    preferred = ["sequence", "event_graph", "heterogeneous", "aggregated"]
    result: List[tuple[str, Mapping[str, Any]]] = []
    for name in preferred:
        value = models.get(name)
        if isinstance(value, Mapping):
            result.append((name, value))
    for name, value in models.items():
        if name not in preferred and isinstance(value, Mapping):
            result.append((str(name), value))
    return result


def write_quality_csv(report: Mapping[str, Any], path: str | Path) -> None:
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["model", *QUALITY_FIELDS])
        writer.writeheader()
        for model_name, model in model_items(report):
            metrics = _as_mapping(model.get("quality_metrics"))
            row = {"model": model_name}
            row.update({field: metrics.get(field, "") for field in QUALITY_FIELDS})
            writer.writerow(row)


def write_graph_csv(report: Mapping[str, Any], path: str | Path) -> None:
    extra_fields = [
        "event_node_count",
        "entity_node_count",
        "heterogeneous_node_count",
        "event_entity_edge_count",
        "projection_edge_count",
    ]
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["model", *GRAPH_FIELDS, *RUNTIME_FIELDS, *extra_fields])
        writer.writeheader()
        for model_name, model in model_items(report):
            graph = _as_mapping(model.get("graph_metrics"))
            runtime = _as_mapping(model.get("runtime"))
            metadata = _as_mapping(model.get("metadata"))
            row = {"model": model_name}
            row.update({field: graph.get(field, "") for field in GRAPH_FIELDS})
            row.update({field: runtime.get(field, "") for field in RUNTIME_FIELDS})
            row.update({field: metadata.get(field, "") for field in extra_fields})
            writer.writerow(row)


def write_top_chains_csv(report: Mapping[str, Any], path: str | Path, top_chains: int = 5) -> None:
    fields = ["model", "rank", "score", "length", "event_types", "event_ids", "timestamps", "edge_relations"]
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for model_name, model in model_items(report):
            chains = model.get("chains", [])
            if not isinstance(chains, list):
                continue
            for rank, chain in enumerate(chains[: max(0, top_chains)], start=1):
                if not isinstance(chain, Mapping):
                    continue
                event_types = chain.get("event_types", []) or []
                event_ids = chain.get("event_ids", []) or []
                timestamps = chain.get("timestamps", []) or []
                edge_relations = chain.get("edge_relations", []) or []
                writer.writerow(
                    {
                        "model": model_name,
                        "rank": rank,
                        "score": chain.get("score", ""),
                        "length": len(event_ids),
                        "event_types": " -> ".join(map(str, event_types)),
                        "event_ids": " -> ".join(map(str, event_ids)),
                        "timestamps": " -> ".join(map(str, timestamps)),
                        "edge_relations": " | ".join(",".join(map(str, rels)) if isinstance(rels, list) else str(rels) for rels in edge_relations),
                    }
                )


def build_html_report(report: Mapping[str, Any], top_chains: int = 5) -> str:
    title = "Визуализация результатов восстановления цепочек атак"
    models = model_items(report)
    params = _as_mapping(report.get("parameters"))

    quality_rows = []
    graph_rows = []
    for model_name, model in models:
        q = _as_mapping(model.get("quality_metrics"))
        g = _as_mapping(model.get("graph_metrics"))
        rt = _as_mapping(model.get("runtime"))
        quality_rows.append(
            [
                model_label(model_name),
                _fmt(q.get("chains_found"), 0),
                _fmt(q.get("path_precision_mean")),
                _fmt(q.get("path_recall_mean")),
                _fmt(q.get("path_f1_mean")),
                _fmt(q.get("truth_coverage_mean")),
                _fmt(q.get("false_path_rate")),
            ]
        )
        graph_rows.append(
            [
                model_label(model_name),
                _fmt(g.get("nodes"), 0),
                _fmt(g.get("edges"), 0),
                _fmt(g.get("average_out_degree")),
                _fmt(g.get("density_directed")),
                _fmt(rt.get("build_seconds")),
                _fmt(rt.get("search_seconds")),
            ]
        )

    chart_quality = "\n".join(
        [
            bar_chart(report, "path_f1_mean", "F1 по моделям", source="quality_metrics", lower_is_better=False),
            bar_chart(report, "truth_coverage_mean", "Покрытие эталонных цепочек", source="quality_metrics", lower_is_better=False),
            bar_chart(report, "false_path_rate", "Доля ложных цепочек", source="quality_metrics", lower_is_better=True),
            bar_chart(report, "search_seconds", "Время поиска, сек.", source="runtime", lower_is_better=True),
        ]
    )
    chart_structure = "\n".join(
        [
            bar_chart(report, "nodes", "Количество вершин", source="graph_metrics", lower_is_better=None),
            bar_chart(report, "edges", "Количество ребер", source="graph_metrics", lower_is_better=None),
        ]
    )

    chains_html = "\n".join(render_model_chains(model_name, model, top_chains) for model_name, model in models)

    param_rows = [[str(k), _fmt(v)] for k, v in params.items()]
    input_name = html.escape(str(report.get("input", "")))
    event_count = html.escape(str(report.get("input_event_count", "")))
    truth_count = len(report.get("truth_chains", {}) or {})

    return f"""<!doctype html>
<html lang=\"ru\">
<head>
<meta charset=\"utf-8\">
<title>{html.escape(title)}</title>
<style>
:root {{ --bg: #f7f7fb; --card: #ffffff; --text: #1f2937; --muted: #6b7280; --line: #e5e7eb; --accent: #2563eb; }}
body {{ margin: 0; padding: 28px; font-family: Arial, sans-serif; background: var(--bg); color: var(--text); }}
h1, h2, h3 {{ margin: 0 0 12px; }}
p {{ color: var(--muted); }}
.card {{ background: var(--card); border: 1px solid var(--line); border-radius: 16px; padding: 18px; margin: 0 0 18px; box-shadow: 0 3px 12px rgba(0,0,0,.04); }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 18px; }}
table {{ border-collapse: collapse; width: 100%; font-size: 14px; }}
th, td {{ border-bottom: 1px solid var(--line); padding: 8px 10px; text-align: left; vertical-align: top; }}
th {{ background: #f3f4f6; }}
.number {{ text-align: right; font-variant-numeric: tabular-nums; }}
.badge {{ display: inline-block; border-radius: 999px; padding: 3px 8px; background: #eef2ff; color: #3730a3; font-size: 12px; }}
.chain {{ border: 1px solid var(--line); border-radius: 12px; padding: 12px; margin: 10px 0; }}
.timeline {{ display: flex; align-items: stretch; gap: 8px; flex-wrap: wrap; margin-top: 8px; }}
.event {{ border: 1px solid #d1d5db; border-radius: 10px; padding: 8px; min-width: 145px; background: #fbfdff; }}
.event .type {{ font-weight: bold; }}
.event .id {{ color: var(--muted); font-size: 12px; }}
.arrow {{ align-self: center; color: var(--muted); }}
.small {{ font-size: 12px; color: var(--muted); }}
svg {{ max-width: 100%; height: auto; }}
.footer {{ color: var(--muted); font-size: 12px; }}
</style>
</head>
<body>
<h1>{html.escape(title)}</h1>
<p>Входной файл: <b>{input_name}</b>; событий: <b>{event_count}</b>; эталонных атак: <b>{truth_count}</b>.</p>

<div class=\"card\">
<h2>Параметры запуска</h2>
{html_table(["Параметр", "Значение"], param_rows)}
</div>

<div class=\"card\">
<h2>Сводка качества</h2>
{html_table(["Модель", "Цепочек", "Precision", "Recall", "F1", "Coverage", "False Path Rate"], quality_rows, numeric_from=1)}
<p class=\"small\">Coverage — покрытие эталонных цепочек; False Path Rate — доля найденных цепочек, не совпавших с эталонными атаками.</p>
</div>

<div class=\"grid\">
{chart_quality}
</div>

<div class=\"card\">
<h2>Структурные характеристики моделей</h2>
{html_table(["Модель", "Вершины", "Ребра", "Средняя исходящая степень", "Плотность", "Построение, с", "Поиск, с"], graph_rows, numeric_from=1)}
</div>

<div class=\"grid\">
{chart_structure}
</div>

<div class=\"card\">
<h2>Лучшие найденные цепочки</h2>
<p>Показано до {top_chains} цепочек для каждой модели. Полные данные сохранены в <code>top_chains.csv</code>.</p>
{chains_html}
</div>

<p class=\"footer\">Отчет сформирован локальным модулем <code>attack_chain.visualize</code>. Все графики построены по сохраненному JSON-отчету анализа.</p>
</body>
</html>
"""


def bar_chart(report: Mapping[str, Any], field: str, title: str, source: str, lower_is_better: bool | None) -> str:
    values: List[tuple[str, float]] = []
    for model_name, model in model_items(report):
        data = _as_mapping(model.get(source))
        value = _to_float(data.get(field))
        if value is not None:
            values.append((model_label(model_name), value))
    if not values:
        return ""

    width = 560
    height = 260
    left = 160
    right = 20
    top = 38
    row_h = 42
    max_value = max(v for _, v in values) or 1.0
    chart_h = max(height, top + row_h * len(values) + 30)
    bar_max_w = width - left - right - 76
    rows = []
    for i, (name, value) in enumerate(values):
        y = top + i * row_h
        bar_w = 0 if max_value == 0 else value / max_value * bar_max_w
        rows.append(
            f'<text x="12" y="{y + 20}" font-size="13">{html.escape(name)}</text>'
            f'<rect x="{left}" y="{y}" width="{bar_w:.1f}" height="24" rx="6" fill="#60a5fa" />'
            f'<text x="{left + bar_w + 8:.1f}" y="{y + 17}" font-size="13">{_fmt(value)}</text>'
        )
    hint = "меньше лучше" if lower_is_better is True else "больше лучше" if lower_is_better is False else "интерпретируется по контексту"
    return (
        '<div class="card">'
        f'<h3>{html.escape(title)} <span class="badge">{hint}</span></h3>'
        f'<svg viewBox="0 0 {width} {chart_h}" role="img" aria-label="{html.escape(title)}">'
        f'<line x1="{left}" y1="{top - 8}" x2="{left}" y2="{chart_h - 20}" stroke="#e5e7eb" />'
        + "".join(rows)
        + "</svg></div>"
    )


def render_model_chains(model_name: str, model: Mapping[str, Any], top_chains: int) -> str:
    chains = model.get("chains", [])
    if not isinstance(chains, list) or not chains:
        return f"<h3>{html.escape(model_label(model_name))}</h3><p>Цепочки не найдены.</p>"
    parts = [f"<h3>{html.escape(model_label(model_name))}</h3>"]
    for rank, chain in enumerate(chains[: max(0, top_chains)], start=1):
        if not isinstance(chain, Mapping):
            continue
        event_ids = list(chain.get("event_ids", []) or [])
        event_types = list(chain.get("event_types", []) or [])
        timestamps = list(chain.get("timestamps", []) or [])
        edge_relations = list(chain.get("edge_relations", []) or [])
        score = _fmt(chain.get("score"))
        events = []
        for idx, event_id in enumerate(event_ids):
            event_type = str(event_types[idx]) if idx < len(event_types) else ""
            ts = str(timestamps[idx]) if idx < len(timestamps) else ""
            events.append(
                '<div class="event">'
                f'<div class="type">{html.escape(event_type)}</div>'
                f'<div class="id">{html.escape(str(event_id))}</div>'
                f'<div class="small">{html.escape(ts)}</div>'
                '</div>'
            )
            if idx < len(event_ids) - 1:
                rels = edge_relations[idx] if idx < len(edge_relations) else []
                rel_text = ", ".join(map(str, rels)) if isinstance(rels, list) else str(rels)
                events.append(f'<div class="arrow" title="{html.escape(rel_text)}">→</div>')
        parts.append(
            '<div class="chain">'
            f'<b>#{rank}</b> score={html.escape(score)}; длина={len(event_ids)}'
            f'<div class="timeline">{"".join(events)}</div>'
            '</div>'
        )
    return "\n".join(parts)


def html_table(headers: Sequence[str], rows: Sequence[Sequence[Any]], numeric_from: int | None = None) -> str:
    head = "".join(f"<th>{html.escape(str(h))}</th>" for h in headers)
    body_rows = []
    for row in rows:
        cells = []
        for idx, cell in enumerate(row):
            cls = " class=\"number\"" if numeric_from is not None and idx >= numeric_from else ""
            cells.append(f"<td{cls}>{html.escape(str(cell))}</td>")
        body_rows.append(f"<tr>{''.join(cells)}</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body_rows)}</tbody></table>"


def model_label(model_name: str) -> str:
    return MODEL_LABELS.get(model_name, model_name)


def _as_mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _to_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _fmt(value: Any, digits: int = 3) -> str:
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, list):
        return ", ".join(map(str, value))
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False)
    if value is None:
        return ""
    return str(value)
