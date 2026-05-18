from __future__ import annotations

import argparse
import sys
import time
from datetime import timedelta
from types import SimpleNamespace
from typing import Dict, List, Sequence

from .aggregation import AggregationConfig
from .dataset_generator import GeneratorConfig, SCENARIO_CATALOG, generate_dataset_file, save_scenario_catalog
from .graph_builders import (
    DEFAULT_HETEROGENEOUS_CONTEXT_PROFILE,
    HETEROGENEOUS_CONTEXT_PROFILES,
    build_aggregated_graph,
    build_event_graph,
    build_heterogeneous_projection_graph,
    build_sequence_graph,
)
from .io_utils import load_events, write_json
from .metrics import evaluate_chains, graph_metrics, ground_truth_chains
from .models import parse_timestamp
from .search import SearchConfig, TimeWeightedPathSearch
from .weights import WeightConfig
from .visualize import generate_visual_report


BUILDERS = {
    "sequence": build_sequence_graph,
    "event_graph": build_event_graph,
    "heterogeneous": build_heterogeneous_projection_graph,
    "aggregated": build_aggregated_graph,
}
MODEL_CHOICES = ["all", *BUILDERS.keys()]


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)

    if not argv:
        return interactive_main()
    command = argv[0]
    if command == "interactive":
        return interactive_main()
    if command == "generate":
        parser = _generate_parser()
        return run_generate(parser.parse_args(argv[1:]))
    if command == "analyze":
        parser = _analyze_parser(require_input=True)
        return run_analysis(parser.parse_args(argv[1:]))
    if command == "visualize":
        parser = _visualize_parser()
        return run_visualize(parser.parse_args(argv[1:]))

    parser = _analyze_parser(require_input=True)
    return run_analysis(parser.parse_args(argv))


def _analyze_parser(require_input: bool) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Восстановление цепочек атак по IAM-событиям")
    parser.add_argument("--input", required=require_input, help="JSON-файл с нормализованными или Keycloak-like событиями")
    parser.add_argument(
        "--model",
        choices=MODEL_CHOICES,
        default="all",
        help="Модель представления событий",
    )
    parser.add_argument("--output", default=None, help="Куда сохранить полный JSON-отчет")
    parser.add_argument(
        "--context-profile",
        choices=sorted(HETEROGENEOUS_CONTEXT_PROFILES.keys()),
        default=DEFAULT_HETEROGENEOUS_CONTEXT_PROFILE,
        help=(
            "Профиль контекстных сущностей для heterogeneous: "
            "user -> user_session -> user_session_ip -> identity -> access -> full. "
            "Для остальных моделей параметр игнорируется."
        ),
    )
    parser.add_argument("--delta-minutes", type=float, default=60.0, help="∆T для построения ребер")
    parser.add_argument("--tmax-minutes", type=float, default=120.0, help="Tmax для всего пути")
    parser.add_argument("--lmin", type=int, default=2, help="Lmin: минимальная длина цепочки")
    parser.add_argument("--lmax", type=int, default=6, help="Lmax: максимальная длина пути")
    parser.add_argument("--theta-edge", type=float, default=0.35, help="θe: минимальный вес ребра")
    parser.add_argument("--theta-path", type=float, default=0.45, help="θP: минимальная оценка цепочки")
    parser.add_argument("--top-n", type=int, default=50, help="N: максимальное число цепочек")
    parser.add_argument(
        "--max-next-per-node",
        type=int,
        default=12,
        help="Ограничение числа лучших продолжений из одной вершины DFS; 0 отключает",
    )
    parser.add_argument(
        "--only-maximal-paths",
        action="store_true",
        help="Возвращать только максимальные цепочки, которые нельзя продолжить с учетом ограничений",
    )
    parser.add_argument(
        "--dedup-overlap",
        type=float,
        default=0.65,
        help="Порог удаления похожих цепочек по коэффициенту Жаккара; 0 отключает",
    )
    parser.add_argument("--brute-force-min-errors", type=int, default=3, help="N для R1")
    return parser


def _visualize_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Визуализация JSON-отчета анализа")
    parser.add_argument("--input", required=True, help="JSON-отчет, созданный командой analyze --output")
    parser.add_argument("--output-dir", default="visual_report", help="Каталог для HTML/CSV-отчета")
    parser.add_argument("--top-chains", type=int, default=5, help="Сколько лучших цепочек вывести по каждой модели")
    return parser


def run_visualize(args) -> int:
    if args.top_chains < 0:
        raise SystemExit("--top-chains должен быть неотрицательным")
    outputs = generate_visual_report(args.input, args.output_dir, top_chains=args.top_chains)
    print(f"HTML-отчет сохранен: {outputs['html']}")
    print(f"CSV с метриками качества: {outputs['quality_csv']}")
    print(f"CSV со структурными метриками: {outputs['graph_csv']}")
    print(f"CSV с лучшими цепочками: {outputs['chains_csv']}")
    return 0


def _generate_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Генератор синтетического IAM-датасета с вкраплениями атак")
    parser.add_argument("--output", default="data/generated_events.json", help="Куда сохранить датасет")
    parser.add_argument("--normal-events", type=int, default=200, help="Количество обычных фоновых событий")
    parser.add_argument("--attacks", type=int, default=3, help="Количество вкрапленных атак")
    parser.add_argument("--users", type=int, default=50, help="Количество обычных пользователей")
    parser.add_argument("--admins", type=int, default=5, help="Количество администраторов")
    parser.add_argument("--duration-hours", type=float, default=24.0, help="Длительность временного окна датасета")
    parser.add_argument("--start-time", default="2026-04-01T00:00:00Z", help="Начало датасета в ISO-формате")
    parser.add_argument("--seed", type=int, default=42, help="Seed для воспроизводимости")
    parser.add_argument(
        "--scenarios",
        default="all",
        help="Сценарии через запятую или all. Доступные: " + ", ".join(SCENARIO_CATALOG),
    )
    parser.add_argument(
        "--catalog-output",
        default="data/attack_scenarios.json",
        help="Куда сохранить каталог описаний сценариев",
    )
    return parser


def run_generate(args) -> int:
    scenario_names = _parse_scenarios(args.scenarios)
    config = GeneratorConfig(
        normal_events=args.normal_events,
        attacks=args.attacks,
        users=args.users,
        admins=args.admins,
        start_time=parse_timestamp(args.start_time),
        duration_hours=args.duration_hours,
        seed=args.seed,
    )
    payload = generate_dataset_file(
        output_path=args.output,
        config=config,
        scenario_names=scenario_names,
        catalog_path=args.catalog_output,
    )
    metadata = payload.get("metadata", {}) if isinstance(payload, dict) else {}
    print(f"Датасет сохранен: {args.output}")
    print(f"Каталог сценариев сохранен: {args.catalog_output}")
    print(f"Событий всего: {metadata.get('total_events', 'n/a')}")
    print(f"Обычных событий: {metadata.get('normal_events_requested', args.normal_events)}")
    print(f"Атак: {metadata.get('attack_count_requested', args.attacks)}")
    for attack in metadata.get("attacks", []):
        print(f"  {attack['attack_id']}: {attack['scenario']} -> {' -> '.join(attack['event_types'])}")
    return 0


def run_analysis(args) -> int:
    events = load_events(args.input)
    weight_config = WeightConfig(delta_t=timedelta(minutes=args.delta_minutes))
    if args.lmin < 1:
        raise SystemExit("Lmin должен быть не меньше 1")
    if args.lmax < args.lmin:
        raise SystemExit("Lmax должен быть не меньше Lmin")
    if not 0.0 <= args.dedup_overlap <= 1.0:
        raise SystemExit("--dedup-overlap должен быть в диапазоне от 0 до 1")
    if args.context_profile != DEFAULT_HETEROGENEOUS_CONTEXT_PROFILE and args.model not in {"heterogeneous", "all"}:
        raise SystemExit("--context-profile применим только к модели heterogeneous или all")
    max_next_per_node = getattr(args, "max_next_per_node", 12)
    search_config = SearchConfig(
        min_path_length=args.lmin,
        max_path_length=args.lmax,
        max_path_duration=timedelta(minutes=args.tmax_minutes),
        min_edge_weight=args.theta_edge,
        min_path_score=args.theta_path,
        top_n=args.top_n,
        max_next_per_node=None if max_next_per_node <= 0 else max_next_per_node,
        only_maximal_paths=getattr(args, "only_maximal_paths", False),
        dedup_jaccard_threshold=args.dedup_overlap,
        weight_config=weight_config,
    )
    aggregation_config = AggregationConfig(brute_force_min_errors=args.brute_force_min_errors)
    truth = ground_truth_chains(events)

    selected = list(BUILDERS.keys()) if args.model == "all" else [args.model]
    report: Dict[str, object] = {
        "input": args.input,
        "input_event_count": len(events),
        "truth_chains": truth,
        "models": {},
        "parameters": {
            "delta_minutes": args.delta_minutes,
            "tmax_minutes": args.tmax_minutes,
            "lmin": args.lmin,
            "lmax": args.lmax,
            "theta_edge": args.theta_edge,
            "theta_path": args.theta_path,
            "top_n": args.top_n,
            "max_next_per_node": max_next_per_node,
            "only_maximal_paths": getattr(args, "only_maximal_paths", False),
            "dedup_overlap": args.dedup_overlap,
            "brute_force_min_errors": args.brute_force_min_errors,
            "context_profile": args.context_profile,
            "alpha_beta_gamma": [weight_config.alpha, weight_config.beta, weight_config.gamma],
            "mu": weight_config.mu,
        },
    }

    print(f"\nФайл: {args.input}")
    print(f"Событий: {len(events)}; эталонных атак: {len(truth)}")

    for model_name in selected:
        builder = BUILDERS[model_name]
        t0 = time.perf_counter()
        if model_name == "aggregated":
            graph = builder(events, weight_config, aggregation_config)
        elif model_name == "heterogeneous":
            graph = builder(events, weight_config, context_profile=args.context_profile)
        else:
            graph = builder(events, weight_config)
        build_seconds = time.perf_counter() - t0

        search = TimeWeightedPathSearch(search_config)
        t1 = time.perf_counter()
        chains = search.reconstruct(graph)
        search_seconds = time.perf_counter() - t1

        model_report = {
            "graph_metrics": graph_metrics(graph, chains),
            "quality_metrics": evaluate_chains(chains, graph, truth),
            "runtime": {
                "build_seconds": round(build_seconds, 6),
                "search_seconds": round(search_seconds, 6),
            },
            "metadata": graph.metadata,
            "chains": [chain.to_json(graph) for chain in chains],
        }
        report["models"][model_name] = model_report

        print(f"\n[{model_name}]")
        print(f"  nodes={model_report['graph_metrics']['nodes']} edges={model_report['graph_metrics']['edges']}")
        print(
            "  chains={chains_found} path_precision={path_precision_mean:.3f} "
            "path_recall={path_recall_mean:.3f} path_F1={path_f1_mean:.3f} "
            "truth_coverage={truth_coverage_mean:.3f} false_path_rate={false_path_rate:.3f}".format(
                **model_report["quality_metrics"]
            )
        )
        print(
            "  runtime: build={build_seconds:.6f}s search={search_seconds:.6f}s".format(
                **model_report["runtime"]
            )
        )
        for chain in chains[:5]:
            event_types = " -> ".join(graph.events[event_id].event_type for event_id in chain.event_ids)
            print(f"  {chain.score:.3f}: {event_types} ({', '.join(chain.event_ids)})")

    if args.output:
        write_json(args.output, report)
        print(f"\nОтчет сохранен: {args.output}")
    return 0


def interactive_main() -> int:
    print("Мини-интерфейс прототипа восстановления цепочек атак")
    print("1) Сгенерировать датасет")
    print("2) Проанализировать существующий датасет")
    print("3) Сгенерировать датасет и сразу проанализировать")
    mode = _prompt_choice("Выберите режим", ["1", "2", "3"], default="3")

    generated_input = None
    if mode in {"1", "3"}:
        print("\nПараметры генерации. Можно нажимать Enter, чтобы оставить значения по умолчанию.")
        output = _prompt_text("Файл датасета", "data/generated_events.json")
        normal_events = _prompt_int("Количество обычных событий", 200)
        attacks = _prompt_int("Количество атак", 3)
        users = _prompt_int("Количество пользователей", 50)
        admins = _prompt_int("Количество администраторов", 5)
        duration_hours = _prompt_float("Длительность датасета, часов", 24.0)
        seed = _prompt_int("Seed", 42)
        print("Доступные сценарии:")
        for name, meta in SCENARIO_CATALOG.items():
            print(f"  - {name}: {meta['name']}")
        scenarios = _prompt_text("Сценарии через запятую или all", "all")
        catalog_output = _prompt_text("Файл описания сценариев", "data/attack_scenarios.json")
        gen_args = SimpleNamespace(
            output=output,
            normal_events=normal_events,
            attacks=attacks,
            users=users,
            admins=admins,
            duration_hours=duration_hours,
            start_time="2026-04-01T00:00:00Z",
            seed=seed,
            scenarios=scenarios,
            catalog_output=catalog_output,
        )
        run_generate(gen_args)
        generated_input = output

    if mode in {"2", "3"}:
        print("\nПараметры анализа. Можно нажимать Enter, чтобы оставить значения по умолчанию.")
        default_input = generated_input or "data/sample_events.json"
        input_path = _prompt_text("Файл для анализа", default_input)
        model = _prompt_choice("Модель", MODEL_CHOICES, default="all")
        context_profile = _prompt_choice(
            "Профиль контекста heterogeneous",
            sorted(HETEROGENEOUS_CONTEXT_PROFILES.keys()),
            default=DEFAULT_HETEROGENEOUS_CONTEXT_PROFILE,
        )
        output = _prompt_text("Файл отчета JSON", "result_interactive.json")
        delta_minutes = _prompt_float("∆T для ребер, минут", 60.0)
        tmax_minutes = _prompt_float("Tmax для цепочки, минут", 120.0)
        lmin = _prompt_int("Lmin", 2)
        lmax = _prompt_int("Lmax", 6)
        theta_edge = _prompt_float("θe", 0.35)
        theta_path = _prompt_float("θP", 0.45)
        top_n = _prompt_int("Top-N цепочек", 50)
        max_next_per_node = _prompt_int("Максимум продолжений из одной вершины DFS, 0 = отключить", 12)
        only_maximal_paths = _prompt_bool("Возвращать только максимальные цепочки", False)
        dedup_overlap = _prompt_float("Порог похожести Жаккара для удаления дублей, 0 = отключить", 0.65)
        brute_force_min_errors = _prompt_int("Минимум LOGIN_ERROR для R1", 3)
        analyze_args = SimpleNamespace(
            input=input_path,
            model=model,
            output=output,
            context_profile=context_profile,
            delta_minutes=delta_minutes,
            tmax_minutes=tmax_minutes,
            lmin=lmin,
            lmax=lmax,
            theta_edge=theta_edge,
            theta_path=theta_path,
            top_n=top_n,
            max_next_per_node=max_next_per_node,
            only_maximal_paths=only_maximal_paths,
            dedup_overlap=dedup_overlap,
            brute_force_min_errors=brute_force_min_errors,
        )
        return run_analysis(analyze_args)

    return 0


def _parse_scenarios(value: str) -> List[str]:
    value = (value or "all").strip()
    if value.lower() == "all":
        return list(SCENARIO_CATALOG.keys())
    names = [item.strip() for item in value.split(",") if item.strip()]
    unknown = [name for name in names if name not in SCENARIO_CATALOG]
    if unknown:
        raise SystemExit("Неизвестные сценарии: " + ", ".join(unknown))
    return names


def _prompt_text(label: str, default: str) -> str:
    value = input(f"{label} [{default}]: ").strip()
    return value or default


def _prompt_int(label: str, default: int) -> int:
    while True:
        value = input(f"{label} [{default}]: ").strip()
        if not value:
            return default
        try:
            return int(value)
        except ValueError:
            print("Введите целое число.")


def _prompt_float(label: str, default: float) -> float:
    while True:
        value = input(f"{label} [{default}]: ").strip().replace(",", ".")
        if not value:
            return default
        try:
            return float(value)
        except ValueError:
            print("Введите число.")


def _prompt_choice(label: str, choices: Sequence[str], default: str) -> str:
    rendered = "/".join(choices)
    while True:
        value = input(f"{label} ({rendered}) [{default}]: ").strip()
        if not value:
            return default
        if value in choices:
            return value
        print("Допустимые значения: " + ", ".join(choices))


def _prompt_bool(label: str, default: bool) -> bool:
    default_text = "y" if default else "n"
    while True:
        value = input(f"{label} (y/n) [{default_text}]: ").strip().lower()
        if not value:
            return default
        if value in {"y", "yes", "д", "да", "true", "1"}:
            return True
        if value in {"n", "no", "н", "нет", "false", "0"}:
            return False
        print("Введите y/n или да/нет.")


if __name__ == "__main__":
    raise SystemExit(main())
