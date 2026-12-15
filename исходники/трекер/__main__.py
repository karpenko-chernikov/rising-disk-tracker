"""Поднимающийся диск — единый CLI: трекер + симуляция."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ИСХОДНИКИ = Path(__file__).resolve().parents[1]
КОРЕНЬ = _ИСХОДНИКИ.parent
if str(_ИСХОДНИКИ) not in sys.path:
    sys.path.insert(0, str(_ИСХОДНИКИ))


def _cmd_метки(args: argparse.Namespace) -> int:
    from трекер.метки import запустить_метки

    return запустить_метки(
        r_мм=args.R_мм,
        диаметр_мм=args.диаметр_мм,
        масса_г=args.масса_г,
        id_диска=args.id,
        интерактив=args.интерактив,
        корень=КОРЕНЬ,
    )


def _cmd_обработать(args: argparse.Namespace) -> int:
    from трекер.обработка import запустить_обработку

    return запустить_обработку(
        корень=КОРЕНЬ,
        только=args.файл,
        force=args.force,
        мин_доля_трека=args.мин_доля_трека,
    )


def _cmd_смоделировать(args: argparse.Namespace) -> int:
    from модель.прогон import запустить_прогон

    запустить_прогон(
        корень=КОРЕНЬ,
        W_мм_с=args.W_мм_с,
        delta_мм=args.delta_мм,
        R_мм=args.R_мм,
        масса_г=args.масса_г,
        длительность_с=args.длительность_с,
        Y0_мм=args.Y0_мм,
        Z0_мм=args.Z0_мм,
        Omega0=args.Omega0,
    )
    return 0


def _cmd_исследования(args: argparse.Namespace) -> int:
    from модель.запуск_исследований import запустить_исследования

    return запустить_исследования(какие=args.какие)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="диск",
        description="Поднимающийся диск: метки, обработка видео, численная модель",
    )
    sub = parser.add_subparsers(dest="команда", required=True)

    p_метки = sub.add_parser("метки", help="PDF меток ArUco + yaml раскладки")
    p_метки.add_argument("--R-мм", dest="R_мм", type=float, default=None)
    p_метки.add_argument("--диаметр-мм", dest="диаметр_мм", type=float, default=None)
    p_метки.add_argument("--масса-г", dest="масса_г", type=float, default=None)
    p_метки.add_argument("--id", dest="id", type=str, default=None)
    p_метки.add_argument(
        "--интерактив",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Спрашивать недостающие поля (по умолчанию да)",
    )
    p_метки.set_defaults(func=_cmd_метки)

    p_обр = sub.add_parser("обработать", help="Разобрать видео из папки входящие/")
    p_обр.add_argument("--файл", type=str, default=None, help="Один файл вместо всей очереди")
    p_обр.add_argument(
        "--force",
        action="store_true",
        help="Не падать из‑за имени без n/d и из‑за низкой доли трека",
    )
    p_обр.add_argument(
        "--мин-доля-трека",
        dest="мин_доля_трека",
        type=float,
        default=0.30,
        help="Минимальная доля кадров с центром (по умолчанию 0.30)",
    )
    p_обр.set_defaults(func=_cmd_обработать)

    p_сим = sub.add_parser("смоделировать", help="Численный прогон модели → симуляция/")
    p_сим.add_argument("--W-мм-с", dest="W_мм_с", type=float, default=14.0, help="Скорость привода, мм/с")
    p_сим.add_argument("--delta-мм", dest="delta_мм", type=float, default=0.0, help="δ, мм (+ правее)")
    p_сим.add_argument("--R-мм", dest="R_мм", type=float, default=80.0, help="Радиус диска, мм")
    p_сим.add_argument("--масса-г", dest="масса_г", type=float, default=1000.0)
    p_сим.add_argument("--длительность-с", dest="длительность_с", type=float, default=20.0)
    p_сим.add_argument("--Y0-мм", dest="Y0_мм", type=float, default=40.0)
    p_сим.add_argument("--Z0-мм", dest="Z0_мм", type=float, default=0.0)
    p_сим.add_argument("--Omega0", dest="Omega0", type=float, default=0.8)
    p_сим.set_defaults(func=_cmd_смоделировать)

    p_иссл = sub.add_parser(
        "исследования",
        help="Пакет численных экспериментов → эксперименты/ (долго)",
    )
    p_иссл.add_argument(
        "какие",
        nargs="?",
        default="базовые",
        choices=["базовые", "продвинутые", "все", "gif-базовые", "gif-продвинутые"],
        help="Какой пакет запустить",
    )
    p_иссл.set_defaults(func=_cmd_исследования)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
