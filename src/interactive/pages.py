from dataclasses import dataclass
from typing import Any, Callable

from pydantic import BaseModel

from figures.figure_2 import Figure2Config, generate_figure_2
from figures.figure_3 import DEFAULT_FIGURE3_CONFIG, generate_figure_3
from figures.figure_4 import Figure4Config, generate_figure_4
from figures.figure_5 import Figure5Config, generate_figure_5
from figures.sup_figure_2 import SupFigure2Config, generate_sup_fig_2
from figures.sup_figure_3 import DEFAULT_SUPFIG3_CONFIG, generate_sup_fig_3


@dataclass
class FigurePage:
    name: str
    label: str
    config_class: type[BaseModel]
    generate: Callable[..., Any]
    default_config: BaseModel | None = None
    auto_generate: bool = True


PAGES: list[FigurePage] = [
    FigurePage(
        name="figure_2",
        label="Figure 2 — Spectrogram",
        config_class=Figure2Config,
        generate=generate_figure_2,
    ),
    FigurePage(
        name="figure_3",
        label="Figure 3 — Spectrogram (Ch 2)",
        config_class=Figure2Config,
        generate=generate_figure_3,
        default_config=DEFAULT_FIGURE3_CONFIG,
    ),
    FigurePage(
        name="figure_4",
        label="Figure 4 — PAC Analysis",
        config_class=Figure4Config,
        generate=generate_figure_4,
    ),
    FigurePage(
        name="figure_5",
        label="Figure 5 — PAC Intime",
        config_class=Figure5Config,
        generate=generate_figure_5,
    ),
    FigurePage(
        name="sup_figure_2",
        label="Sup Figure 2 — TD Correlation",
        config_class=SupFigure2Config,
        generate=generate_sup_fig_2,
    ),
    FigurePage(
        name="sup_figure_3",
        label="Sup Figure 3 — PAC Intime (Extended)",
        config_class=Figure5Config,
        generate=generate_sup_fig_3,
        default_config=DEFAULT_SUPFIG3_CONFIG,
    ),
]
