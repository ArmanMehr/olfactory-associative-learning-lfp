import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from pydantic import BaseModel, Field

from configs import get_configs
from figures.figures_base import get_td_results
from plotters import CorrelationPlotter
from utils.plot_utils import save_figure


class SupFigure2Config(BaseModel):
    scatter_marker: str = "."
    scatter_color: str = "k"
    scatter_width: float = 0.002
    scatter_alpha: float = 0.25

    regline_color: str = get_configs().INTIME_COMP_COLORS_1[1]
    regline_lw: float = 3

    xlabel: str = r"$\delta$"
    ylabel: str = r"$\mathrm{PAC_{norm}}$"

    text_color: str = get_configs().INTIME_COMP_COLORS_1[1]
    text_fontsize: int = 7
    text_fontweight: str = "bold"
    text_ha: str = "left"
    text_va: str = "top"

    r_text_pos: tuple[float, float] = (0.05, 0.95)
    p_text_pos: tuple[float, float] = (0.05, 0.89)

    n_columns: int = Field(default=3, gt=1)
    figsize_scale: tuple[float, float] = (2.5, 3)
    figure_name: str = "sup_figure_2"
    dpi: int = 300


def plot_sup_fig_2(config: SupFigure2Config) -> Figure:
    td_results = get_td_results()
    pvalues = np.array(td_results.pvalues)
    num_rats = len(td_results.delta)

    nrows = int(np.ceil(num_rats / config.n_columns))
    figsize = (
        nrows * config.figsize_scale[1],
        config.n_columns * config.figsize_scale[0],
    )
    fig, ax = plt.subplots(
        nrows, config.n_columns, figsize=figsize, layout="constrained"
    )

    scatter_kwargs = {
        "marker": config.scatter_marker,
        "color": config.scatter_color,
        "lw": config.scatter_width,
        "alpha": config.scatter_alpha,
    }

    regline_kwargs = {
        "color": config.regline_color,
        "lw": config.regline_lw,
    }

    row, col = 0, 0
    for ri in range(num_rats):
        plotter = CorrelationPlotter(
            data=[td_results.delta[ri], td_results.pac_data[ri]],
            scatter_kwargs=scatter_kwargs,
            regline_kwargs=regline_kwargs,
            title=f"Rat {ri + 1}",
            xlabel=config.xlabel,
            ylabel=config.ylabel,
        )
        plotter.plot(ax[row, col])

        text_kwargs = {
            "transform": ax[row, col].transAxes,
            "fontsize": config.text_fontsize,
            "fontweight": config.text_fontweight,
            "color": config.text_color,
            "ha": config.text_ha,
            "va": config.text_va,
        }

        ax[row, col].text(
            config.r_text_pos[0],
            config.r_text_pos[1],
            f"r = {td_results.corr_coef[ri].item():.3f}",
            **text_kwargs,
        )

        ax[row, col].text(
            config.p_text_pos[0],
            config.p_text_pos[1],
            f"p = {float(pvalues[ri]):.3f}",
            **text_kwargs,
        )

        col += 1
        if col + 1 > config.n_columns:
            col = 0
            row += 1

    num_plot_rem = (config.n_columns * (row + 1)) - num_rats
    if num_plot_rem > 0:
        for _ in range(num_plot_rem):
            ax[row, col].set_visible(False)

            col += 1
            if col + 1 > config.n_columns:
                col = 0
                row += 1
    return fig


def generate_sup_fig_2(
    config: SupFigure2Config | None = None,
    open_in_system: bool = False,
    save: bool = True,
) -> Figure:
    if config is None:
        config = SupFigure2Config()
    fig = plot_sup_fig_2(config)
    if save:
        save_figure(
            fig,
            figure_name=config.figure_name,
            dpi=config.dpi,
            open_in_system=open_in_system,
        )
    return fig


if __name__ == "__main__":
    generate_sup_fig_2(open_in_system=True, save=True)
