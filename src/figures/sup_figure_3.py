from matplotlib.figure import Figure

from figures.figure_4 import Figure4Config, generate_figure_4

DEFAULT_SUPFIG3_CONFIG = Figure4Config(
    tlim_intime=(-0.2, 8),
    tlim_intime_repr=(-0.2, 8),
    pac_intime_axes=(slice(0, 4), slice(0, 12)),
    grid_dimensions=(4, 12),
    figure_name="sup_figure_3",
)


def generate_sup_fig_3(
    config: Figure4Config = DEFAULT_SUPFIG3_CONFIG,
    open_in_system: bool = False,
    save: bool = True,
) -> Figure:
    return generate_figure_4(config, open_in_system=open_in_system, save=save)


if __name__ == "__main__":
    generate_sup_fig_3(open_in_system=True)
