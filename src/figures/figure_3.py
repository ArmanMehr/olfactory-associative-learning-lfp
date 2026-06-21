from matplotlib.figure import Figure

from figures.figure_2 import Figure2Config, generate_figure_2

DEFAULT_FIGURE3_CONFIG = Figure2Config(
    channel=2, figure_name="figure_3", clim_spectrogram=(0, 0.03)
)


def generate_figure_3(
    config: Figure2Config = DEFAULT_FIGURE3_CONFIG,
    open_in_system: bool = False,
    save: bool = True,
) -> Figure:
    return generate_figure_2(config, open_in_system=open_in_system, save=save)


if __name__ == "__main__":
    generate_figure_3(open_in_system=True)
