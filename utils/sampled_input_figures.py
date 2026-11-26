"""Shared font setup for the sampled-input figures."""

from pathlib import Path

from matplotlib import font_manager
import matplotlib.pyplot as plt


def configure_mac_sampling_font():
    font=Path('/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc')
    font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({'font.family':font_manager.FontProperties(fname=str(font)).get_name(),
                         'font.size':11,'axes.unicode_minus':False})
