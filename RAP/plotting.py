"""Draw the same physical footprints used for collision and risk."""
import numpy as np
from matplotlib.patches import Circle, Polygon

def draw_footprint(ax, centre, yaw, kind, size, color, pedestrian_radius=0.3, alpha=0.3):
    if kind == 1:
        patch = Circle(centre, pedestrian_radius, facecolor=color, edgecolor=color, alpha=alpha)
    else:
        corners = np.array([[-1,-1], [1,-1], [1,1], [-1,1]]) * np.array([size[1], size[0]]) / 2
        cosine, sine = np.cos(yaw), np.sin(yaw)
        rotation = np.array([[cosine, -sine], [sine, cosine]])
        patch = Polygon(corners @ rotation.T + centre, facecolor=color, edgecolor=color, alpha=alpha)
    ax.add_patch(patch)
    return patch
