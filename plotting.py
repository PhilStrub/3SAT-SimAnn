import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm
from matplotlib.ticker import LinearLocator
import matplotlib.animation as animation
from mpl_toolkits.mplot3d import Axes3D
import imageio

# Plot a surface
def surf_plot_3D(X, Y, Z, color_description:str=None):
    fig, ax = plt.subplots(subplot_kw={"projection": "3d"})
    surf = ax.plot_surface(X, Y, Z, cmap=cm.coolwarm, alpha=0.9,
                       linewidth=0, antialiased=True)
    
    # A StrMethodFormatter is used automatically
    ax.zaxis.set_major_formatter('{x:.02f}')

    # Add a color bar
    if color_description is not None:
        cbar = plt.colorbar(surf, shrink=0.5, aspect=5)
        cbar.set_label(color_description)

    plt.show()
    return fig, ax


# Create a 3D scatter plot from 4 columns
def scat_plot_3D(X, Y, C, Z, color_description:str=None, cmap=cm.coolwarm):
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection='3d')
    sc = ax.scatter(X, Y, Z, c=C, cmap=cmap, s=50, alpha=0.8)
    
    # Add color bar
    if color_description is not None:
        cbar = plt.colorbar(sc, ax=ax, shrink=0.5)
        cbar.set_label(color_description)
    
    plt.show()
    return fig, ax
    

# Create a 3D animation
def animate_3D(fig, ax, name):
    
    # Function to update view angle
    def update(frame):
        ax.view_init(elev=30, azim=frame)  # Rotate azimuth
    num_frames = 480  # Full rotation
    ani = animation.FuncAnimation(fig, update, frames=num_frames, interval=50)

    # Save as GIF
    ani.save(name, writer="pillow", fps=24)

