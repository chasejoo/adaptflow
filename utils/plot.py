import matplotlib

matplotlib.use('Agg')
from matplotlib import patches
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
from functools import partial
from mpl_toolkits.axes_grid1 import make_axes_locatable
import numpy as np
import os

def get_canvas_image(canvas):
    canvas.draw()
    out_image = np.frombuffer(canvas.tostring_rgb(), dtype='uint8')
    out_image = out_image.reshape(canvas.get_width_height()[::-1] + (3,))
    return out_image

def plot_value(env, value_fn, goal_observations, fig, ax, title=None, task_ij=None):
    maze_map = env.unwrapped.maze_map if hasattr(env.unwrapped, 'maze_map') else env.maze_map
    env_x, env_y = maze_map.shape[0], maze_map.shape[1]
    observations = np.array([[list(env.unwrapped.ij_to_xy([i, j])) for j in range(env_y)] for i in range(env_x)])
    obs_array = np.reshape(observations, [-1, observations.shape[-1]])
    # template_obs, _ = env.reset()
    # template_obs = template_obs[2:]
    obs_array1 = np.zeros((64, 29))
    obs_array1[..., :2] = obs_array
    obs_array1[..., 2:] = goal_observations[2:]
    goal_observations = np.tile(goal_observations, (64, 1))

    values = value_fn(obs_array1, task=goal_observations)
    mask = np.reshape(maze_map, -1)
    print('value:', (values*mask).mean())
    values = values.reshape(env_x, env_y)
    x, y = observations[:, :, 0], observations[:, :, 1]
    mesh = ax.pcolormesh(x, y, values, cmap='viridis', edgecolors='None')

    torso_x, torso_y = env.unwrapped._offset_x, env.unwrapped._offset_y
    S = env.unwrapped._maze_unit
    for i in range(env_x):
        for j in range(env_y):
            struct = maze_map[i][j]
            if struct == 1:
                rect = patches.Rectangle((j * S - torso_x - S / 2, i * S - torso_y - S / 2), S, S,
                                         linewidth=1, edgecolor='none', facecolor='grey', alpha=1.0)

                ax.add_patch(rect)
            elif not (i == task_ij[0] and j == task_ij[1]):
                current_value = values[i, j]
                neighbors = []
                if i > 0 and maze_map[i - 1][j] != 1:  # 上
                    neighbors.append((values[i - 1, j], 0, -1))
                if i < env_x - 1 and maze_map[i + 1][j] != 1:  # 下
                    neighbors.append((values[i + 1, j], 0, 1))
                if j > 0 and maze_map[i][j - 1] != 1:  # 左
                    neighbors.append((values[i, j - 1], -1, 0))
                if j < env_y - 1 and maze_map[i][j + 1] != 1:  # 右
                    neighbors.append((values[i, j + 1], 1, 0))

                # if neighbors and any(neighbor[0] > current_value for neighbor in neighbors):
                max_value, dx, dy = max(neighbors, key=lambda n: n[0])
                arrow_start_x = j * S - torso_y  
                arrow_start_y = i * S - torso_x
                arrow_dx = dx * S * 0.3 
                arrow_dy = dy * S * 0.3
                ax.arrow(
                    arrow_start_x, arrow_start_y, arrow_dx, arrow_dy,
                    head_width=S * 0.2, head_length=S * 0.3, fc='red', ec='red', linewidth=1.0
                )

    ax.scatter(task_ij[1] * S - torso_y, task_ij[0] * S -torso_x, s=50, c='red', marker='*')

    divider = make_axes_locatable(ax)
    cax = divider.append_axes('right', size='5%', pad=0.05)
    fig.colorbar(mesh, cax=cax, orientation='vertical')
    if title:
        ax.set_title(title)

def plot_traj(env, trajectories, ax):
    maze_map = env.unwrapped.maze_map if hasattr(env.unwrapped, 'maze_map') else env.maze_map
    env_x, env_y = maze_map.shape[0], maze_map.shape[1]
    from itertools import cycle
    color_cycle = plt.rcParams['axes.prop_cycle'].by_key()['color']
    color_list = cycle(color_cycle)

    for color, trajectory in zip(color_list, trajectories):
        obs = trajectory
        all_x = obs[:, 0]
        all_y = obs[:, 1]
        ax.plot(all_x, all_y, color=color, linewidth=0.7)

    torso_x, torso_y = env.unwrapped._offset_x, env.unwrapped._offset_y

    S = env.unwrapped._maze_unit
    for i in range(env_x):
        for j in range(env_y):
            struct = maze_map[i][j]
            if struct == 1:
                rect = patches.Rectangle((j * S - torso_x - S / 2, i * S - torso_y - S / 2), S, S,
                                         linewidth=1, edgecolor='none', facecolor='grey', alpha=1.0)

                ax.add_patch(rect)




def gc_image(env, value_fn, task, task_id, is_save=False, save_path=None):
    plt.rc('font', family='sans-serif', size=14)
    plt.rcParams.update({
        'axes.titlesize': 18,
        'axes.labelsize': 16,
        'xtick.labelsize': 14,
        'ytick.labelsize': 14,
        'legend.fontsize': 16,
    })
    fig = plt.figure(tight_layout=False, figsize=(6, 6))
    # figsize = (12, 6)
    canvas = FigureCanvas(fig)
    for i in range(1):
        task_infos = env.unwrapped.task_infos if hasattr(env.unwrapped, 'task_infos') else env.task_infos

        ax = fig.add_subplot(1, 1, i + 1)
        task_xy = np.array(task_infos[task_id]['goal_xy'])
        task_ij = np.array(task_infos[task_id]['goal_ij'])
        # ax = fig.add_subplot(2, 2, 0 + 1)
        goal_observation = task_xy
        plot_value(env, value_fn, task, fig, ax, task_ij=task_ij)
        ax.set_xlabel(xlabel='Step={}000000'.format(i+1))
    fig.suptitle('FQL', fontsize=18)
    image = get_canvas_image(canvas)
    if is_save:
        plt.savefig(os.path.join(save_path, f'value_{task_id}.pdf'), dpi=600)
    plt.close(fig)
    return image

def gc_traj(env, dataset, is_save=False, save_path=None):
    plt.rc('font', family='sans-serif', size=14)
    plt.rcParams.update({
        'axes.titlesize': 18,
        'axes.labelsize': 16,
        'xtick.labelsize': 14,
        'ytick.labelsize': 14,
        'legend.fontsize': 16,
    })

    fig = plt.figure(tight_layout=False)
    canvas = FigureCanvas(fig)

    fig, ax = plt.subplots()
    trajectories = dataset.dataset.split_array()
    plot_traj(env, trajectories, ax)

    image = get_canvas_image(canvas)
    if is_save:
        plt.savefig(os.path.join(save_path, 'traj.png'), dpi=500)
    plt.close(fig)
    return image