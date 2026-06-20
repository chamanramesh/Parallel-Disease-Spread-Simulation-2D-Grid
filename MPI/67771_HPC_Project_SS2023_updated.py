#!/usr/bin/env python
# File Name: 67771_HPC_Project_SS2023_updated.py
import argparse
import os
import random
import time
from io import BytesIO

import imageio.v2 as imageio
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import matplotlib.colors as mcolors
import numpy as np
from mpi4py import MPI

def parse_args():
    parser = argparse.ArgumentParser(
        description="MPI-based SIR epidemic simulation on a 2D grid."
    )
    parser.add_argument("--Nx", type=int, default=100,
                        help="number of columns in the grid")
    parser.add_argument("--Ny", type=int, default=100,
                        help="number of rows in the grid")
    parser.add_argument("-p", "--infection-prob", type=float, default=0.2,
                        help="probability of infection upon contact")
    parser.add_argument("-q", "--recovery-prob", type=float, default=0.3,
                        help="probability of recovery each step for infected")
    parser.add_argument("--t-immune", type=int, default=10,
                        help="duration of immunity before becoming susceptible again")
    parser.add_argument("-t", "--timesteps", type=int, default=5,
                        help="total number of timesteps to simulate")
    parser.add_argument("-i", "--initial-infections", type=int, default=5,
                        help="number of initial random infections")
    parser.add_argument("--output-dir", type=str, default="output_frames",
                        help="directory in which to save frames and GIF")
    parser.add_argument("--no-save", action="store_true",
                        help="if set, do not save frames or GIF")
    return parser.parse_args()

def main():
    args = parse_args()
    np.random.seed(69)
    random.seed(69)

    # MPI setup
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    # Create output directories (only on rank 0)
    gif_writer = None
    if rank == 0 and not args.no_save:
        gif_dir = os.path.join(args.output_dir, "gif")
        os.makedirs(gif_dir, exist_ok=True)
        gif_path = os.path.join(gif_dir, "disease_spread.gif")
        gif_writer = imageio.get_writer(gif_path, mode='I', duration=0.5)

    # Partition rows among processes
    if rank == 0:
        # Initialize full grid and timer
        full_grid  = np.zeros((args.Ny, args.Nx), dtype=int)
        full_timer = np.zeros((args.Ny, args.Nx), dtype=int)
        for _ in range(args.initial_infections):
            x = random.randrange(args.Nx)
            y = random.randrange(args.Ny)
            full_grid[y, x] = 1
        # split into `size` chunks, distributing any extra rows
        chunks = np.array_split(full_grid,  size, axis=0)
        timers = np.array_split(full_timer, size, axis=0)
        
        # gather and write frame
        if rank == 0 and not args.no_save:
            step = 0
            # Prepare output directories
            frame_dir = os.path.join(args.output_dir, "frames")
            os.makedirs(frame_dir, exist_ok=True)

            # Colormap and legend
            cmap = mcolors.ListedColormap(['#2b004f', 'teal', 'gold'])
            handles = [
                Patch(color='#2b004f', label='Susceptible (0)'),
                Patch(color='teal', label='Infected (1)'),
                Patch(color='gold', label='Recovered (2)')
            ]

            # Create plot
            fig, ax = plt.subplots(figsize=(6, 6), dpi=100)
            im = ax.imshow(full_grid, cmap=cmap, interpolation='nearest', vmin=0, vmax=2)
            ax.set_title(f"Step {step}", pad=10)
            ax.axis('off')
            ax.legend(handles=handles, loc='lower center',
                    bbox_to_anchor=(0.5, -0.08), ncol=3, frameon=False)
            fig.text(0.5, -0.12, f"(e) $t = {step}\\,s$", ha='center', fontsize=12)

            # Save PNG and PDF
            png_path = os.path.join(frame_dir, f"frame_{step:04d}.png")
            pdf_path = os.path.join(frame_dir, f"frame_{step:04d}.pdf")
            fig.savefig(png_path)
            fig.savefig(pdf_path, format='pdf')

            # Add to GIF from memory buffer
            buf = BytesIO()
            fig.savefig(buf, format='png')
            buf.seek(0)
            gif_writer.append_data(imageio.imread(buf))
            buf.close()

            plt.close(fig)  
        
    else:
        chunks = None
        timers = None

    # scatter variable-length chunks
    local_chunk = comm.scatter(chunks, root=0)
    local_timer_chunk = comm.scatter(timers, root=0)

    # Determine local dimensions and allocate halo arrays
    local_rows = local_chunk.shape[0]
    local_grid = np.zeros((local_rows + 2, args.Nx), dtype=int)
    local_timer = np.zeros_like(local_grid)
    # fill the interior
    local_grid[1:-1] = local_chunk
    local_timer[1:-1] = local_timer_chunk

    up = rank-1 if rank > 0 else MPI.PROC_NULL
    down = rank+1 if rank < size-1 else MPI.PROC_NULL

    comm.Barrier()
    t0 = MPI.Wtime()

    for step in range(1, args.timesteps+1):
        # halo exchange
        comm.Sendrecv(local_grid[1], dest=up, recvbuf=local_grid[0], source=up)
        comm.Sendrecv(local_grid[-2], dest=down, recvbuf=local_grid[-1], source=down)

        new_grid = local_grid.copy()
        new_timer = local_timer.copy()

        # update rules
        for y in range(1, local_rows+1):
            for x in range(args.Nx):
                state = local_grid[y, x]
                if state == 0:
                    # count infected neighbors
                    neigh_inf = 0
                    for dy in (-1,0,1):
                        for dx in (-1,0,1):
                            if dy==0 and dx==0: continue
                            ny = y+dy
                            nx = (x+dx) % args.Nx  # periodic BCs
                            if 0 <= ny < local_rows+2 and local_grid[ny, nx] == 1:
                                neigh_inf += 1
                    if neigh_inf and random.random() < args.infection_prob:
                        new_grid[y, x] = 1
                elif state == 1:
                    if random.random() < args.recovery_prob:
                        new_grid[y, x] = 2
                        new_timer[y, x] = args.t_immune
                else:  # state == 2 
                    new_timer[y, x] -= 1
                    if new_timer[y, x] <= 0:
                        new_grid[y, x] = 0

        local_grid, local_timer = new_grid, new_timer

        # gather and write frame
        if rank == 0 and not args.no_save and (step % 1 == 0 or step == args.timesteps):
            gathered = comm.gather(local_grid[1:-1], root=0)
            full = np.vstack(gathered)

            # Prepare output directories
            frame_dir = os.path.join(args.output_dir, "frames")
            os.makedirs(frame_dir, exist_ok=True)

            # Colormap and legend
            cmap = mcolors.ListedColormap(['#2b004f', 'teal', 'gold'])
            handles = [
                Patch(color='#2b004f', label='Susceptible (0)'),
                Patch(color='teal',       label='Infected (1)'),
                Patch(color='gold',       label='Recovered (2)')
            ]

            # Create plot
            fig, ax = plt.subplots(figsize=(6, 6), dpi=100)
            ax.imshow(full, cmap=cmap, interpolation='nearest', vmin=0, vmax=2)
            ax.set_title(f"Step {step}", pad=10)
            ax.axis('off')
            ax.legend(handles=handles, loc='lower center',
                      bbox_to_anchor=(0.5, -0.08), ncol=3, frameon=False)
            fig.text(0.5, -0.12, f"(e) $t = {step}\\,s$", ha='center', fontsize=12)

            # Save PNG and PDF
            png_path = os.path.join(frame_dir, f"frame_{step:04d}.png")
            pdf_path = os.path.join(frame_dir, f"frame_{step:04d}.pdf")
            fig.savefig(png_path)
            fig.savefig(pdf_path, format='pdf')

            # Add to GIF
            buf = BytesIO()
            fig.savefig(buf, format='png')
            buf.seek(0)
            gif_writer.append_data(imageio.imread(buf))
            buf.close()
            plt.close(fig)
        else:
            comm.gather(local_grid[1:-1], root=0)

    comm.Barrier()
    t1 = MPI.Wtime()

    if rank == 0:
        if not args.no_save:
            gif_writer.close()
            print(f"GIF saved to {gif_path}")
        print(f"Simulation took {t1-t0:.2f}s with {size} MPI ranks")

if __name__ == "__main__":
    main()
