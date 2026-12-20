# Research snapshot V9.7

The accepted visual reference is V9.2r, an HDR replay. V9.7 is a grid sensitivity experiment. V9.8 is a proposal. This branch does not implement multi-GPU transport.

## Linux handoff

Use a fresh checkout for new experiments. Keep the published scorecards unchanged. Current scripts use fixed output names and may overwrite runs. The validated machine ran Windows, Isaac Sim 5.1 and a separate Python 3.13 analysis environment. The Linux commands below are a porting checklist, not a verified Linux run.

1. Run the CPU tests from the repository root with NumPy and Pillow installed. Use python -m unittest discover -s tests -q. For analysis install scipy, opencv-python-headless, imageio-ffmpeg and torch in that environment. Use scripts/prepare_evis.py as described in README.md. For real data add dv-processing and clone the official neuromorphicsystems/IEBCS revision 8fdab5c under third_party/IEBCS. Configure MARS_AEDAT_ROOT and MARS_ALIGNMENT_MANIFEST only for private experiments. Set MARS_CJK_FONT for legacy plots.
2. For a new capture, prepare terrain and the EVIS adapter first. Use the Linux Isaac Sim Python launcher with -m src.isaac_app --config configs/volume92.json --experiments configs/volume86-run.json --batch outputs/volume92 --evis third_party/EVIS-isaac from the checkout. Run python regional_replay92.py in the analysis environment. The Windows D3D12 option does not apply on Linux.
3. Alternatively restore a private snapshot at the project root. Required for V9.7 are assets/marslab_terrain/crater/terrain.json, outputs/volume92/gust_front/{environment_config.json,camera_config.json,background.npz,volume/*.npz} and outputs/volume92r/gust_front/{optical_depth/*.npy,replay.csv,events.npz}. The public repository excludes private recordings, simulation caches, terrain downloads and third-party runtimes.
4. In sequence run python solver97.py ref coarse fine, python render97.py fixed ref coarse fine avg, python qa97.py and python report97.py. The last command reuses existing benchmark directories. Use new identifiers for new scorecards. Check outputs/event97/summary.csv, paired.csv, budget.csv and common.csv against docs/storm-reference/results97. The repository includes the original published measurements for comparison.
5. First reproduce the 0.5 m case. Match all 101 archived fields at rtol 1e-5 and atol 1e-6 before interpreting changes. Track flux balance and residual velocity divergence. A smaller voxel does not guarantee a converged solution.

## GPU planning

NumPy runs on CPU. Two 24 GiB cards do not provide a single automatic 48 GiB allocation. Start with independent jobs after porting the computational kernels. Benchmark peak memory, data transfer, runtime and numerical differences against the CPU reference. A shared simulation requires explicit partitioning and halo exchange for transport, diffusion and every pressure iteration. Validate boundary fluxes and cross-partition continuity. Keep high-resolution dust effects in world coordinates across the domain.

## Evidence

See docs/storm-reference/event93.md, event95.md, event96.md, event97.md and benchmarks/README.md. The 30 Hz V9.7 analysis uses linear HDR input. V9.4 uses inverse-sRGB display data. Do not mix their counts or the 100 ms V9.6 diagnostic with 33.33 ms benchmarks.
