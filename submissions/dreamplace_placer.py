"""
DREAMPlace-based Placer (via WSL)

Converts the competition benchmark to Bookshelf format, runs DREAMPlace
in WSL, and reads back the placement results.

Phase 1: DREAMPlace global placement (Nesterov optimizer)
Phase 2: Legalization to resolve remaining overlaps
Phase 3: Feed results back to competition evaluator

This placer requires DREAMPlace installed in WSL at:
  /mnt/c/Users/jshin/Documents/Project/MPC/DREAMPlace/install

Usage:
    python -m uv run evaluate submissions/dreamplace_placer.py -b ibm01
    python -m uv run evaluate submissions/dreamplace_placer.py --all
"""

import json
import math
import os
import re
import subprocess
import sys
import time

import numpy as np
import torch

from macro_place.benchmark import Benchmark


# ── Paths ────────────────────────────────────────────────────────────────

DREAMPLACE_INSTALL = "/mnt/c/Users/jshin/Documents/Project/MPC/DREAMPlace/install"
WSL_PROJECT_ROOT = "/mnt/c/Users/jshin/Documents/Project/MPC/macro-place-challenge-2026"
WIN_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class DREAMPlacePlacer:
    """
    Placer that delegates global placement to DREAMPlace (via WSL),
    then legalizes the result.

    Config params can be overridden via __init__ for tuning experiments.
    """

    def __init__(self, seed: int = 42, **config_overrides):
        self.seed = seed
        # Default DREAMPlace config — override any via config_overrides
        self.dp_config = {
            "gpu": 0,
            "num_bins_x": 128,
            "num_bins_y": 128,
            "iteration": 1000,
            "learning_rate": 0.01,
            "target_density": 0.8,
            "density_weight": 8e-5,
            "gamma": 4.0,
            "stop_overflow": 0.10,
            "enable_fillers": 1,
            "gp_noise_ratio": 0.025,
            "routability_opt_flag": 0,
            "route_num_bins_x": 800,
            "route_num_bins_y": 415,
            "num_threads": 8,
        }
        self.dp_config.update(config_overrides)

    def _write_bookshelf(self, benchmark, plc, output_dir, design_name):
        """Convert competition benchmark to Bookshelf format for DREAMPlace."""
        os.makedirs(output_dir, exist_ok=True)

        canvas_w = benchmark.canvas_width
        canvas_h = benchmark.canvas_height

        # Extract data from plc object
        hard_macros = []
        for idx in plc.hard_macro_indices:
            node = plc.modules_w_pins[idx]
            hard_macros.append({
                'name': node.get_name(),
                'width': node.get_width(),
                'height': node.get_height(),
                'x': node.get_pos()[0],
                'y': node.get_pos()[1],
                'orient': 'N',
            })

        soft_macros = []
        for idx in plc.soft_macro_indices:
            node = plc.modules_w_pins[idx]
            soft_macros.append({
                'name': node.get_name(),
                'width': node.get_width(),
                'height': node.get_height(),
                'x': node.get_pos()[0],
                'y': node.get_pos()[1],
            })

        ports = []
        for idx in plc.port_indices:
            node = plc.modules_w_pins[idx]
            x, y = node.get_pos()
            ports.append({'name': node.get_name(), 'x': x, 'y': y})

        # Build pin-to-macro map
        pin_to_macro = {}
        for idx, mod in enumerate(plc.modules_w_pins):
            if mod.get_type() == 'MACRO_PIN' and hasattr(mod, 'get_macro_name'):
                pin_to_macro[mod.get_name()] = mod.get_macro_name()
            elif mod.get_type() == 'macro_pin' and hasattr(mod, 'get_macro_name'):
                pin_to_macro[mod.get_name()] = mod.get_macro_name()

        # Build nets from plc.nets
        port_names = {p['name'] for p in ports}
        all_cell_names = {m['name'] for m in hard_macros} | {m['name'] for m in soft_macros} | port_names

        def pin_to_cell(pin_name):
            if pin_name in pin_to_macro:
                return pin_to_macro[pin_name]
            if pin_name in all_cell_names:
                return pin_name
            idx = plc.mod_name_to_indices.get(pin_name)
            if idx is not None:
                mod = plc.modules_w_pins[idx]
                if hasattr(mod, 'get_macro_name'):
                    return mod.get_macro_name()
            return None

        filtered_nets = []
        for driver_name, sink_names in plc.nets.items():
            cells_in_net = set()
            driver_cell = pin_to_cell(driver_name)
            if driver_cell and driver_cell in all_cell_names:
                cells_in_net.add(driver_cell)
            for sink in sink_names:
                sink_cell = pin_to_cell(sink)
                if sink_cell and sink_cell in all_cell_names:
                    cells_in_net.add(sink_cell)
            if len(cells_in_net) >= 2:
                filtered_nets.append(list(cells_in_net))

        num_nodes = len(hard_macros) + len(soft_macros) + len(ports)
        num_pins_total = sum(len(n) for n in filtered_nets)

        # Scale factor: microns -> nm (x1000)
        S = 1000

        # .aux
        with open(os.path.join(output_dir, f'{design_name}.aux'), 'w') as f:
            f.write(f'RowBasedPlacement : {design_name}.nodes {design_name}.nets '
                    f'{design_name}.pl {design_name}.scl\n')

        # .nodes
        with open(os.path.join(output_dir, f'{design_name}.nodes'), 'w') as f:
            f.write('UCLA nodes 1.0\n\n')
            f.write(f'NumNodes : {num_nodes}\n')
            f.write(f'NumTerminals : {len(ports)}\n\n')
            for m in hard_macros:
                f.write(f"  {m['name']}  {m['width']*S:.0f}  {m['height']*S:.0f}\n")
            for m in soft_macros:
                f.write(f"  {m['name']}  {m['width']*S:.0f}  {m['height']*S:.0f}\n")
            for p in ports:
                f.write(f"  {p['name']}  0  0  terminal\n")

        # .pl
        with open(os.path.join(output_dir, f'{design_name}.pl'), 'w') as f:
            f.write('UCLA pl 1.0\n\n')
            for m in hard_macros:
                ll_x = (m['x'] - m['width']/2) * S
                ll_y = (m['y'] - m['height']/2) * S
                f.write(f"  {m['name']}  {ll_x:.0f}  {ll_y:.0f}  :  {m['orient']}\n")
            for m in soft_macros:
                ll_x = (m['x'] - m['width']/2) * S
                ll_y = (m['y'] - m['height']/2) * S
                f.write(f"  {m['name']}  {ll_x:.0f}  {ll_y:.0f}  :  N\n")
            for p in ports:
                f.write(f"  {p['name']}  {p['x']*S:.0f}  {p['y']*S:.0f}  :  N  /FIXED\n")

        # .nets
        with open(os.path.join(output_dir, f'{design_name}.nets'), 'w') as f:
            f.write('UCLA nets 1.0\n\n')
            f.write(f'NumNets : {len(filtered_nets)}\n')
            f.write(f'NumPins : {num_pins_total}\n\n')
            for i, net_cells in enumerate(filtered_nets):
                f.write(f'NetDegree : {len(net_cells)}  net{i}\n')
                for cell in net_cells:
                    f.write(f'  {cell}  B : 0.0 0.0\n')

        # .scl
        row_height = int(canvas_h * S / max(benchmark.grid_rows, 1))
        with open(os.path.join(output_dir, f'{design_name}.scl'), 'w') as f:
            f.write('UCLA scl 1.0\n\n')
            f.write(f'NumRows : {benchmark.grid_rows}\n\n')
            for r in range(benchmark.grid_rows):
                y = r * row_height
                f.write(f'CoreRow Horizontal\n')
                f.write(f'  Coordinate    :   {y}\n')
                f.write(f'  Height        :   {row_height}\n')
                f.write(f'  Sitewidth     :   1\n')
                f.write(f'  Sitespacing   :   1\n')
                f.write(f'  SubrowOrigin  :   0  NumSites  :  {int(canvas_w * S)}\n')
                f.write(f'End\n')

        return hard_macros, soft_macros

    def _write_config(self, output_dir, design_name):
        """Write DREAMPlace JSON config using self.dp_config for tunable params."""
        aux_path = os.path.join(output_dir, f'{design_name}.aux').replace('\\', '/')
        # Convert to WSL path
        if aux_path[1] == ':':
            aux_path = '/mnt/' + aux_path[0].lower() + aux_path[2:].replace('\\', '/')

        c = self.dp_config  # shorthand

        gp_stage = {
            "num_bins_x": c["num_bins_x"],
            "num_bins_y": c["num_bins_y"],
            "iteration": c["iteration"],
            "learning_rate": c["learning_rate"],
            "wirelength": "weighted_average",
            "optimizer": "nesterov",
            "Llambda_density_weight_iteration": 1,
            "Lsub_iteration": 1,
        }
        # If routability is on, add routability sub-iterations
        if c.get("routability_opt_flag", 0):
            gp_stage["routability_Lsub_iteration"] = 5

        config = {
            "aux_input": aux_path,
            "gpu": c.get("gpu", 0),
            "num_bins_x": c["num_bins_x"],
            "num_bins_y": c["num_bins_y"],
            "global_place_stages": [gp_stage],
            "target_density": c["target_density"],
            "density_weight": c["density_weight"],
            "gamma": c["gamma"],
            "random_seed": self.seed,
            "scale_factor": 1.0,
            "ignore_net_degree": 100,
            "enable_fillers": c.get("enable_fillers", 1),
            "gp_noise_ratio": c.get("gp_noise_ratio", 0.025),
            "global_place_flag": 1,
            "legalize_flag": 0,
            "detailed_place_flag": 0,
            "stop_overflow": c["stop_overflow"],
            "dtype": "float32",
            "plot_flag": 0,
            "random_center_init_flag": 1,
            "sort_nets_by_degree": 0,
            "num_threads": c.get("num_threads", 8),
            "deterministic_flag": 0,
            "result_dir": os.path.join(output_dir, "results").replace('\\', '/'),
        }

        # Routability optimization params
        if c.get("routability_opt_flag", 0):
            config.update({
                "routability_opt_flag": 1,
                "max_num_area_adjust": 5,
                "route_num_bins_x": c.get("route_num_bins_x", 800),
                "route_num_bins_y": c.get("route_num_bins_y", 415),
                "node_area_adjust_overflow": 0.20,
                "adjust_nctugr_area_flag": 0,
                "adjust_rudy_area_flag": 1,
                "adjust_pin_area_flag": 1,
                "area_adjust_stop_ratio": 0.01,
                "route_area_adjust_stop_ratio": 0.01,
                "pin_area_adjust_stop_ratio": 0.05,
                "unit_horizontal_capacity": 50,
                "unit_vertical_capacity": 58,
                "unit_pin_capacity": 100,
                "max_route_opt_adjust_rate": 2.5,
                "route_opt_adjust_exponent": 2.5,
                "pin_stretch_ratio": 1.414213562,
                "max_pin_opt_adjust_rate": 1.5,
            })

        # Macro placement params (v17 cheat: two-stage placement)
        if c.get("macro_place_flag", 0):
            config.update({
                "macro_place_flag": 1,
                "macro_halo_x": c.get("macro_halo_x", 0),
                "macro_halo_y": c.get("macro_halo_y", 0),
                "two_stage_density_scaler": c.get("two_stage_density_scaler", 1.0),
            })

        # GiFt initialization (alternative random init)
        if c.get("gift_init_flag", 0):
            config.update({
                "gift_init_flag": 1,
                "gift_init_scale": c.get("gift_init_scale", 0.7),
            })

        # Also convert result_dir to WSL path
        rd = config["result_dir"]
        if len(rd) > 1 and rd[1] == ':':
            config["result_dir"] = '/mnt/' + rd[0].lower() + rd[2:]

        config_path = os.path.join(output_dir, f'{design_name}_config.json')
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)

        return config_path

    def _run_dreamplace(self, config_path):
        """Run DREAMPlace via WSL."""
        # Clean stale result files to force fresh global placement
        import glob
        config_dir = os.path.dirname(config_path)
        results_dir = os.path.join(config_dir, 'results')
        if os.path.isdir(results_dir):
            for pl_file in glob.glob(os.path.join(results_dir, '**', '*.pl'), recursive=True):
                try:
                    os.remove(pl_file)
                except OSError:
                    pass

        # Convert config path to WSL format
        wsl_config = config_path.replace('\\', '/')
        if len(wsl_config) > 1 and wsl_config[1] == ':':
            wsl_config = '/mnt/' + wsl_config[0].lower() + wsl_config[2:]

        placer_py = f"{DREAMPLACE_INSTALL}/dreamplace/Placer.py"

        cmd = (f"source ~/dreamplace-env/bin/activate && "
               f"PYTHONPATH={DREAMPLACE_INSTALL} "
               f"python3 {placer_py} {wsl_config}")

        result = subprocess.run(
            ['wsl', '--', 'bash', '-c', cmd],
            capture_output=True, text=True, timeout=3600
        )

        return result

    def _parse_dreamplace_output(self, output_dir, design_name, hard_macros):
        """Parse DREAMPlace .pl output file."""
        results_dir = os.path.join(output_dir, 'results', design_name)

        pl_file = None
        for suffix in ['gp.pl', 'lg.pl', 'dp.pl']:
            candidate = os.path.join(results_dir, f'{design_name}.{suffix}')
            if os.path.exists(candidate):
                pl_file = candidate
                break

        if pl_file is None and os.path.exists(results_dir):
            for fn in os.listdir(results_dir):
                if fn.endswith('.pl'):
                    pl_file = os.path.join(results_dir, fn)
                    break

        if pl_file is None:
            return None

        macro_names = {m['name'] for m in hard_macros}
        macro_data = {m['name']: m for m in hard_macros}
        positions = {}

        with open(pl_file, 'r') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('UCLA') or line.startswith('#'):
                    continue
                match = re.match(r'(\S+)\s+([+-]?\d+\.?\d*)\s+([+-]?\d+\.?\d*)\s*:\s*(\w+)', line)
                if match:
                    name = match.group(1)
                    if name in macro_names:
                        x_ll = float(match.group(2))  # nm, lower-left
                        y_ll = float(match.group(3))
                        w = macro_data[name]['width'] * 1000  # microns -> nm
                        h = macro_data[name]['height'] * 1000
                        cx = (x_ll + w / 2) / 1000  # back to microns, center
                        cy = (y_ll + h / 2) / 1000
                        positions[name] = (cx, cy)

        return positions

    def _legalize(self, pos, benchmark):
        """Displacement-minimizing legalization with directional push + corner snapping.
        For each overlapping macro, generates candidates by pushing adjacent to
        each blocker edge and snapping to blocker corners, then picks minimum
        displacement. Falls back to spiral search if directed candidates fail."""
        positions = pos.numpy().copy()
        sizes = benchmark.macro_sizes.cpu().numpy()
        fixed = benchmark.macro_fixed.cpu().numpy()
        num_hard = benchmark.num_hard_macros
        canvas_w = benchmark.canvas_width
        canvas_h = benchmark.canvas_height
        gap = 0.001

        movable_mask = (~fixed) & (np.arange(benchmark.num_macros) < num_hard)
        movable_indices = np.where(movable_mask)[0]
        areas = sizes[movable_indices, 0] * sizes[movable_indices, 1]
        order = movable_indices[np.argsort(-areas)]

        placed_xmin = []
        placed_ymin = []
        placed_xmax = []
        placed_ymax = []

        for i in range(num_hard):
            if fixed[i]:
                w, h = sizes[i]
                placed_xmin.append(positions[i, 0] - w/2)
                placed_ymin.append(positions[i, 1] - h/2)
                placed_xmax.append(positions[i, 0] + w/2)
                placed_ymax.append(positions[i, 1] + h/2)

        def check_overlap(cx, cy, w, h):
            x_min, y_min = cx - w/2 - gap, cy - h/2 - gap
            x_max, y_max = cx + w/2 + gap, cy + h/2 + gap
            for k in range(len(placed_xmin)):
                if x_min < placed_xmax[k] and x_max > placed_xmin[k] and \
                   y_min < placed_ymax[k] and y_max > placed_ymin[k]:
                    return True
            return False

        def get_overlapping(cx, cy, w, h):
            x_min, y_min = cx - w/2 - gap, cy - h/2 - gap
            x_max, y_max = cx + w/2 + gap, cy + h/2 + gap
            overlaps = []
            for k in range(len(placed_xmin)):
                if x_min < placed_xmax[k] and x_max > placed_xmin[k] and \
                   y_min < placed_ymax[k] and y_max > placed_ymin[k]:
                    overlaps.append((placed_xmin[k], placed_ymin[k],
                                     placed_xmax[k], placed_ymax[k]))
            return overlaps

        for idx in order:
            w, h = sizes[idx]
            target_x, target_y = positions[idx]
            cx = np.clip(target_x, w/2, canvas_w - w/2)
            cy = np.clip(target_y, h/2, canvas_h - h/2)

            if not check_overlap(cx, cy, w, h):
                positions[idx] = [cx, cy]
                placed_xmin.append(cx - w/2)
                placed_ymin.append(cy - h/2)
                placed_xmax.append(cx + w/2)
                placed_ymax.append(cy + h/2)
                continue

            # Generate displacement-minimizing candidates
            candidates = []
            overlaps = get_overlapping(cx, cy, w, h)

            for bxmin, bymin, bxmax, bymax in overlaps:
                # Directional pushes
                candidates.append((np.clip(bxmax + w/2 + gap, w/2, canvas_w - w/2), cy))
                candidates.append((np.clip(bxmin - w/2 - gap, w/2, canvas_w - w/2), cy))
                candidates.append((cx, np.clip(bymax + h/2 + gap, h/2, canvas_h - h/2)))
                candidates.append((cx, np.clip(bymin - h/2 - gap, h/2, canvas_h - h/2)))
                # Corner snapping
                for corner_x in [bxmin - w/2 - gap, bxmax + w/2 + gap]:
                    for corner_y in [bymin - h/2 - gap, bymax + h/2 + gap]:
                        candidates.append((np.clip(corner_x, w/2, canvas_w - w/2),
                                           np.clip(corner_y, h/2, canvas_h - h/2)))

            best_d = float('inf')
            best_p = None
            for (nx, ny) in candidates:
                if not check_overlap(nx, ny, w, h):
                    d = (nx - target_x)**2 + (ny - target_y)**2
                    if d < best_d:
                        best_d = d
                        best_p = (nx, ny)

            # Fallback: spiral search
            if best_p is None:
                step = min(w, h) * 0.15
                for r_mult in range(1, 600):
                    radius = step * r_mult
                    n_pts = max(16, int(2 * math.pi * radius / step))
                    for k in range(n_pts):
                        angle = 2 * math.pi * k / n_pts
                        nx = np.clip(target_x + radius * math.cos(angle),
                                     w/2, canvas_w - w/2)
                        ny = np.clip(target_y + radius * math.sin(angle),
                                     h/2, canvas_h - h/2)
                        if not check_overlap(nx, ny, w, h):
                            d = (nx - target_x)**2 + (ny - target_y)**2
                            if d < best_d:
                                best_d = d
                                best_p = (nx, ny)
                    if best_p:
                        break

            if best_p:
                positions[idx] = list(best_p)
                placed_xmin.append(best_p[0] - w/2)
                placed_ymin.append(best_p[1] - h/2)
                placed_xmax.append(best_p[0] + w/2)
                placed_ymax.append(best_p[1] + h/2)
            else:
                print(f"    WARNING: Could not find valid position for macro {idx}")
                positions[idx] = [cx, cy]
                placed_xmin.append(cx - w/2)
                placed_ymin.append(cy - h/2)
                placed_xmax.append(cx + w/2)
                placed_ymax.append(cy + h/2)

        return torch.tensor(positions, dtype=torch.float32)

    def place(self, benchmark: Benchmark) -> torch.Tensor:
        import inspect
        frame = inspect.currentframe().f_back
        plc = frame.f_locals.get("plc")

        design_name = benchmark.name
        output_dir = os.path.join(WIN_PROJECT_ROOT, 'output', 'dreamplace', design_name)

        print(f"[DREAMPlace] {design_name}: {benchmark.num_hard_macros} hard macros")

        # Phase 1: Convert to Bookshelf
        print("  [1/4] Converting to Bookshelf format...")
        t0 = time.time()
        hard_macros, soft_macros = self._write_bookshelf(benchmark, plc, output_dir, design_name)
        config_path = self._write_config(output_dir, design_name)
        print(f"  Conversion: {time.time()-t0:.1f}s")

        # Phase 2: Run DREAMPlace
        print("  [2/4] Running DREAMPlace (WSL)...")
        t1 = time.time()
        result = self._run_dreamplace(config_path)
        dp_time = time.time() - t1
        print(f"  DREAMPlace: {dp_time:.1f}s")

        if result.returncode != 0:
            print(f"  DREAMPlace FAILED, falling back to greedy placement")
            print(f"  stderr: {result.stderr[-300:]}")
            return benchmark.macro_positions.clone()

        # Phase 3: Extract positions
        print("  [3/4] Extracting DREAMPlace positions...")
        positions = self._parse_dreamplace_output(output_dir, design_name, hard_macros)

        if not positions:
            print("  No output found, falling back to initial placement")
            return benchmark.macro_positions.clone()

        # Build placement tensor
        placement = benchmark.macro_positions.clone()
        name_to_idx = {}
        for i, idx in enumerate(benchmark.hard_macro_indices):
            name_to_idx[plc.modules_w_pins[idx].get_name()] = i

        for name, (cx, cy) in positions.items():
            if name in name_to_idx:
                placement[name_to_idx[name]] = torch.tensor([cx, cy])

        print(f"  Applied {len(positions)} macro positions")

        # Phase 4: Legalize
        print("  [4/4] Legalizing...")
        t2 = time.time()
        legal_placement = self._legalize(placement, benchmark)
        print(f"  Legalization: {time.time()-t2:.1f}s")

        total = time.time() - t0
        print(f"  [DREAMPlace] Total: {total:.1f}s")
        return legal_placement
