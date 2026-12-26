import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

from ballbeam.control.pid import PidBallController
from ballbeam.model.params import Params
from ballbeam.scenarios.task3_seq import run_task3
from ballbeam.sim.runner import run_scenario
from ballbeam.viz.animate import animate_beam_ball
from ballbeam.viz.interactive import write_interactive_panel
from ballbeam.viz.plots import plot_time_series, plot_step_response


def test_plots_generate_files(tmp_path):
    res = run_task3(PidBallController(), seed=1)
    p1 = plot_time_series(res, path=str(tmp_path / "t.png"))
    p2 = plot_step_response(res, path=str(tmp_path / "s.png"))
    assert os.path.getsize(p1) > 0
    assert os.path.getsize(p2) > 0


def test_animation_generates_gif(tmp_path):
    res = run_task3(PidBallController(), seed=1)
    p = animate_beam_ball(res, Params(), path=str(tmp_path / "a.gif"), max_frames=90)
    assert os.path.getsize(p) > 0


def test_interactive_panel_written(tmp_path):
    p = write_interactive_panel(path=str(tmp_path / "panel.html"))
    text = open(p, encoding="utf-8").read()
    assert "canvas" in text and "requestAnimationFrame" in text
    assert "__AD__" not in text  # 嵌入常量已替换


def test_consistency_js_matches_python(tmp_path):
    """node 复刻的零噪声阶跃响应与 Python run_scenario 一致（物理 ODE 相同）。"""
    node = shutil.which("node")
    if node is None:
        import pytest
        pytest.skip("node not available")
    js = Path(__file__).resolve().parent.parent / "ballbeam" / "viz" / "consistency.js"
    raw = subprocess.run([node, str(js)], capture_output=True, text=True, timeout=120)
    assert raw.returncode == 0, raw.stderr
    js_out = json.loads(raw.stdout)

    p = Params()
    p.vib_sigma = 0.0
    p.meas_sigma = 0.0
    res = run_scenario(PidBallController(), p, lambda t: 0.05, 3.0, seed=0)
    idx = np.arange(0, len(res.t), 60)
    py_x, py_t = res.x[idx], res.t[idx]
    js_x, js_t = np.array(js_out["x"]), np.array(js_out["t"])
    assert len(js_x) == len(py_x)
    assert np.max(np.abs(js_t - py_t)) < 0.02
    assert np.max(np.abs(js_x - py_x)) < 0.003


def test_mechanism_geometry_link_lengths():
    """右侧电机+曲柄连杆机构：任意 theta 下杆长与参数一致（r/c/L/机架）。"""
    import numpy as np
    from ballbeam.viz.animate import mechanism_geometry
    from ballbeam.model.params import Params
    p = Params()
    for th_deg in (-8.0, -5.0, 0.0, 10.0, 20.0):   # 新尺寸下 -20deg 不可达（crank+coupler=0.11 < 0.15）
        m = mechanism_geometry(np.radians(th_deg), p)
        A, B, C, D = m["A"], m["B"], m["C"], m["D"]
        assert abs(np.linalg.norm(B - A) - p.crank) < 1e-9
        assert abs(np.linalg.norm(C - B) - p.coupler) < 1e-9
        assert abs(np.linalg.norm(C - D) - p.beam_length) < 1e-9
        assert abs(np.linalg.norm(D - A) -
                   np.hypot(p.motor_x - p.beam_x0,
                            p.motor_y - p.hinge_height)) < 1e-9
        assert abs(m["psi"] + np.radians(th_deg)) < 1e-9

