"""
Draw every figure of ten_robot_paper_r2.tex. Five are the r1 figures drawn larger.

  <VF_Robot>/venv/bin/python3 scripts/make_r2_figures.py
"""
import fig_eddy_stream
import fig_r1_architecture
import fig_r1_formation
import fig_r1_results
import fig_r1_what_each_fit_sees
import fig_r2_slope_to_distance

fig_eddy_stream.main("r2_eddy_stream", (3.45, 3.05), 8, ("top", "bottom"), 32)
fig_r2_slope_to_distance.main()
fig_r1_what_each_fit_sees.main("r2_what_each_fit_sees", (3.45, 3.05), 8, ("top", "bottom"), 32)
fig_r1_formation.main("r2_formation", (3.45, 1.95))
fig_r1_architecture.main("r2_architecture", (3.45, 1.9))
fig_r1_results.main("r2_results", (7.1, 2.4), (1.3, 1.3, 1.15, 1.15))
