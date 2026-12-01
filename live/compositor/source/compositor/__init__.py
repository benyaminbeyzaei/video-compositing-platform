"""Compositor: places an object video on a background video (docs/compositor_plan.md).

Built so far
    ground.py   step 1, path B: the four numbers, the ground mapping, C = S * T, labels
    clip.py     the object clip looked at once: takes its own size change out (rescale)
    overlay.py  step 4: object canvas, one resampling by C, one blend
    takes.py    read-only access to the stored takes (labels and references for checks)
    video.py    frame readers and writers over ffmpeg pipes
    checks.py   the checks of sections 3.6 and 4 of the plan, run on stored takes
    render.py   scripted run: an object clip on a background clip, moved by a key script

Tests: python -m unittest discover -s compositor/tests   (from the repository root, with
an interpreter that has torch, for example /home/guolong/anaconda3/bin/python)
"""
