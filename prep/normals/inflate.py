# Normals stage, inflate method: a rounded surface from the alpha alone (height from the distance to the mask's edge).
from normals import INSIDE, inflated_height, normals_from_height, read_frames, write

VERSION = 1


def inflate(alpha):
    return normals_from_height(inflated_height(alpha > INSIDE), alpha > INSIDE, sigma=2)


def run(inputs, out, params):
    alphas = [f[..., 3] for f in read_frames(inputs["matte"])]
    write(inputs, out, "inflate", [inflate(al) for al in alphas], alphas)
