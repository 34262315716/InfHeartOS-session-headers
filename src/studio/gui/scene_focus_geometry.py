"""Pure geometry for framing selections without changing scene content."""
from __future__ import annotations

from dataclasses import dataclass
from math import acos, cos, isfinite, sin, sqrt


def add(a, b): return tuple(x + y for x, y in zip(a, b))
def sub(a, b): return tuple(x - y for x, y in zip(a, b))
def scale(a, s): return tuple(x * s for x in a)
def dot(a, b): return sum(x * y for x, y in zip(a, b))
def cross(a, b): return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])
def length(a): return sqrt(dot(a, a))


def unit(a):
    size = length(a)
    if not isfinite(size) or size < 1e-10:
        raise ValueError("Degenerate geometry")
    return scale(a, 1.0 / size)


def rotate(q, v):
    q = unit(q)
    uv = cross(q[1:], v)
    return add(v, add(scale(uv, 2 * q[0]), scale(cross(q[1:], uv), 2)))


def slerp(a, b, t):
    a, b = unit(a), unit(b)
    cosine = dot(a, b)
    if cosine < 0:
        b, cosine = scale(b, -1), -cosine
    if cosine > .9995:
        return unit(add(scale(a, 1 - t), scale(b, t)))
    angle = acos(max(-1, min(1, cosine)))
    return add(scale(a, sin((1 - t) * angle) / sin(angle)), scale(b, sin(t * angle) / sin(angle)))


def basis_quaternion(right, up, back):
    m = tuple(tuple(axis[row] for axis in (right, up, back)) for row in range(3))
    trace = m[0][0] + m[1][1] + m[2][2]
    if trace > 0:
        s = sqrt(trace + 1.0) * 2
        return unit((.25*s, (m[2][1]-m[1][2])/s, (m[0][2]-m[2][0])/s, (m[1][0]-m[0][1])/s))
    i = max(range(3), key=lambda index: m[index][index])
    j, k = (i + 1) % 3, (i + 2) % 3
    s = sqrt(max(0, 1 + m[i][i] - m[j][j] - m[k][k])) * 2
    q = [0.0] * 4
    q[0], q[i + 1] = (m[k][j] - m[j][k]) / s, .25 * s
    q[j + 1], q[k + 1] = (m[j][i] + m[i][j]) / s, (m[k][i] + m[i][k]) / s
    return unit(q)


@dataclass(frozen=True)
class BoardFrame:
    center: tuple
    right: tuple
    up: tuple
    normal: tuple
    extent: float

    @property
    def rotation(self):
        return basis_quaternion(self.right, self.up, self.normal)


def board_frame(points, triangles):
    """Derive the printed face from world vertices and UVs, including applied transforms.

    triangles contains triples of (world_position, uv). UV derivatives recover
    image right/up even after rotation is applied or a parent has negative scale.
    Bent meshes intentionally fall back to ordinary framing.
    """
    if len(points) < 3:
        return None
    best, largest = None, 0.0
    for tri in triangles:
        (a, uv_a), (b, uv_b), (c, uv_c) = tri
        ab, ac = sub(b, a), sub(c, a)
        du1, dv1 = sub(uv_b, uv_a)
        du2, dv2 = sub(uv_c, uv_a)
        determinant = du1 * dv2 - du2 * dv1
        area = length(cross(ab, ac))
        if abs(determinant) < 1e-10 or area <= largest:
            continue
        try:
            right = unit(scale(sub(scale(ab, dv2), scale(ac, dv1)), 1 / determinant))
            vertical = scale(sub(scale(ac, du1), scale(ab, du2)), 1 / determinant)
            normal = unit(cross(right, vertical))
            up = unit(cross(normal, right))
        except ValueError:
            continue
        best, largest = (a, right, up, normal), area
    if best is None:
        return None
    origin, right, up, normal = best
    projected = [tuple(dot(sub(p, origin), axis) for axis in (right, up, normal)) for p in points]
    low = tuple(min(p[i] for p in projected) for i in range(3))
    high = tuple(max(p[i] for p in projected) for i in range(3))
    extent = max(high[0]-low[0], high[1]-low[1], 1e-6)
    if high[2] - low[2] > max(1e-5, extent * 1e-4):
        return None
    mid = tuple((a + b) * .5 for a, b in zip(low, high))
    center = add(origin, add(scale(right, mid[0]), add(scale(up, mid[1]), scale(normal, mid[2]))))
    return BoardFrame(center, right, up, normal, extent)


def common_board_frame(frames, active_index=0):
    if not frames or any(frame is None for frame in frames):
        return None
    primary = frames[min(max(active_index, 0), len(frames)-1)]
    tolerance = max(1e-5, max(frame.extent for frame in frames) * .001)
    for frame in frames:
        if dot(primary.normal, frame.normal) < cos(.01745329252 * 5):
            return None
        if abs(dot(sub(frame.center, primary.center), primary.normal)) > tolerance:
            return None
    return primary


@dataclass(frozen=True)
class FitResult:
    location: tuple
    distance: float


def fit_points(points, rotation, perspective, viewport, safe, projection, *, margin=.12,
               minimum_distance=1.0, near=.01):
    """Fit actual 3D bounds inside an offset safe rectangle, including depth.

    projection is (NDC focal_x, focal_y) for PERSP; for ORTHO it is the full
    visible world width/height per unit view_distance. safe uses top-left pixels.
    margin is total whitespace along each axis (half on each edge).
    """
    points = tuple(tuple(float(v) for v in p) for p in points)
    if not points or not all(isfinite(v) for p in points for v in p):
        raise ValueError("Invalid focus bounds")
    w, h = viewport
    x1, y1, x2, y2 = safe
    if min(w, h, x2-x1, y2-y1, *projection) <= 0:
        raise ValueError("No visible focus area")
    mx, my = (x2-x1)*margin*.5, (y2-y1)*margin*.5
    x1, x2, y1, y2 = x1+mx, x2-mx, y1+my, y2-my
    ax, bx, ay, by = 2*x1/w-1, 2*x2/w-1, 1-2*y2/h, 1-2*y1/h
    cx, cy = (ax+bx)*.5, (ay+by)*.5
    axes = tuple(rotate(rotation, axis) for axis in ((1,0,0), (0,1,0), (0,0,1)))
    absolute = [tuple(dot(p, axis) for axis in axes) for p in points]
    low = tuple(min(p[i] for p in absolute) for i in range(3))
    high = tuple(max(p[i] for p in absolute) for i in range(3))
    middle = tuple((a+b)*.5 for a,b in zip(low,high))
    local = [sub(p, middle) for p in absolute]
    if perspective == "ORTHO":
        span_x, span_y = projection
        distance = max(minimum_distance, (high[0]-low[0])*2/(span_x*(bx-ax)),
                       (high[1]-low[1])*2/(span_y*(by-ay)))
        offset = (-cx*span_x*distance*.5, -cy*span_y*distance*.5, 0)
    else:
        fx, fy = projection
        distance = max(minimum_distance, max(p[2] for p in local) + max(near * 1.1, .01))
        for x,y,z in local:
            distance = max(distance, (fx*x+ax*z)/(ax-cx), (fx*x+bx*z)/(bx-cx),
                           (fy*y+ay*z)/(ay-cy), (fy*y+by*z)/(by-cy))
        offset = (-cx*distance/fx, -cy*distance/fy, 0)
    view_local = add(middle, offset)
    location = tuple(sum(view_local[j]*axes[j][i] for j in range(3)) for i in range(3))
    return FitResult(location, distance)
