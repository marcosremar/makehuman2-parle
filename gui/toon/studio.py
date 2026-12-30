"""
    License information: data/licenses/makehuman_license.txt

    The studio the figure stands in on the screen: the light, the film and the ground of the photographs (`tools/toon_photo.py`, `OWNER`, where it is told how they
    were measured), as a graphics card can work them out while somebody drags a slider. The numbers are copied from there, because that file runs in Blender alone;
    `tests/test_editor_view.py` checks that they still are the same.

    What differs: each light throws its shadow by a map of depths, sharp where the two things touch and the softer the further one is from the other, as a large light
    does it; and light that goes from one thing to the next is not followed: where a place looks at the figure itself instead of the open studio, it gets `BOUNCED` from there.
"""
import math

import numpy as np

LENS, SOLES, CROWN, BUST, WIDE = 18.0, 0.925, 0.055, (0.077, -0.018), 713 / 870
GROUND, DARK, LIGHT = (0.742, 0.5, 0.829, 0.655, 0.694, 2.53), (4, 9, 16), (64, 67, 76)
FILM = ((0, 0.03, 0.08, 0.2, 0.4, 0.65, 0.9, 1.2, 1.7), (0, 0.028, 0.071, 0.2, 0.42, 0.655, 0.843, 0.913, 0.925), (0, 0.028, 0.077, 0.225, 0.465, 0.785, 0.975, 0.988, 0.992))
SKY, SUNS = 0.10, ((0.224, 0, 45, 20), (0.165, 60, 45, 20), (0.367, 130, 45, 20))
LAMPS = ((1.282, 0.25, 0.62, 0.20, 0.15), (0.374, 0.0, 0.62, 0.45, 0.15), (0.74, -0.50, 0.70, 2.35, 0.15), (1.688, 0.50, 0.70, 2.35, 0.15))
TOES = 0.17
# Of the light that goes from one thing to the next: how much of it lies on what a place looks at, and how much of that is of the place's own colour, as in the folds of skin; the
# rest is grey. Laid beside Blender's photographs of the same man, with their three bounces (2026-12-23): off by 1.6 of 255 on the whole figure and by 3.9 on the bust, in the shade
# under the jaw by 4.4; without it that was 15. The first picture, which does not look round, takes everything for open: it is as bright, for the sky lights about as much.
BOUNCED, SAME = 0.7, 0.9
# How steeply, metre for metre, a thing beside a place has to rise out of its surface before it takes light from it: skin that is bent throws no shadow on itself.
RISE = 0.25
# What lies nearer to a place than this, in metres on the way to a lamp, throws no shadow on it: a nose none on the lip, a hem none on what hangs under it.
NEAR = 0.036
COUNT = len(SUNS) + len(LAMPS)
# The points along the side of a map of depths, and how many of them each point of the picture asks to know how far off a thing is that stands in its light.
DEPTHS, SEARCH = 1024, 10
# The brightest light the table of the film knows; from there on it stays as bright.
BRIGHTEST = 2.0


def smooth_through(places, values, at):
    """A curve through those points that never swings past them, as the film in Blender draws its own (at each point the slope is the mean of those beside it
    that a rising curve can have)."""
    long, rise = np.diff(places), np.diff(values) / np.diff(places)
    slope = np.concatenate([[rise[0]], np.where(rise[:-1] * rise[1:] > 0, 2 * rise[:-1] * rise[1:] / np.where(rise[:-1] + rise[1:] == 0, 1, rise[:-1] + rise[1:]), 0), [rise[-1]]])
    one = np.clip(np.searchsorted(places, at, side="right") - 1, 0, len(long) - 1)
    t, h = (at - places[one]) / long[one], long[one]
    return ((1 + 2 * t) * (1 - t) ** 2 * values[one] + t * (1 - t) ** 2 * h * slope[one] + t * t * (3 - 2 * t) * values[one + 1] + t * t * (t - 1) * h * slope[one + 1])


def film_table(count=1024):
    """What the screen shows (count x 3, 0..1) of the light that comes from a thing: the light at place x (0..1) of the table is BRIGHTEST * x²."""
    light, *shown = (np.array(row, float) for row in FILM)
    of = np.minimum(BRIGHTEST * np.linspace(0, 1, count) ** 2, light[-1])
    value = np.stack([smooth_through(light, curve, of) for curve in (shown[0], shown[0], shown[1])], axis=1)
    return np.where(value <= 0.0031308, 12.92 * value, 1.055 * np.maximum(value, 1e-9) ** (1 / 2.4) - 0.055).astype(np.float32)


def lights():
    """The lights as the card is told them: for each, (where it is or, of a sun, the way to it: x, y, z, and 1 or 0) and (how strong: of a sun its share of white, of a
    lamp that share at one metre; how large: of a sun the tangent of half its breadth, of a lamp its radius in metres)."""
    where, strong = [], []
    for share, aside, up, soft in SUNS:
        aside, up = math.radians(aside), math.radians(up)
        where.append((math.sin(aside) * math.cos(up), -math.cos(aside) * math.cos(up), math.sin(up), 0.0))
        strong.append((share, math.tan(math.radians(soft / 2))))
    for share, aside, ahead, up, large in LAMPS:
        where.append((aside, -TOES - ahead, up, 1.0))
        strong.append((share * ahead ** 2, large))
    return np.array(where, np.float32), np.array(strong, np.float32)


# ---- matrices, for columns: matrix @ (x, y, z, 1)

def looking(eye, at):
    """From the world to an eye that looks along its own -z, with z up in the picture. (In single numbers: each picture asks for nine of these, and numpy takes ten times
    as long over three of them.)"""
    x, y, z = (float(one) for one in eye)
    a, b, c = x - float(at[0]), y - float(at[1]), z - float(at[2])
    size = math.sqrt(a * a + b * b + c * c)
    a, b, c = a / size, b / size, c / size
    flat = math.hypot(a, b)
    # Straight up or down there is no "up" in the picture: then it is to the back.
    right = (-b / flat, a / flat, 0.0) if flat > 1e-6 else (math.copysign(1.0, c), 0.0, 0.0)
    over = b * right[2] - c * right[1], c * right[0] - a * right[2], a * right[1] - b * right[0]
    return np.array([(*way, -(way[0] * x + way[1] * y + way[2] * z)) for way in (right, over, (a, b, c))] + [(0.0, 0.0, 0.0, 1.0)])


def through_lens(degrees, wide, near, far):
    """`degrees` up and down, `wide` times as much across."""
    focus = 1 / math.tan(math.radians(degrees) / 2)
    out = np.zeros((4, 4))
    out[0, 0], out[1, 1], out[2, 2], out[2, 3], out[3, 2] = focus / wide, focus, (far + near) / (near - far), 2 * far * near / (near - far), -1
    return out


def skies(count):
    """Ways into the sky, evenly all round (count x 3): the light that comes from everywhere is asked for along one of them at a time."""
    number = np.arange(count)
    up, turn = 1 - 2 * (((number * 0.6180339887) % 1.0) * (1 - 1 / count) + 0.5 / count), number * 2.39996323
    flat = np.sqrt(1 - up * up)
    return np.stack([flat * np.cos(turn), flat * np.sin(turn), up], axis=1)


def jitter(number):
    """Where in a point of the picture its light is asked for, for the picture of that number: -0.5..0.5 across and up; the first in the middle."""
    if not number:
        return 0.0, 0.0
    out = []
    for base in (2, 3):
        share, value, rest = 1.0, 0.0, number
        while rest:
            share /= base
            value += share * (rest % base)
            rest //= base
        out.append(value - 0.5)
    return tuple(out)


def shadow_views(points, seen=None, where=None):
    """For each light the matrix from the world to its map of depths; how many metres the map is wide and high at one metre from a lamp, or anywhere under a sun; and what
    turns its depths into metres: of a sun how many there are from 0 to 1, of a lamp the nearest and the farthest. A map holds `seen`, those of `points` that are on
    the picture, and no more, so it is fine where one looks: what throws a shadow on a thing lies at the same place of the map, only nearer to the light."""
    where = lights()[0] if where is None else where
    seen = points if seen is None or len(seen) < 8 else seen
    out, sizes, deep = [], [], []
    middle = (points.min(axis=0) + points.max(axis=0)) / 2
    reach = float(np.linalg.norm(points - middle, axis=1).max()) * 1.05 + 0.02
    for x, y, z, lamp in where:
        at = np.array([x, y, z], float)
        if not lamp:
            view = looking(middle + 2 * reach * at, middle)
            on = seen @ view[:2, :3].T + view[:2, 3]
            low, high = on.min(axis=0), on.max(axis=0)
            half, aim = (high - low) / 2 * 1.04 + 0.02, (high + low) / 2
            flat = np.diag([1 / half[0], 1 / half[1], -1 / (1.05 * reach), 1.0])
            flat[:3, 3] = -aim[0] / half[0], -aim[1] / half[1], -2 / 1.05
            out.append(flat @ view)
            sizes.append((2 * half[0], 2 * half[1]))
            deep.append((2.1 * reach, 0.0))
            continue
        ways = seen - at
        ways = ways / np.linalg.norm(ways, axis=1)[:, None]
        # Aimed at the middle of what it sees, not of the body: from a lamp at the feet the head is a small thing far up.
        view = looking(at, at + (ways.min(axis=0) + ways.max(axis=0)) / 2)
        on = seen @ view[:3, :3].T + view[:3, 3]
        half = (np.abs(on[:, :2]) / np.maximum(-on[:, 2], 0.05)[:, None]).max(axis=0) * 1.04 + 0.02
        ahead = -(points @ view[2, :3] + view[2, 3])
        near, last = max(0.9 * float(ahead.min()), 0.05), 1.05 * float(ahead.max()) + 0.05
        lens = np.zeros((4, 4))
        lens[0, 0], lens[1, 1], lens[2, 2], lens[2, 3], lens[3, 2] = 1 / half[0], 1 / half[1], (last + near) / (near - last), 2 * last * near / (near - last), -1
        out.append(lens @ view)
        sizes.append((2 * half[0], 2 * half[1]))
        deep.append((near, last))
    return np.array(out, np.float32), np.array(sizes, np.float32), np.array(deep, np.float32)


# ---- what runs on the card

VERTEX = """#version 330 core
layout(location = 0) in vec3 aPoint;     // at rest, under all sliders but the one being dragged
layout(location = 1) in vec3 aStep;      // how far that one takes the point when it stands at 1
layout(location = 2) in vec3 aNormal;    // as the file has it
layout(location = 3) in vec3 aWas;       // the way the surface looks in the file, and the way it looks now: a sum of three
layout(location = 4) in vec3 aFacing;
layout(location = 5) in vec3 aFirst;
layout(location = 6) in vec3 aSecond;
layout(location = 7) in vec2 aUv;
layout(location = 8) in uvec4 aBones;
layout(location = 9) in vec4 aWeights;
layout(std140) uniform Bones { mat4 bones[128]; };
uniform mat4 uSeen;
uniform float uMuch, uMost;
out vec3 place;
out float moved;          // how far the slider at hand takes the point, against the point it takes furthest
out vec3 normal;
out vec2 uv;
out vec3 lies;            // where the point is and what way it looks before the bones take it: what lies on the figure is told there
out vec3 looks;
invariant gl_Position;    // the depths are drawn first and the light only where they are the same: both have to come to the same numbers

void main() {
    mat4 bone = aWeights.x * bones[aBones.x] + aWeights.y * bones[aBones.y] + aWeights.z * bones[aBones.z] + aWeights.w * bones[aBones.w];
    vec4 at = bone * vec4(aPoint + uMuch * aStep, 1.0);
    vec3 now = aFacing + uMuch * (aFirst + uMuch * aSecond), way = aNormal;
    float was = length(aWas), is = length(now);
    if (was > 0.0 && is > 0.0) {
        vec3 a = aWas / was, b = now / is, v = cross(a, b);
        float c = dot(a, b);
        way = aNormal * c + cross(v, aNormal) + v * (dot(v, aNormal) / max(1.0 + c, 1e-3));
    }
    place = at.xyz;
    lies = aPoint + uMuch * aStep;
    looks = way;
    moved = length(aStep) / max(uMost, 1e-6);
    normal = mat3(bone) * way;
    uv = aUv;
    gl_Position = uSeen * at;
}
"""

DEPTH = """#version 330 core
in vec2 uv;
uniform sampler2D uImage;
uniform int uThrough;
void main() {
    if (uThrough != 0 && texture(uImage, uv).a < 0.5) discard;
}
"""

# A soft light over the place that a slider changes.
GLOW = """#version 330 core
in float moved;
in vec3 normal;
in vec3 place;
out vec4 shown;
uniform vec4 uGlow;
uniform vec3 uEye;
void main() {
    // A little more at the edge, so that it lies round the form and does not flatten it.
    float edge = 1.0 - abs(dot(normalize(normal), normalize(uEye - place)));
    shown = vec4(uGlow.rgb, uGlow.a * smoothstep(0.12, 0.85, moved) * (0.75 + 0.5 * edge));
}
"""

# The number of the triangle under the mouse, counted from 1.
WHICH = """#version 330 core
in vec2 uv;
out uint which;
uniform sampler2D uImage;
uniform vec4 uTint;
uniform int uHasImage, uThrough;
uniform uint uFirst;
void main() {
    if (uThrough != 0 && uTint.a * (uHasImage == 1 ? texture(uImage, uv).a : 1.0) < 0.4) discard;
    which = uint(gl_PrimitiveID) + 1u + uFirst;
}
"""

PAINT = """#version 330 core
#define LIGHTS %(count)d
#define MAPS %(maps)d
in vec3 place;
in vec3 normal;
in vec2 uv;
in vec3 lies;
in vec3 looks;
out vec4 shown;
uniform sampler2D uImage;
uniform sampler2D uRelief;
uniform sampler2D uLaid;                        // a picture that lies on the piece while it is moved by hand
uniform mat4 uOnto;                             // from the place before the bones to that picture: right and down in it, 0..1, and how far off it, -1..1
uniform vec3 uOff;                              // the way out of it
uniform int uHasLaid;
uniform sampler2D uFilm;
uniform sampler2DArrayShadow uDepths;           // the maps of depths, asked whether something stands before a place, and asked how deep they are
uniform sampler2DArray uBare;
uniform vec4 uTint;
uniform vec3 uEye;
uniform float uRough, uGloss, uGlow;
uniform int uHasImage, uHasRelief, uThrough;    // through: 0 not at all, 1 cut out at half, 2 by as much as the image says
uniform vec4 uWhere[MAPS];
uniform vec2 uStrong[LIGHTS];
uniform mat4 uFrom[MAPS];
uniform vec2 uWide[MAPS];
uniform vec2 uDeep[MAPS];
uniform float uSky, uBounced, uSame, uRise, uNear;
uniform int uTaps;
uniform float uTurn, uStart;                    // where the places begin that are asked: elsewhere in each picture that is laid over the first
uniform vec4 uSome;                             // one way into the sky, and 1 when the light of the sky is asked for along it; 0: it comes from everywhere alike

const float PI = 3.14159265;

vec3 bumped(vec3 n, vec3 way) {
    // The two ways of the map on the surface, from how place and map change from one pixel to the next: a GLB of ours has no tangents.
    vec3 dx = dFdx(place), dy = dFdy(place);
    vec2 ux = dFdx(uv), uy = dFdy(uv);
    vec3 px = cross(dy, n), py = cross(n, dx);
    vec3 t = px * ux.x + py * uy.x, b = px * ux.y + py * uy.y;
    float size = max(dot(t, t), dot(b, b));
    if (size <= 0.0) return n;
    way = way * 2.0 - 1.0;
    size = inversesqrt(size);
    // Down in the map is up in the relief.
    return normalize(t * size * way.x - b * size * way.y + n * way.z);
}

float metres(int i, float z) {
    vec2 deep = uDeep[i];
    return uWhere[i].w > 0.5 ? deep.x * deep.y / (deep.y - z * (deep.y - deep.x)) : z * deep.x;
}

float nearer(int i, float z, float by) {
    // The depth of what lies so many metres nearer to the light.
    vec2 deep = uDeep[i];
    return uWhere[i].w > 0.5 ? (deep.y - deep.x * deep.y / max(metres(i, z) - by, 0.5 * deep.x)) / (deep.y - deep.x) : z - by / deep.x;
}

vec2 spot(int k, int of, float turn) {
    float a = float(k) * 2.39996323 + turn;
    return sqrt((float(k) + uStart) / float(of)) * vec2(cos(a), sin(a));
}

float lit(int i, vec3 even, vec3 way, float far, float large, float turn, float near) {
    // How much of the light arrives. `even` is the way the surface looks without its relief, `large` how broad the light is seen from here; what is no further off than `near`
    // does not count. (A map knows only what is nearest to the light: if that is near, all between is.)
    float grain = uWide[i].x * (uWhere[i].w > 0.5 ? far : 1.0) / %(depths)d.0;
    vec4 at = uFrom[i] * vec4(place + even * (0.0004 + 0.9 * grain) + way * (0.0004 + 0.6 * grain), 1.0);
    // Two ways across the light, laid down along it on the surface: what lies beside the point is compared with where the surface goes on there, not with the point.
    vec3 u = normalize(abs(way.z) < 0.9 ? cross(way, vec3(0.0, 0.0, 1.0)) : cross(way, vec3(1.0, 0.0, 0.0))), v = cross(way, u);
    float lean = max(dot(even, way), 0.12);
    u -= way * dot(u, even) / lean;
    v -= way * dot(v, even) / lean;
    vec4 du = uFrom[i] * vec4(u, 0.0), dv = uFrom[i] * vec4(v, 0.0);
    // What rises out of that surface by less than a few degrees is the surface itself, bent: it throws no shadow on its neighbour.
    vec4 rise = uFrom[i] * vec4(way * uRise / max(lean, 0.3), 0.0);
    // How far off is what stands in the way? The further, the softer its edge.
    float look = clamp(0.14 * large, 3.0 * grain, 0.03), gaps = 0.0, count = 0.0;
    for (int k = 0; k < %(search)d; ++k) {
        vec2 o = look * spot(k, %(search)d, turn);
        vec4 q = at + o.x * du + o.y * dv + length(o) * rise;
        vec3 p = q.xyz / q.w * 0.5 + 0.5;
        float gap = metres(i, p.z) - metres(i, texture(uBare, vec3(p.xy, float(i))).r);
        if (gap > near) {
            gaps += gap;
            count += 1.0;
        }
    }
    if (count == 0.0) return 1.0;
    // All round something stands in the way: nearer to the place it does so too.
    if (count == %(search)d.0) return 0.0;
    float soft = clamp(gaps / count * large, 1.2 * grain, look), sum = 0.0;
    for (int k = 0; k < uTaps; ++k) {
        vec2 o = soft * spot(k, uTaps, turn);
        vec4 q = at + o.x * du + o.y * dv + length(o) * rise;
        vec3 p = q.xyz / q.w * 0.5 + 0.5;
        sum += texture(uDepths, vec4(p.xy, float(i), near > 0.0 ? nearer(i, p.z, near) : p.z));
    }
    return sum / float(uTaps);
}

void main() {
    vec4 paint = uTint;
    if (uHasImage == 1) paint *= texture(uImage, uv);
    if (uHasLaid == 1) {
        vec3 at = (uOnto * vec4(lies, 1.0)).xyz;
        vec4 over = texture(uLaid, at.xy);
        bool on = min(at.x, at.y) > 0.0 && max(at.x, at.y) < 1.0 && abs(at.z) < 1.0;
        paint.rgb = mix(paint.rgb, over.rgb, on ? over.a * smoothstep(0.1, 0.3, dot(normalize(looks), uOff)) : 0.0);
    }
    if (uThrough == 1) {
        // Sharp at half however far away, and softened by as many samples as the picture has.
        paint.a = clamp((paint.a - 0.5) / max(fwidth(paint.a), 1e-4) + 0.5, 0.0, 1.0);
        if (paint.a < 0.02) discard;
    } else if (uThrough == 0) paint.a = 1.0;
    else if (paint.a < 0.004) discard;
    vec3 n = normalize(gl_FrontFacing ? normal : -normal), eye = normalize(uEye - place);
    float rough = uRough;
    if (uHasRelief == 1) {
        vec4 told = texture(uRelief, uv);
        n = bumped(n, told.xyz);
        rough *= told.a;
    }
    vec3 even = cross(dFdx(place), dFdy(place));
    even = dot(even, even) > 0.0 ? normalize(even) : n;
    if (dot(even, eye) < 0.0) even = -even;
    // As smooth as it is lit; but where the normals were written for another shape than that of the triangles (locks of hair lit as one volume) the triangles count.
    vec3 smooth_ = normalize(gl_FrontFacing ? normal : -normal);
    even = normalize(mix(even, smooth_, smoothstep(0.80, 0.95, dot(even, smooth_))));
    float turn = 6.2831853 * fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715)))) + uTurn;
    float ne = max(dot(n, eye), 1e-3);
    vec3 light = vec3(0.0), gloss = vec3(0.0);
    for (int i = 0; i < LIGHTS; ++i) {
        vec3 way = uWhere[i].xyz;
        float strong = uStrong[i].x, far = 1.0, large = uStrong[i].y;
        if (uWhere[i].w > 0.5) {
            way -= place;
            far = length(way);
            way /= far;
            strong /= far * far;
            large /= far;
        }
        float nl = dot(n, way);
        if (nl <= 0.0) continue;
        float come = strong * nl * lit(i, even, way, far, large, turn + 2.1 * float(i), uNear);
        light += come;
        vec3 h = normalize(way + eye);
        float a = rough * rough + 0.5 * large, nh = dot(n, h), aa = a * a, d = nh * nh * (aa - 1.0) + 1.0;
        float k = 0.5 * a, seen = 0.25 / ((nl * (1.0 - k) + k) * (ne * (1.0 - k) + k));
        gloss += come * aa / (d * d) * seen * (0.04 + 0.96 * pow(1.0 - max(dot(h, eye), 0.0), 5.0));
    }
    // What is not open to the sky looks at the figure itself, and that throws light back.
    float sky = 1.0, things = 0.0;
    if (uSome.w > 0.5) {
        float up = 4.0 * max(dot(n, uSome.xyz), 0.0), open = up > 0.0 ? lit(LIGHTS, even, uSome.xyz, 1.0, 0.1, turn, 0.0) : 0.0;
        sky = up * open;
        things = up * (1.0 - open);
    }
    vec3 from = paint.rgb * (light + uSky * sky + uBounced * things * mix(vec3(0.3), paint.rgb, uSame) + uGlow) + uGloss * gloss;
    vec3 value;
    vec3 x = sqrt(clamp(from / %(brightest).1f, 0.0, 1.0)) * (1023.0 / 1024.0) + 0.5 / 1024.0;
    value = vec3(texture(uFilm, vec2(x.r, 0.5)).r, texture(uFilm, vec2(x.g, 0.5)).g, texture(uFilm, vec2(x.b, 0.5)).b);
    shown = vec4(value, paint.a);
}
""" % dict(count=COUNT, brightest=BRIGHTEST, depths=DEPTHS, search=SEARCH, maps=COUNT + 1)

# Lays a picture over what is there, by a share; `uNoise` 1 when it goes on the screen, which knows fewer steps than there are.
OVER = """#version 330 core
out vec4 shown;
uniform sampler2D uOne;
uniform float uShare, uNoise;
void main() {
    float noise = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715)))) - 0.5;
    shown = vec4(texelFetch(uOne, ivec2(gl_FragCoord.xy), 0).rgb + uNoise * noise / 255.0, uShare);
}
"""

BEHIND_VERTEX = """#version 330 core
out vec2 at;
void main() {
    at = vec2(gl_VertexID == 1 ? 2.0 : 0.0, gl_VertexID == 2 ? 2.0 : 0.0);
    gl_Position = vec4(at * 2.0 - 1.0, 1.0, 1.0);
}
"""

BEHIND = """#version 330 core
in vec2 at;
out vec4 shown;
uniform float uShape;      // how broad the picture is against its height
void main() {
    float y = 1.0 - at.y, x = 0.5 + (at.x - 0.5) * uShape / %(wide).6f;
    float far = length(vec2((x - %(across).4f) / %(aside).4f, (y - %(middle).4f) / (y < %(middle).4f ? %(up).4f : %(down).4f)));
    vec3 dark = vec3(%(dark)s) / 255.0, light = vec3(%(light)s) / 255.0;
    // A little noise under what an eye sees: the steps between so few dark values would be rings.
    float noise = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715)))) - 0.5;
    shown = vec4(dark + exp(-pow(far, %(fall).3f)) * (light - dark) + noise / 255.0, 1.0);
}
""" % dict(wide=WIDE, middle=GROUND[0], across=GROUND[1], up=GROUND[2], down=GROUND[3], aside=GROUND[4], fall=GROUND[5], dark=", ".join(f"{one:.1f}" for one in DARK),
           light=", ".join(f"{one:.1f}" for one in LIGHT))
