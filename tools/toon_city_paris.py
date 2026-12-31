"""
    License information: data/licenses/makehuman_license.txt

    What people wear in Paris, for `toon_cities`.
"""
from toon_people import NAVY, WHITE, jeans, sneakers, stripes, wears
from toon_wardrobe import MILK, layer


def passeio(p):
    """A walk along the river: the striped top of the sailors of Brittany, and jeans."""
    return wears(layer("long_tee", stripes((WHITE, 2.2), (NAVY, 1), repeat=0.036, level=True), trim=WHITE), jeans("dark"), sneakers(MILK, detail=NAVY))


CITY = dict(name="paris", called="Paris", looks={"passeio": dict(of=passeio, called="walk", formal=1, out=True, warm=1)})
