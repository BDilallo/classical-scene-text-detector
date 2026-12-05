from shapely.geometry import Polygon
from shapely.ops import unary_union
from shapely.validation import make_valid
# Polygon helper shared by the pipeline (merge stage) and the evaluation.


# (N, 2) points -> valid shapely shape (self-crossing outlines repaired), or None if no area.
def to_shape(points):
    if len(points) < 3:
        return None
    shape = Polygon(points)
    if not shape.is_valid:
        shape = make_valid(shape)
        # make_valid can return a mix of polygons and stray lines; keep the areas.
        if shape.geom_type == "GeometryCollection":
            shape = unary_union([g for g in shape.geoms if g.area > 0])
    return shape if shape.area > 0 else None
