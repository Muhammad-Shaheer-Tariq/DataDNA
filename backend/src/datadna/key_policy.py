"""Serving-only evidence for explicit numeric references. Preserve original profiles."""
from dataclasses import dataclass, replace

from datadna.matching.features import Column, pair
from datadna.profiling.sketches import sketch_column

MARKERS={"id","identifier","ref","reference","key","no","number"}
ALIASES={"client":"customer"}


@dataclass(frozen=True)
class KeyEvidence:
    blocked:bool=False
    reference:bool=False
    padded:bool=False


def domain(col: Column) -> tuple[str,...]:
    tokens=col.stats["header_tokens"]
    if not MARKERS.intersection(tokens):
        return ()
    return tuple(ALIASES.get(t,t) for t in tokens if t not in MARKERS)


def _decimal(values:set[str]) -> bool:
    return bool(values) and all(v.isascii() and v.isdecimal() for v in values)


def _unpadded(values:set[str]) -> set[str]:
    return {v.lstrip("0") or "0" for v in values}


def _projection(c,values):
    """Temporary, injective comparison only. Never change cells or public evidence."""
    sketch=sketch_column(values,c.sketch.seed,c.sketch.config)
    return replace(c,values=values,compact=values,sketch=sketch,label="id",
        features={**c.features,"length":sum(map(len,values))/len(values)/20})


def compare(a: Column,b: Column) -> tuple[dict,KeyEvidence]:
    """Require the same explicit entity stem before inferring numeric FK intent."""
    raw=pair(a,b)
    left,right=domain(a),domain(b)
    if not (left and right and _decimal(a.values) and _decimal(b.values)):
        return raw,KeyEvidence()
    if left!=right:
        return raw,KeyEvidence(blocked=True)
    parents=[c.stats["distinct_ratio"]==1 and not c.stats["null_ratio"] for c in (a,b)]
    if not any(parents):
        return raw,KeyEvidence()
    def covered(x,y):
        return (parents[0] and y<=x) or (parents[1] and x<=y)
    if covered(a.values,b.values):
        return dict(raw,agreement=1),KeyEvidence(reference=True)
    x,y=_unpadded(a.values),_unpadded(b.values)
    if len(x)!=len(a.values) or len(y)!=len(b.values):
        return raw,KeyEvidence(blocked=True)
    if not covered(x,y):
        return raw,KeyEvidence()
    return pair(_projection(a,x),_projection(b,y)),KeyEvidence(reference=True,padded=True)


def scorer_input(a,b,features,probability,key):
    from datadna.joins.features import join_features
    result=join_features(a,b,features,float(probability))
    if key.reference:
        result["both_id"]=1
    if key.padded:
        x,y=_unpadded(a.values),_unpadded(b.values)
        shared=len(x&y)
        result.update(containment_from_to=shared/len(x),containment_to_from=shared/len(y))
    return result
