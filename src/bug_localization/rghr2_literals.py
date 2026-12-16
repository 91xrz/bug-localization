"""Bounded interpretation of syntactically explicit constants. No evaluation of repository code."""
import ast
from functools import lru_cache
import math
import operator
import warnings

UNKNOWN=object()
CMP={ast.Eq:operator.eq,ast.NotEq:operator.ne,ast.Lt:operator.lt,ast.LtE:operator.le,
     ast.Gt:operator.gt,ast.GtE:operator.ge,ast.In:lambda a,b:a in b,ast.NotIn:lambda a,b:a not in b}

@lru_cache(maxsize=32768)
def expression(text):
    # The syntax cache truncates long expressions. Never interpret a truncated prefix.
    if not text or len(text)>=160:return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',SyntaxWarning)
            return ast.parse(text,mode='eval').body
    except (ValueError,SyntaxError,RecursionError):
        return None

def value(node,env):
    if isinstance(node,ast.Name):
        return env.get(node.id,UNKNOWN)
    if isinstance(node,ast.Constant):
        return node.value if type(node.value) in (bool,str,int,float,type(None),bytes) else UNKNOWN
    if isinstance(node,(ast.Tuple,ast.List,ast.Set)):
        items=[value(x,env) for x in node.elts]
        if any(x is UNKNOWN for x in items):return UNKNOWN
        try:
            return {ast.Tuple:tuple,ast.List:list,ast.Set:set}[type(node)](items)
        except TypeError:
            return UNKNOWN
    if isinstance(node,ast.UnaryOp):
        v=value(node.operand,env)
        if v is UNKNOWN:return UNKNOWN
        if isinstance(node.op,ast.Not):return not v
        if type(v) in (int,float) and isinstance(node.op,(ast.UAdd,ast.USub)):
            return -v if isinstance(node.op,ast.USub) else v
    if isinstance(node,ast.BoolOp):
        result=UNKNOWN
        for part in node.values:
            result=value(part,env)
            if result is UNKNOWN:return UNKNOWN
            if bool(result)==isinstance(node.op,ast.Or):return result
        return result
    if isinstance(node,ast.Compare):
        left=value(node.left,env)
        for op,other in zip(node.ops,node.comparators):
            right=value(other,env)
            if left is UNKNOWN or right is UNKNOWN:return UNKNOWN
            if isinstance(op,(ast.Is,ast.IsNot)):
                if right is not None and type(right)!=bool:return UNKNOWN
                ok=(left is right)==isinstance(op,ast.Is)
            elif type(op) in CMP:
                try:ok=CMP[type(op)](left,right)
                except (TypeError,ValueError):return UNKNOWN
            else:return UNKNOWN
            if not ok:return False
            left=right
        return True
    return UNKNOWN

def classify(conditions,params):
    """Feasibility of the explicit syntactic guard conjunction, not program reachability."""
    if not conditions:return 'unknown'
    missing=False
    for _,names,guard in conditions:
        env={p:value(expression(params[p][1]),{}) for p in names if p in params}
        answer=value(expression(guard),env)
        if answer is UNKNOWN:
            missing=True
        elif not answer:
            return 'conflict'
    return 'unknown' if missing else 'consistent'
