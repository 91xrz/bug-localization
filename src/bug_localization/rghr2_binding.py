"""Syntax only. Static call witnesses with explicit argument binding and exception guards."""
import ast
from collections import Counter, defaultdict
import re
import warnings

from .rghr_graph import MODULE, _chain

WORDS = re.compile(r'[A-Za-z_][A-Za-z_0-9]*')
STOP = set('and are any but was the not for has can run with this from that all then should they will test tests return returns true false none self cls args kwargs value values data name error object method class type function list dict str int input result file code using when than there other new set get out use using between have make this path case line index each either some time only which'.split())


def tokens(text):
    return {w for w in WORDS.findall(text.lower()) if len(w) >= 3 and w not in STOP}


def expr(node):
    if node is None:
        return ''
    try:
        return ast.unparse(node)[:160]
    except (RecursionError, ValueError):
        return ''


def walk(root):
    stack=[root]
    while stack:
        node=stack.pop()
        if isinstance(node,(ast.Lambda,ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)):
            continue
        yield node
        stack.extend(reversed(list(ast.iter_child_nodes(node))))


def names(root):
    return {x.id for x in walk(root) if isinstance(x,ast.Name) and isinstance(x.ctx,ast.Load)}


def signature(node, method):
    a=node.args
    plain=[x.arg for x in (*a.posonlyargs,*a.args)]
    key=[x.arg for x in a.kwonlyargs]
    required=plain[:len(plain)-len(a.defaults)]+[p for p,v in zip(key,a.kw_defaults) if v is None]
    decorators={_chain(d).split('.')[-1] for d in node.decorator_list}
    receiver=bool(method and 'staticmethod' not in decorators and plain and plain[0] in ('self','cls'))
    return dict(plain=plain,only=len(a.posonlyargs),key=key,required=required,receiver=receiver,
                has_kwargs=a.kwarg is not None,has_var=a.vararg is not None,
                classmethod='classmethod' in decorators,decorated=bool(decorators-{'classmethod','staticmethod'}))


def function(node, method):
    sig=signature(node,method)
    params=set(sig['plain']+sig['key'])
    if sig['receiver']:
        params.discard(sig['plain'][0])
    uses=defaultdict(set)
    written={}
    guards=[]
    errors=[]
    def visit(n,conditions):
        if isinstance(n,(ast.Lambda,ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)):
            return
        if isinstance(n,ast.Name):
            if n.id in params and isinstance(n.ctx,ast.Load):
                uses[n.id].add(n.lineno)
            if n.id in params and isinstance(n.ctx,(ast.Store,ast.Del)):
                written[n.id]=min(n.lineno,written.get(n.id,n.lineno))
        if isinstance(n,ast.If):
            arg=sorted(params & names(n.test))
            item=[n.lineno,arg,expr(n.test)]
            if arg:
                guards.append(item)
            visit(n.test,conditions)
            for x in n.body:
                visit(x,conditions+[item])
            for x in n.orelse:
                visit(x,conditions+[[n.lineno,arg,'not ('+item[2]+')']])
            return
        if isinstance(n,(ast.Raise,ast.Assert)):
            if isinstance(n,ast.Assert):
                exc='AssertionError'
                bound=sorted(names(n.test) & params)
                site=conditions+[[n.lineno,bound,'not ('+expr(n.test)+')']]
            else:
                target=n.exc.func if isinstance(n.exc,ast.Call) else n.exc
                exc=_chain(target).split('.')[-1] if target else ''
                site=conditions
            errors.append([n.lineno,exc,expr(n),site])
        for x in ast.iter_child_nodes(n):
            visit(x,conditions)
    for stmt in node.body:
        visit(stmt,[])
    # No def-use claim after the first syntactic re-assignment of an input.
    uses={p:sorted(k for k in ls if k<written.get(p,10**9)) for p,ls in uses.items()}
    for line,ns,_ in guards:
        ns[:]=[p for p in ns if line<written.get(p,10**9)]
    for _,_,_,conditions in errors:
        for line,ns,_ in conditions:
            ns[:]=[p for p in ns if line<written.get(p,10**9)]
    return dict(sig=sig,start=node.lineno,end=node.end_lineno,uses=uses,guards=guards,errors=errors)


def extract(raw):
    """Independent of file path and snapshot. Never evaluates source expressions."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',SyntaxWarning)
        tree=ast.parse(raw.decode('utf-8-sig'))
    defs=defaultdict(list)
    calls=defaultdict(list)
    classes=[]
    def visit(n,scope='',in_class=False):
        if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)):
            q=scope+'.'+n.name if scope else n.name
            cls=isinstance(n,ast.ClassDef)
            if cls:
                classes.append(q)
            else:
                defs[q].append(function(n,in_class))
            for stmt in n.body:
                visit(stmt,q,cls)
            return
        if isinstance(n,ast.Lambda):
            return
        if isinstance(n,ast.Call):
            chain=_chain(n.func)
            if chain:
                calls[(scope or MODULE)+'#'+str(n.lineno)].append(dict(
                    chain=chain,col=n.col_offset,end=n.end_lineno,
                    args=[expr(x) for x in n.args],keywords=[[x.arg,expr(x.value)] for x in n.keywords],
                    dynamic=any(isinstance(x,ast.Starred) for x in n.args) or any(x.arg is None for x in n.keywords)))
        for c in ast.iter_child_nodes(n):
            visit(c,scope,in_class)
    visit(tree)
    return dict(calls=dict(calls),classes=classes,defs={p:v[0] for p,v in defs.items() if len(v)==1})


def bind(call, sig, constructor=False):
    """Bind only explicit accepted parameters. No invented binding for *args, **kwargs or defaults."""
    if call['dynamic']:
        return None,'unpacking'
    if sig['decorated']:
        return None,'decorator'
    plain=sig['plain']
    if sig['receiver'] and not (constructor or sig['classmethod'] or call['chain'].startswith(('self.','cls.','super().'))):
        return None,'receiver'
    skip=int(sig['receiver'])
    slots=plain[skip:]
    args=call['args']
    if len(args)>len(slots) and not sig['has_var']:
        return None,'arity'
    result={p:['pos',v] for p,v in zip(slots,args)}
    for key,v in call['keywords']:
        if key in result:
            return None,'duplicate'
        if key in plain[max(skip,sig['only']):] or key in sig['key']:
            result[key]=['kw',v]
        elif not sig['has_kwargs']:
            return None,'keyword'
    if set(sig['required'])-set(plain[:skip])-result.keys():
        return None,'required'
    return result,'bound' if result else 'no_explicit'


def resolve_edge(src, dst, caller, callee, line, unique=True):
    sites=src['calls'].get(caller+'#'+str(line),[])
    if len(sites)!=1 or not unique:
        return None,'ambiguous_site'
    ctor=callee in dst['classes']
    symbol=callee+'.__init__' if ctor else callee
    fn=dst['defs'].get(symbol)
    if fn is None:
        return None,'no_constructor' if ctor else 'no_function'
    bound,status=bind(sites[0],fn['sig'],ctor)
    return (sites[0],symbol,fn,bound or {}),status


def align(fn,bound,report,logic):
    """Match a formal use, a controlling condition, and any raise dominated by it syntactically."""
    uses={p:fn['uses'][p] for p in bound if fn['uses'].get(p)}
    linked=set(uses)
    guarded=[(line,sorted(linked.intersection(ps)),s) for line,ps,s in fn['guards'] if linked.intersection(ps)]
    events=[]
    for line,exc,phrase,conditions in fn['errors']:
        for guard,params,predicate in reversed(conditions):
            matched=sorted(linked.intersection(params))
            if matched:
                events.append([line,exc,phrase,guard,matched,predicate])
                break
    explicit={}
    for p in uses:
        terms=tokens(p+' '+bound[p][1])
        hit=sorted(terms & report)
        inferred=sorted(terms & logic)
        if hit or inferred:
            explicit[p]=[hit,inferred]
    return uses,guarded,events,explicit
