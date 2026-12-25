
from __future__ import annotations
import ctypes as C
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache,wraps
import inspect, threading
import torch

#kernel ABI uses one Cube block paired with two Vector subblocks
VECTOR_SUBBLOCKS_PER_BLOCK = 2
_tls = threading.local()

class ResourceError(RuntimeError):pass

@lru_cache(maxsize=1)
def runtime():
    lib=C.CDLL('libascendcl.so')
    signatures = {
        'aclrtGetDevice': ([C.POINTER(C.c_int32)], C.c_int),
        'aclrtGetDeviceInfo': ([C.c_int32, C.c_int, C.POINTER(C.c_int64)], C.c_int),
        'aclrtGetDeviceResLimit': ([C.c_int32, C.c_int, C.POINTER(C.c_uint32)], C.c_int),
        'aclrtGetStreamResLimit': ([C.c_void_p, C.c_int, C.POINTER(C.c_uint32)], C.c_int),
        'aclrtGetResInCurrentThread': ([C.c_int, C.POINTER(C.c_uint32)], C.c_int),
        'aclrtUseStreamResInCurrentThread': ([C.c_void_p], C.c_int),
        'aclrtUnuseStreamResInCurrentThread': ([C.c_void_p], C.c_int)}
    for name, (args, result) in signatures.items():
        try:f=getattr(lib,name)
        except AttributeError as e:raise ResourceError('CANN resource API unavailable: '+name)from e
        f.argtypes=args;f.restype=result
    return lib    

def checked(code, operation):
    if code:raise ResourceError(f"{operation} failed  {code}")

def pointer(stream):
    value=getattr(stream,'_as_parameter_',stream)
    if isinstance(value,C.c_void_p):return value
    if isinstance(value,int):return C.c_void_p(value)
    return C.cast(value,C.c_void_p)

def device_id():
    out=C.c_int32();checked(runtime().aclrtGetDevice(C.byref(out)),'get current device');return out.value

def pair(name, *prefix):
    values = []
    for kind in (0,1):
        out=C.c_uint32();checked(getattr(runtime(),name)(*prefix,kind,C.byref(out)), name)
        if out.value <=0:raise ResourceError(f'{name}: nonpositive resource count {out.value}')
        values.append(out.value)
    return tuple(values)

def physical_cores(device):
    values = []
    for attr in (102,201):
        out=C.c_int64();checked(runtime().aclrtGetDeviceInfo(device,attr,C.byref(out)), 'get physical cores')
        if out.value <=0:raise ResourceError('invalid physial core count')
        values.append(out.value)
    return tuple(values)

@dataclass(frozen=True)
class Budget:
    device:int
    stream:int
    physical:tuple
    device_limit:tuple
    stream_limit:tuple
    effective:tuple
    blocks:int

def resolve(stream,requested=None,work_items=None):
    dev=device_id();handle=pointer(stream)
    physical=physical_cores(dev);limit=pair('aclrtGetDeviceResLimit',dev)
    available=pair('aclrtGetStreamResLimit',handle)
    effective=tuple(min(p,d,s) for p,d,s in zip(physical,limit,available))
    blocks=min(effective[0],effective[1])//VECTOR_SUBBLOCKS_PER_BLOCK
    if requested is not None:
        if isinstance(requested,bool) or not isinstance(requested,int) or requested<=0:
            raise ValueError('block_dim must be a positive integer or None')
        blocks=min(blocks,requested)
    if work_items is not None:
        if work_items<=0:raise ValueError('work_items must be positive')
        blocks=min(blocks,work_items)
    if blocks<=0:raise ResourceError('stream cannot fit one Cube + two Vector subblocks')
    return Budget(dev,handle.value,physical,limit,available,effective,blocks)

@contextmanager
def stream_resource(stream, *, parent_stream=None):
    if getattr(_tls,'polluted',False):raise ResourceError('previous resource restore failed; recreate execution thread')
    frame = getattr(_tls,'frame',None);handle=pointer(stream)
    if frame is not None and frame[0]==handle.value:
        yield
        return
    parent = frame[0] if frame else (pointer(parent_stream).value if parent_stream is not None else None)
    if parent is None:
        current=pair('aclrtGetResInCurrentThread');default=pair('aclrtGetDeviceResLimit',device_id())
        if current!=default:
            budget=resolve(handle)
            if current == budget.effective:
                #
                #
                _tls.frame=(handle.value,None)
                try:yield
                finally:_tls.frame=frame
                return
            raise ResourceError('pre_existing different external thread binding: supply resource_parent_stream')
    checked(runtime().aclrtUseStreamResInCurrentThread(handle), 'bind execution-thread stream resources')
    _tls.frame=(handle.value,parent)
    try:
        bound=pair('aclrtGetResInCurrentThread');budget=resolve(handle)
        if tuple(min(v,p,d) for v,p,d in zip(bound,budget.physical,budget.device_limit))!=budget.effective:
            raise ResourceError('bound-thread resources do not match stream budget')
        yield
    finally:
        if getattr(_tls, 'polluted', False):
            raise ResourceError('nested resource restore failed; thread is unusable')
        status=(runtime().aclrtUseStreamResInCurrentThread(C.c_void_p(parent)) if parent is not None
                else runtime().aclrtUnuseStreamResInCurrentThread(handle))
        if status:
            _tls.polluted= True
            raise ResourceError(f'restore exection-thread stream resources failed: {status}')
        _tls.frame =frame

def current_budget(requested= None, work_items = None):
    return resolve(torch.npu.current_stream()._as_parameter_,requested,work_items)

def resource_limited(function):
    signature=inspect.signature(function)
    @wraps(function)
    def wrapper(*args,**kwargs):
        parent=kwargs.pop('resource_parent_stream',None)
        bound=signature.bind(*args,**kwargs)
        tensor=next((v for v in bound.arguments.values() if isinstance(v,torch.Tensor)),None)
        if tensor is not None and tensor.device.type=='npu' and tensor.device.index!=device_id():
            raise ResourceError('tensor device differs from execution device')
        stream=bound.arguments.get('stream_ptr')
        if stream is None:stream=torch.npu.current_stream()._as_parameter_
        with stream_resource(stream,parent_stream=parent):
            budget=resolve(stream,bound.arguments.get('block_dim'))
            if 'block_dim' in signature.parameters:bound.arguments['block_dim']=budget.blocks
            return function(*bound.args,**bound.kwargs)
    return wrapper
        
def dispatch(function,blocks,stream,*arguments):
    """Immediate launch only: no queued callback may escape this resource scope."""
    frame=getattr(_tls,'frame',None)
    if frame is None or frame[0]!=pointer(stream).value:
        raise ResourceError('native submission must run inside its stream resource scope')
    budget=resolve(stream,blocks)
    if budget.blocks!=blocks:raise ResourceError('resource budget changed after workspace preparation')
    return function(blocks,stream,*arguments)

class PrepareLaunch:
    """Own a fixed workspace-sized launch; callbacks enter scope on their own thread."""
    def __init__(self,function,blocks,stream,*arguments):
        self.function=function;self.blocks=blocks;self.stream=pointer(stream);self.arguments=arguments
        self.owners=()
        self.budget=resolve(self.stream,blocks)
        if self.budget.blocks!=blocks:raise ResourceError('parpared workspace/launch blocks exceed stream budget')
    def validate(self):
        if resolve(self.stream,self.blocks)!=self.budget:
            raise ResourceError('parpared launch budget changed; rebuild workspace and graph')
    def __call__(self):
        self.validate()
        with stream_resource(self.stream):
            return dispatch(self.function,self.blocks,self.stream,*self.arguments)

class ResourceGraph:
    """Replay only while device/stream resources match the captured snapshot."""
    def __init__(self,launch,stream,calls=3):
        launch.validate();self.launch=launch;self.stream=stream;self.graph=torch.npu.NPUGraph()
        with stream_resource(stream),torch.npu.graph(self.graph,stream=stream):
            for _ in range(calls):launch()
    def replay(self):
        self.launch.validate()
        with stream_resource(self.stream):self.graph.replay()
