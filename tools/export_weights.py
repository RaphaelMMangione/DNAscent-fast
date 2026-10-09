#!/usr/bin/env python3
"""Export the weights of a DNAscent detect SavedModel (R10.4.1 BrdU/EdU) for DNAscent_fast's CUDA network.

Reads the Keras layer config and the variables from the SavedModel, and the two embedding tables, which the
model stores as graph constants. Writes a flat file of named float32 tensors:
  "DFW1", uint32 count, then per tensor: uint32 nameLen, name, uint32 ndim, int64 dims[ndim], float32 data
Tensors keep TensorFlow's layouts (Conv1D kernel (k, Cin, Cout), depthwise (k, C, 1), GRU kernel (in, 3*units)
with gates [z, r, h], GRU bias (2, 3*units) = [input bias, recurrent bias]).

usage: export_weights.py <saved_model_dir> <out.dfw>      (needs tensorflow; CPU is enough)
"""
import sys, json, struct
import numpy as np
import tensorflow as tf
from tensorflow.core.protobuf import saved_model_pb2

src, dst = sys.argv[1].rstrip('/') + '/', sys.argv[2]
sm = saved_model_pb2.SavedModel()
sm.ParseFromString(open(src + 'saved_model.pb', 'rb').read())

#Keras config of the functional model
cfg = None
for n in sm.meta_graphs[0].object_graph_def.nodes:
    if n.WhichOneof('kind') == 'user_object' and n.user_object.metadata:
        md = json.loads(n.user_object.metadata)
        if md.get('class_name') in ('Functional', 'Model'):
            cfg = md['config']
            break
assert cfg, 'no Keras model config in the SavedModel'

ckpt = tf.train.load_checkpoint(src + 'variables/variables')
var = lambda key: ckpt.get_tensor(key + '/.ATTRIBUTES/VARIABLE_VALUE')

tensors = {}
#layers that own weights, in config order, are layer_with_weights-0, -1, ...; TimeDistributed GRU/Dense
#take an index too but their variables are stored under trainable_variables
idx = 0
for L in cfg['layers']:
    cn, c = L['class_name'], L['config']
    name = L.get('name', c.get('name'))
    inner = c['layer']['class_name'] if cn == 'TimeDistributed' else None
    if cn in ('Conv1D', 'SeparableConv1D', 'BatchNormalization') or inner in ('GRU', 'Dense'):
        i = idx; idx += 1
        p = f'layer_with_weights-{i}/'
        if cn == 'Conv1D':
            tensors[name + '.kernel'] = var(p + 'kernel'); tensors[name + '.bias'] = var(p + 'bias')
        elif cn == 'SeparableConv1D':
            tensors[name + '.depthwise'] = var(p + 'depthwise_kernel'); tensors[name + '.pointwise'] = var(p + 'pointwise_kernel')
            tensors[name + '.bias'] = var(p + 'bias')
        elif cn == 'BatchNormalization':
            assert abs(c['epsilon'] - 1e-3) < 1e-12
            for k in ('gamma', 'beta', 'moving_mean', 'moving_variance'): tensors[f'{name}.{k}'] = var(p + k)

#GRUs and the final Dense: trainable_variables, in layer order (gru1 kernel/recurrent/bias, gru2 ..., dense kernel/bias)
tv = sorted({int(k.split('/')[1]) for k in ckpt.get_variable_to_shape_map() if k.startswith('trainable_variables/')})
get = lambda i: ckpt.get_tensor(f'trainable_variables/{i}/.ATTRIBUTES/VARIABLE_VALUE')
for g, base in (('gru1', 0), ('gru2', 3)):
    tensors[g + '.kernel'], tensors[g + '.recurrent'], tensors[g + '.bias'] = get(base), get(base + 1), get(base + 2)
tensors['dense.kernel'], tensors['dense.bias'] = get(tv[-2]), get(tv[-1])
assert tensors['gru1.kernel'].shape == (1, 48) and tensors['gru2.kernel'].shape == (16, 48) and tensors['dense.kernel'].shape == (64, 3)

#embedding tables (graph constants feeding the embedding_lookup gathers)
g = sm.meta_graphs[0].graph_def
for f in g.library.function:
    if not f.signature.name.startswith('__inference__wrapped_model'): continue
    nodes = {n.name: n for n in f.node_def}
    for n in f.node_def:
        if n.op == 'GatherV2' and n.name.endswith('embedding_lookup'):
            layer = n.name.split('/')[-2]
            tensors['emb.' + layer] = tf.make_ndarray(nodes[n.input[0].split(':')[0]].attr['value'].tensor)
assert tensors['emb.core_residual'].shape == (1025, 32) and tensors['emb.embedding_residual'].shape == (257, 16)

with open(dst, 'wb') as out:
    out.write(b'DFW1'); out.write(struct.pack('<I', len(tensors)))
    for k, v in tensors.items():
        v = np.ascontiguousarray(v, dtype=np.float32)
        out.write(struct.pack('<I', len(k))); out.write(k.encode()); out.write(struct.pack('<I', v.ndim))
        out.write(struct.pack(f'<{v.ndim}q', *v.shape)); out.write(v.tobytes())
print(f'{len(tensors)} tensors -> {dst}')
