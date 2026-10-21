"""models.py — the nets of this generation (PyTorch), their construction, saving and loading.

  N_2  ConvNet   periodic (circular) 1-D convolutions, kernel 3, tanh, dilations per architecture; input (B, 9, n), output (B, 1, n)
  N_3  MLP       9 -> 16 -> 16 -> 1, tanh
Architectures (name: [(channels_out, dilation), ...]; the last layer has cout outputs and no activation):
  dil2t  [(2, 1), (2, 4), (1, 8)]           ~72 MAC/cell at 9 inputs, receptive field 27 cells   (the shipped N_2 of 21 Oct)
  dil4   [(4, 1), (4, 2), (4, 4), (1, 8)]   ~216 MAC/cell, receptive field 31
  tiny   [(3, 1), (1, 1)]                   ~90 MAC/cell, receptive field 5
  small  [(4, 1), (4, 1), (1, 1)]           ~168 MAC/cell, receptive field 7
Run-time entry point: net.infer(x) with x a numpy array ((C, n) for ConvNet -> (cout, n); (9,) for MLP -> float), no grad,
float32 arithmetic, float64 in and out. The scheme's measured net time (t_NN) is whatever this costs on the machine.
Files: models/<name>/weights.pt (state dict) + manifest.json (arch, cin, cout, kind, features_version, consts or mu/sd,
macs_per_point, training data, losses, band table). load_net(name or path) -> (net, meta)."""
import os, json, numpy as np, torch, torch.nn as nn
from ... import paths

FRAMEWORK = 'torch'
ARCHS = {'dil2t': [(2, 1), (2, 4), (None, 8)], 'dil4': [(4, 1), (4, 2), (4, 4), (None, 8)], 'tiny': [(3, 1), (None, 1)], 'small': [(4, 1), (4, 1), (None, 1)]}

class ConvNet(nn.Module):
    def __init__(self, arch, cin, cout=1):
        super().__init__(); self.arch, self.cin, self.cout = arch, cin, cout; layers = []; c = cin
        for co, dil in ARCHS[arch]:
            co = cout if co is None else co
            layers.append(nn.Conv1d(c, co, 3, padding=dil, dilation=dil, padding_mode='circular')); c = co
        self.layers = nn.ModuleList(layers)
    def forward(self, x):
        for i, l in enumerate(self.layers):
            x = l(x)
            if i < len(self.layers) - 1: x = torch.tanh(x)
        return x
    def macs_per_point(self): return int(sum(l.in_channels * l.out_channels * l.kernel_size[0] for l in self.layers))
    @torch.no_grad()
    def infer(self, x):
        """one sample (C, n) numpy -> (cout, n) numpy"""
        return self.forward(torch.as_tensor(np.asarray(x, dtype=np.float32))[None]).numpy()[0].astype(np.float64)

class MLP(nn.Module):
    def __init__(self, nin=9, hidden=(16, 16), nout=1):
        super().__init__(); dims = (nin,) + tuple(hidden) + (nout,)
        self.layers = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)]); self.nin, self.nout = nin, nout
    def forward(self, x):
        for i, l in enumerate(self.layers):
            x = l(x)
            if i < len(self.layers) - 1: x = torch.tanh(x)
        return x
    def macs(self): return int(sum(l.in_features * l.out_features for l in self.layers))
    @torch.no_grad()
    def infer(self, f):
        """one feature vector (nin,) numpy -> float"""
        return float(self.forward(torch.as_tensor(np.asarray(f, dtype=np.float32))[None])[0, 0])

def build(kind, arch=None, cin=9, cout=1):
    """kind 'N2' -> ConvNet(arch, cin, cout); kind 'N3' -> MLP(cin)"""
    if kind == 'N2': return ConvNet(arch or 'dil2t', cin, cout)
    if kind == 'N3': return MLP(cin)
    raise ValueError(kind)

def model_dir(name): return os.path.dirname(paths.model_path(name))

def save_net(name, net, meta):
    d = model_dir(name); os.makedirs(d, exist_ok=True)
    torch.save(net.state_dict(), os.path.join(d, 'weights.pt'))
    json.dump(dict(meta, framework=FRAMEWORK, name=name), open(os.path.join(d, 'manifest.json'), 'w'), indent=1, default=float)
    return d

def load_net(name_or_path):
    """(net, meta) from models/<name>/ (or a path to that directory); the net is in eval mode"""
    d = name_or_path if os.path.isdir(name_or_path) else model_dir(name_or_path)
    meta = json.load(open(os.path.join(d, 'manifest.json')))
    net = build(meta['kind'], meta.get('arch'), meta['cin'], meta.get('cout', 1))
    net.load_state_dict(torch.load(os.path.join(d, 'weights.pt'), map_location='cpu')); net.eval()
    return net, meta

def is_v3_model(name):
    """True when models/<name>/manifest.json exists and names this framework (the scheme chooses the loader by this)"""
    p = os.path.join(model_dir(name), 'manifest.json')
    return os.path.exists(p) and json.load(open(p)).get('framework') == FRAMEWORK
