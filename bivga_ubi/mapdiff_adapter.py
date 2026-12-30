"""Extract residue representations with a trusted, external MapDiff checkout."""

from __future__ import annotations

import importlib
import shutil
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .structures import Backbone, write_chain_pdb


@contextmanager
def _checkout_imports(root: Path):
    previous = sys.path[:]
    sys.path.insert(0, str(root))
    try:
        yield
    finally:
        sys.path[:] = previous


def _module(root: Path, name: str):
    module = importlib.import_module(name)
    origin = getattr(module, "__file__", None)
    if origin is None or not Path(origin).resolve().is_relative_to(root):
        raise ImportError(f"{name} was not loaded from --mapdiff-checkout; run in a fresh environment")
    return module


class MapDiffEmbedder:
    def __init__(self, checkout: Path, weights: Path, device, *, dssp: str | None, seed: int):
        root = Path(checkout).resolve(strict=True)
        if not (root / "conf" / "inference.yaml").is_file():
            raise ValueError("--mapdiff-checkout must contain conf/inference.yaml")
        try:
            import torch
            import torch_scatter  # noqa: F401 - required by the upstream sparse EGNN
            from Bio.PDB import DSSP
            from hydra import compose, initialize_config_dir
        except ImportError as exc:
            raise ImportError("MapDiff requires its own environment with PyG, torch-scatter, Biopython and Hydra") from exc

        self.dssp_path = shutil.which(dssp or "mkdssp") or (shutil.which("dssp") if dssp is None else None)
        if self.dssp_path is None:
            raise FileNotFoundError("MapDiff needs mkdssp; pass --dssp with the local executable path")
        self.root, self.torch, self.device, self.seed = root, torch, device, seed
        self.dssp = DSSP
        try:
            with _checkout_imports(root):
                graph_tools = _module(root, "data.generate_graph_cath")
                egnn = _module(root, "model.egnn_pytorch.egnn_net")
                ipa = _module(root, "model.ipa.ipa_net")
                prior = _module(root, "model.prior_diff")
                collator = _module(root, "dataloader.collator")
                utilities = _module(root, "utils")
                with initialize_config_dir(config_dir=str(root / "conf"), version_base=None):
                    cfg = compose(config_name="inference")
        except ImportError as exc:
            raise ImportError(f"cannot import MapDiff from {root}: {exc}") from exc

        model_cfg = cfg.model
        if not model_cfg.embedding or int(model_cfg.embedding_dim) != 128:
            raise ValueError("MapDiff inference config must use 128-dimensional EGNN embeddings")
        diff = cfg.diffusion
        if diff.noise_type != "marginal" or diff.sample_method != "ddim":
            raise ValueError("expected the MapDiff inference config with the marginal DDIM sampler")
        marginal = root / str(cfg.dataset.marginal_train_dir)
        if not marginal.is_file():
            raise FileNotFoundError(f"MapDiff marginal distribution asset is missing: {marginal}")

        self.egnn = egnn.EGNN_NET(
            input_feat_dim=model_cfg.input_feat_dim, hidden_channels=model_cfg.hidden_dim,
            edge_attr_dim=model_cfg.edge_attr_dim, dropout=model_cfg.drop_out, n_layers=model_cfg.depth,
            update_edge=model_cfg.update_edge, norm_coors=model_cfg.norm_coors, update_coors=model_cfg.update_coors,
            update_global=model_cfg.update_global, embedding=model_cfg.embedding, embedding_dim=model_cfg.embedding_dim,
            norm_feat=model_cfg.norm_feat, embed_ss=model_cfg.embed_ss,
        )
        self.model = prior.Prior_Diff(
            self.egnn, ipa.IPANetPredictor(dropout=model_cfg.ipa_drop_out), timesteps=diff.timesteps,
            objective=diff.objective, noise_type=diff.noise_type, sample_method=diff.sample_method,
            min_mask_ratio=cfg.mask_prior.min_mask_ratio, dev_mask_ratio=cfg.mask_prior.dev_mask_ratio,
            marginal_dist_path=str(marginal),
        )
        checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
        self.model.load_state_dict(checkpoint["model"], strict=True)
        self.model = self.model.to(device).eval()
        utilities.enable_dropout(self.model)
        self.steps, self.ensemble = int(diff.ddim_steps), int(diff.ensemble_num)
        if not 0 < self.steps <= int(diff.timesteps) or self.ensemble < 1:
            raise ValueError("invalid MapDiff DDIM steps or ensemble count")

        self.graph_tools = graph_tools
        self.utilities = utilities
        self.collator = collator.CollatorDiff()

    def _graph(self, path: Path, backbone: Backbone):
        graph_tools = self.graph_tools
        args = graph_tools.dataset_argument()
        dataset = graph_tools.Cath_imem(
            args["root"], args["name"], split="test", divide_num=args["divide_num"],
            divide_idx=args["divide_idx"], c_alpha_max_neighbors=args["c_alpha_max_neighbors"],
            set_length=args["set_length"], struc_2nds_res_path=args["struc_2nds_res_path"],
            random_sampling=True, diffusion=True,
        )
        model, all_coords, ca, n, c, o, cb, o_mask, _ = dataset.get_receptor_inference(str(path))
        if ca.shape != backbone.coordinates[:, 1, :].shape or not np.allclose(ca, backbone.coordinates[:, 1, :]):
            raise ValueError("MapDiff graph parser changed the residue coordinate order")
        dssp = self.dssp(model, str(path), dssp=self.dssp_path)
        codes = "ELITHBGS"
        secondary = self.torch.zeros((len(backbone.sequence), len(codes)))
        for i, (number, insertion) in enumerate(backbone.residue_ids):
            key = (backbone.chain or " ", (" ", number, insertion or " "))
            if key in dssp:
                code = dssp[key][2].replace("-", "L")
                if code not in codes:
                    raise ValueError(f"unsupported DSSP secondary structure symbol {code!r}; use compatible mkdssp")
                secondary[i, codes.index(code)] = 1
        if not secondary.any():
            raise ValueError("DSSP returned no rows for the selected PDB chain")

        graph = dataset.get_calpha_graph(model, ca, n, c, o, cb, all_coords, secondary)
        if graph is None or graph is False:
            raise ValueError("MapDiff failed to construct its residue graph")
        graph.atom_pos = self.utilities.place_missing_cb(graph.atom_pos)
        graph.atom_pos = self.utilities.place_missing_o(graph.atom_pos, o_mask)
        graph = graph_tools.get_processed_graph(graph)
        ids = graph.x.argmax(dim=-1).tolist()
        if "".join(graph_tools.amino_acids_type[index] for index in ids) != backbone.sequence:
            raise ValueError("MapDiff graph residue identities do not match the input sequence")
        return graph

    def __call__(self, sequence: str, backbone: Backbone | None) -> np.ndarray:
        if backbone is None or len(sequence) < 2:
            raise ValueError("MapDiff requires a validated PDB chain with at least two residues")
        torch = self.torch
        with NamedTemporaryFile(suffix=".pdb", delete=False) as handle:
            path = Path(handle.name)
        try:
            write_chain_pdb(path, backbone)
            with _checkout_imports(self.root):
                graph = self._graph(path, backbone)
        except AssertionError as exc:
            raise ValueError(f"MapDiff rejected this PDB geometry: {exc}") from exc
        finally:
            path.unlink(missing_ok=True)

        graph_batch, ipa_batch = self.collator([graph])
        graph_batch, ipa_batch = graph_batch.to(self.device), ipa_batch.to(self.device)
        cuda_devices = []
        if self.device.type == "cuda":
            cuda_devices = [self.device.index if self.device.index is not None else torch.cuda.current_device()]
        seed = (self.seed + int(backbone.pdb_sha256[:16], 16)) % (1 << 63)

        # The historical embedding checkout returns its hidden tensor. For the
        # standard two-return sampler, capture the same final pre-logit channel
        # on its last EGNN call, without changing the sampler or network.
        pre_logits = []

        def capture(_module, inputs):
            pre_logits[:] = [inputs[0].detach()]

        hook = self.egnn.lin.register_forward_pre_hook(capture)
        embeddings = []
        try:
            with torch.inference_mode(), torch.random.fork_rng(devices=cuda_devices):
                torch.random.default_generator.manual_seed(seed)
                for index in cuda_devices:
                    torch.cuda.default_generators[index].manual_seed(seed)
                for _ in range(self.ensemble):
                    pre_logits.clear()
                    sample = self.model.mc_ddim_sample(graph_batch, ipa_batch, diverse=True, step=self.steps)
                    if isinstance(sample, (tuple, list)) and len(sample) == 3:
                        embedding = sample[2]
                    elif isinstance(sample, (tuple, list)) and len(sample) == 2 and pre_logits:
                        embedding = pre_logits[0]
                    else:
                        raise ValueError("unsupported MapDiff sampler output for embedding extraction")
                    if not torch.is_tensor(embedding) or tuple(embedding.shape) != (len(sequence), 128):
                        raise ValueError("MapDiff did not return a residue-by-128 hidden embedding")
                    embeddings.append(embedding.detach().float())
                return torch.stack(embeddings).mean(dim=0).cpu().numpy()
        finally:
            hook.remove()
